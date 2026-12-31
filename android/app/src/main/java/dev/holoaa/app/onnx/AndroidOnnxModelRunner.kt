package dev.holoaa.app.onnx

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections

/**
 * 通用原生 ONNX Runtime (Android) 模型推理器（供拼配厨房等纯视觉模型复用 APK 内置 onnxruntime-android）。
 *
 * 安全与性能约定：
 * - 严格校验 `modelPath` 经 `canonicalFile` 后必须位于应用私有 `filesDir` 内，彻底杜绝路径穿越；
 * - 按规范化绝对路径缓存 `OrtSession`（CPU 线程数 2~4，全图优化），零重复冷加载开销；
 * - 支持多输出张量与常见数值类型（FLOAT/INT64/INT32/UINT8），通过小端原始字节数组返回 Python 零精度损失；
 * - 任务结束或手动停止时通过 `ortReleaseCookingModels()` 显式关闭全部已加载会话回收内存。
 */
class AndroidOnnxModelRunner(private val appContext: Context) {

    companion object {
        private const val TAG = "HoloAAOnnxModel"
    }

    private val lock = Any()
    private val sessions = LinkedHashMap<String, OrtSession>()
    private var ortEnv: OrtEnvironment? = null

    private fun resolveAllowedModelFile(modelPath: String): File {
        val raw = modelPath.trim()
        require(raw.isNotEmpty()) { "ONNX 模型路径不能为空" }
        val rootCanonical = appContext.filesDir.canonicalFile
        val rootPrefix = rootCanonical.path + File.separator
        val candidate = File(raw).canonicalFile
        require(candidate.path.startsWith(rootPrefix)) {
            "安全拦截：ONNX 模型路径超出应用 filesDir 目录：${candidate.path}"
        }
        require(candidate.isFile && candidate.name.lowercase().endsWith(".onnx")) {
            "ONNX 模型文件不存在或后缀非法：${candidate.path}"
        }
        return candidate
    }

    private fun resolveCpuThreads(): Int {
        val cores = Runtime.getRuntime().availableProcessors()
        return (cores / 2).coerceIn(2, 4)
    }

    private fun getOrCreateSessionLocked(modelFile: File): OrtSession {
        val key = modelFile.path
        sessions[key]?.let { return it }
        val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
        val sess = OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(resolveCpuThreads())
            opts.setInterOpNumThreads(1)
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            env.createSession(key, opts)
        }
        sessions[key] = sess
        Log.i(TAG, "已加载原生 ONNX 会话: ${modelFile.name} (threads=${resolveCpuThreads()})")
        return sess
    }

    private fun extractTensorPayload(tensor: OnnxTensor): Array<Any> {
        val info = tensor.info
        val shape = info.shape
        val javaType = info.type
        return when (javaType) {
            OnnxJavaType.FLOAT -> {
                val fb = tensor.floatBuffer.duplicate()
                val count = fb.remaining()
                val arr = FloatArray(count)
                fb.get(arr)
                val bb = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
                bb.asFloatBuffer().put(arr)
                arrayOf(shape, bb.array(), "float32")
            }

            OnnxJavaType.INT64 -> {
                val lb = tensor.longBuffer.duplicate()
                val count = lb.remaining()
                val arr = LongArray(count)
                lb.get(arr)
                val bb = ByteBuffer.allocate(count * 8).order(ByteOrder.LITTLE_ENDIAN)
                bb.asLongBuffer().put(arr)
                arrayOf(shape, bb.array(), "int64")
            }

            OnnxJavaType.INT32 -> {
                val ib = tensor.intBuffer.duplicate()
                val count = ib.remaining()
                val arr = IntArray(count)
                ib.get(arr)
                val bb = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
                bb.asIntBuffer().put(arr)
                arrayOf(shape, bb.array(), "int32")
            }

            OnnxJavaType.UINT8, OnnxJavaType.INT8, OnnxJavaType.BOOL -> {
                val bb = tensor.byteBuffer.duplicate()
                val count = bb.remaining()
                val arr = ByteArray(count)
                bb.get(arr)
                val dtypeName = if (javaType == OnnxJavaType.INT8) "int8" else "uint8"
                arrayOf(shape, arr, dtypeName)
            }

            else -> {
                // 兜底转为 float32 扁平数组
                val fb = tensor.floatBuffer.duplicate()
                val count = fb.remaining()
                val arr = FloatArray(count)
                fb.get(arr)
                val bb = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
                bb.asFloatBuffer().put(arr)
                arrayOf(shape, bb.array(), "float32")
            }
        }
    }

    /**
     * 执行任意 float32 输入的 ONNX 模型推理。
     *
     * @return `Array<Any>`，每个元素为 `arrayOf(shapeLongArray, rawLittleEndianBytes, dtypeName)`，顺序与 `outputNames` 一致。
     */
    fun ortRunFloat32Model(
        modelPath: String,
        inputName: String,
        shape: LongArray,
        inputFloatBytes: ByteArray,
        outputNames: Array<String>,
    ): Array<Any> {
        synchronized(lock) {
            val modelFile = resolveAllowedModelFile(modelPath)
            require(shape.isNotEmpty() && shape.all { it > 0L }) {
                "ONNX 输入 shape 非法：${shape.contentToString()}"
            }
            var totalElems = 1L
            for (d in shape) {
                totalElems = Math.multiplyExact(totalElems, d)
            }
            val expectedBytes = Math.multiplyExact(totalElems, 4L)
            require(inputFloatBytes.size.toLong() == expectedBytes) {
                "ONNX 输入字节长度不匹配：期望 $expectedBytes，实际 ${inputFloatBytes.size}"
            }

            val sess = getOrCreateSessionLocked(modelFile)
            val env = requireNotNull(ortEnv)
            val actualInputName = inputName.trim().ifEmpty { sess.inputNames.first() }
            val requestedOutputs = if (outputNames.isNotEmpty()) {
                outputNames.toList()
            } else {
                sess.outputNames.toList()
            }
            val outputSet = LinkedHashSet(requestedOutputs)
            val inFb = ByteBuffer.wrap(inputFloatBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()

            OnnxTensor.createTensor(env, inFb, shape).use { inputTensor ->
                sess.run(Collections.singletonMap(actualInputName, inputTensor), outputSet).use { result ->
                    val packed = Array<Any>(requestedOutputs.size) { idx ->
                        val outName = requestedOutputs[idx]
                        val optVal = result.get(outName)
                        val onnxVal = if (optVal.isPresent) optVal.get() else result[idx]
                        val outTensor = onnxVal as OnnxTensor
                        extractTensorPayload(outTensor)
                    }
                    return packed
                }
            }
        }
    }

    /**
     * 释放所有已加载的拼配厨房 ONNX 会话以回收原生内存。
     */
    fun ortReleaseCookingModels(): Int {
        synchronized(lock) {
            var released = 0
            val iter = sessions.entries.iterator()
            while (iter.hasNext()) {
                val entry = iter.next()
                try {
                    entry.value.close()
                } catch (t: Throwable) {
                    Log.w(TAG, "关闭 ONNX 会话异常 (${entry.key}): ${t.message}")
                }
                iter.remove()
                released += 1
            }
            if (released > 0) {
                Log.i(TAG, "已释放 $released 个拼配厨房 ONNX 会话")
            }
            return released
        }
    }
}
