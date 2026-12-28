package dev.holoaa.app.ocr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections

/**
 * 极薄原生 ONNX Runtime (Android) PP-OCRv6 推理器。
 *
 * - 懒初始化：不拖慢冷启动；首次查询状态仅检查资产/提取 keys.txt，首次推理时释放并加载 det.onnx / rec.onnx；
 * - 资产原子同步：若 `<filesDir>/models/ocr/{det.onnx, rec.onnx, keys.txt}` 缺失或大小与 APK `assets/ocr/` 不一致，
 *   则写入 `.tmp` 后原子替换；资产与本地文件均缺失时优雅标记未就绪，绝不崩溃；
 * - 低 JNI 带宽：rec 推理在 Kotlin 内直接完成 `(b, t)` 维度的 `argmax (Int32)` 与 `maxProb (Float32)`，
 *   避免将 ~24MB 完整词表 logits 传回 Python。
 */
class AndroidOnnxOcrRunner(private val appContext: Context) {

    companion object {
        private const val TAG = "HoloAAOnnxOcr"
        private const val ASSET_DIR = "ocr"
        private const val FILE_DET = "det.onnx"
        private const val FILE_REC = "rec.onnx"
        private const val FILE_KEYS = "keys.txt"
        private val MODEL_FILES = arrayOf(FILE_DET, FILE_REC, FILE_KEYS)
    }

    private val lock = Any()
    private val modelsDir: File = File(appContext.filesDir, "models/ocr")

    @Volatile
    private var sessionsReady: Boolean = false

    @Volatile
    private var lastError: String = ""

    private var ortEnv: OrtEnvironment? = null
    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    private var detInputName: String = ""
    private var recInputName: String = ""

    private fun listAssetOcrFiles(): Set<String> {
        return try {
            appContext.assets.list(ASSET_DIR)?.toSet() ?: emptySet()
        } catch (_: Throwable) {
            emptySet()
        }
    }

    private fun assetByteLength(name: String): Long {
        val assetPath = "$ASSET_DIR/$name"
        try {
            appContext.assets.openFd(assetPath).use { afd ->
                if (afd.length >= 0L) return afd.length
            }
        } catch (_: Throwable) {
            // APK 内压缩资产无法 openFd，回退流式统计字节数
        }
        return try {
            appContext.assets.open(assetPath).use { input ->
                val buf = ByteArray(16 * 1024)
                var total = 0L
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    total += n.toLong()
                }
                total
            }
        } catch (_: Throwable) {
            -1L
        }
    }

    private fun copyAssetAtomically(name: String, dst: File): Boolean {
        val assetPath = "$ASSET_DIR/$name"
        if (!modelsDir.exists() && !modelsDir.mkdirs()) {
            Log.w(TAG, "创建模型目录失败: ${modelsDir.absolutePath}")
            return false
        }
        val tmp = File(modelsDir, "$name.tmp")
        return try {
            appContext.assets.open(assetPath).use { input ->
                FileOutputStream(tmp).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                    }
                    out.flush()
                    try {
                        out.fd.sync()
                    } catch (_: Throwable) {
                    }
                }
            }
            if (dst.exists() && !tmp.renameTo(dst)) {
                dst.delete()
                if (!tmp.renameTo(dst)) {
                    throw IllegalStateException("原子替换模型文件失败: ${dst.absolutePath}")
                }
            } else if (!dst.exists() && !tmp.renameTo(dst)) {
                throw IllegalStateException("原子移动模型文件失败: ${dst.absolutePath}")
            }
            dst.isFile && dst.length() > 0L
        } catch (t: Throwable) {
            try {
                tmp.delete()
            } catch (_: Throwable) {
            }
            Log.w(TAG, "释放 OCR 资产 $name 失败: ${t.message}")
            false
        }
    }

    private fun ensureModelFileSynced(name: String, assetSet: Set<String>): Boolean {
        val dst = File(modelsDir, name)
        if (assetSet.contains(name)) {
            val expectedLen = assetByteLength(name)
            if (!dst.isFile || dst.length() <= 0L || (expectedLen > 0L && dst.length() != expectedLen)) {
                if (!copyAssetAtomically(name, dst)) {
                    return dst.isFile && dst.length() > 0L
                }
            }
        }
        return dst.isFile && dst.length() > 0L
    }

    private fun ensureSessionsLoadedLocked(): Boolean {
        if (sessionsReady && detSession != null && recSession != null) {
            return true
        }
        val assetSet = listAssetOcrFiles()
        val missing = mutableListOf<String>()
        for (name in MODEL_FILES) {
            if (!ensureModelFileSynced(name, assetSet)) {
                missing.add(name)
            }
        }
        if (missing.isNotEmpty()) {
            lastError = "缺少离线 OCR 模型文件：${missing.joinToString(", ")}"
            sessionsReady = false
            return false
        }

        val detFile = File(modelsDir, FILE_DET)
        val recFile = File(modelsDir, FILE_REC)
        var newDet: OrtSession? = null
        var newRec: OrtSession? = null
        return try {
            val env = ortEnv ?: OrtEnvironment.getEnvironment().also { ortEnv = it }
            OrtSession.SessionOptions().use { opts ->
                opts.setIntraOpNumThreads(2)
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                newDet = env.createSession(detFile.absolutePath, opts)
                newRec = env.createSession(recFile.absolutePath, opts)
            }
            val dSess = requireNotNull(newDet)
            val rSess = requireNotNull(newRec)
            detInputName = dSess.inputNames.first()
            recInputName = rSess.inputNames.first()
            detSession = dSess
            recSession = rSess
            sessionsReady = true
            lastError = ""
            Log.i(TAG, "原生 ONNX PP-OCRv6 已就绪 (det=$detInputName, rec=$recInputName)")
            true
        } catch (t: Throwable) {
            try {
                newDet?.close()
            } catch (_: Throwable) {
            }
            try {
                newRec?.close()
            } catch (_: Throwable) {
            }
            detSession = null
            recSession = null
            sessionsReady = false
            lastError = "加载 ONNX OCR 会话失败：${t.message ?: t.javaClass.simpleName}"
            Log.e(TAG, lastError, t)
            false
        }
    }

    /**
     * 快速查询离线 OCR 可用状态（不触发重型 OrtSession 加载，确保冷启动零阻塞）。
     */
    fun ortOcrStatus(): String {
        synchronized(lock) {
            val keysFile = File(modelsDir, FILE_KEYS)
            if (sessionsReady && detSession != null && recSession != null) {
                return JSONObject()
                    .put("ready", true)
                    .put("keys_path", keysFile.absolutePath)
                    .put("error", "")
                    .toString()
            }
            if (lastError.isNotBlank()) {
                return JSONObject()
                    .put("ready", false)
                    .put("keys_path", if (keysFile.isFile) keysFile.absolutePath else "")
                    .put("error", lastError)
                    .toString()
            }
            val assetSet = listAssetOcrFiles()
            // 仅按需先同步轻量 keys.txt，不拖慢冷启动
            if (assetSet.contains(FILE_KEYS)) {
                ensureModelFileSynced(FILE_KEYS, assetSet)
            }
            val missing = MODEL_FILES.filter { name ->
                val localOk = File(modelsDir, name).let { it.isFile && it.length() > 0L }
                !localOk && !assetSet.contains(name)
            }
            return if (missing.isEmpty()) {
                JSONObject()
                    .put("ready", true)
                    .put("keys_path", keysFile.absolutePath)
                    .put("error", "")
                    .toString()
            } else {
                val err = "缺少离线 OCR 模型文件：${missing.joinToString(", ")}"
                JSONObject()
                    .put("ready", false)
                    .put("keys_path", "")
                    .put("error", err)
                    .toString()
            }
        }
    }

    /**
     * 运行 DBNet 文本检测：`inputFloatBytes` 为 `[1, 3, height, width]` 小端 float32，
     * 返回 `[1, 1, height, width]` 小端 float32 概率图字节数组。
     */
    fun ortRunDet(inputFloatBytes: ByteArray, height: Int, width: Int): ByteArray {
        synchronized(lock) {
            if (!ensureSessionsLoadedLocked()) {
                throw IllegalStateException(lastError.ifBlank { "ONNX OCR 检测会话未就绪" })
            }
            require(height > 0 && width > 0) { "det 输入尺寸非法：${width}x${height}" }
            val expectedBytes = 3 * height * width * 4
            require(inputFloatBytes.size == expectedBytes) {
                "det 输入字节长度不匹配：期望 $expectedBytes，实际 ${inputFloatBytes.size}"
            }
            val env = requireNotNull(ortEnv)
            val sess = requireNotNull(detSession)
            val inFb = ByteBuffer.wrap(inputFloatBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val shape = longArrayOf(1L, 3L, height.toLong(), width.toLong())
            OnnxTensor.createTensor(env, inFb, shape).use { inputTensor ->
                sess.run(Collections.singletonMap(detInputName, inputTensor)).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val outFb = outTensor.floatBuffer.duplicate()
                    val count = outFb.remaining()
                    val floats = FloatArray(count)
                    outFb.get(floats)
                    val outBb = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
                    outBb.asFloatBuffer().put(floats)
                    return outBb.array()
                }
            }
        }
    }

    /**
     * 运行 CRNN/SVTR 文本识别并在 Kotlin 原生侧直接计算每个 `(b, t)` 的 `argmax` 与 `maxProb`，
     * 返回 `arrayOf(indicesLeBytes, scoresLeBytes, batch, seqLen)`。
     */
    fun ortRunRecCtc(inputFloatBytes: ByteArray, batch: Int, height: Int, width: Int): Array<Any> {
        synchronized(lock) {
            if (!ensureSessionsLoadedLocked()) {
                throw IllegalStateException(lastError.ifBlank { "ONNX OCR 识别会话未就绪" })
            }
            require(batch > 0 && height > 0 && width > 0) {
                "rec 输入尺寸非法：batch=$batch, ${width}x${height}"
            }
            val expectedBytes = batch * 3 * height * width * 4
            require(inputFloatBytes.size == expectedBytes) {
                "rec 输入字节长度不匹配：期望 $expectedBytes，实际 ${inputFloatBytes.size}"
            }
            val env = requireNotNull(ortEnv)
            val sess = requireNotNull(recSession)
            val inFb = ByteBuffer.wrap(inputFloatBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val shape = longArrayOf(batch.toLong(), 3L, height.toLong(), width.toLong())
            OnnxTensor.createTensor(env, inFb, shape).use { inputTensor ->
                sess.run(Collections.singletonMap(recInputName, inputTensor)).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val outShape = outTensor.info.shape
                    require(outShape.size == 3) { "rec 输出维度非法：${outShape.contentToString()}" }
                    val outBatch = outShape[0].toInt()
                    val seqLen = outShape[1].toInt()
                    val vocabSize = outShape[2].toInt()
                    val total = outBatch * seqLen * vocabSize
                    val logits = FloatArray(total)
                    outTensor.floatBuffer.duplicate().get(logits)

                    val steps = outBatch * seqLen
                    val idxBb = ByteBuffer.allocate(steps * 4).order(ByteOrder.LITTLE_ENDIAN)
                    val scoreBb = ByteBuffer.allocate(steps * 4).order(ByteOrder.LITTLE_ENDIAN)
                    val idxBuf = idxBb.asIntBuffer()
                    val scoreBuf = scoreBb.asFloatBuffer()

                    var base = 0
                    for (s in 0 until steps) {
                        var bestIdx = 0
                        var bestVal = logits[base]
                        for (v in 1 until vocabSize) {
                            val prob = logits[base + v]
                            if (prob > bestVal) {
                                bestVal = prob
                                bestIdx = v
                            }
                        }
                        idxBuf.put(bestIdx)
                        scoreBuf.put(bestVal)
                        base += vocabSize
                    }
                    return arrayOf(idxBb.array(), scoreBb.array(), outBatch, seqLen)
                }
            }
        }
    }

    fun close() {
        synchronized(lock) {
            sessionsReady = false
            try {
                detSession?.close()
            } catch (_: Throwable) {
            }
            try {
                recSession?.close()
            } catch (_: Throwable) {
            }
            detSession = null
            recSession = null
        }
    }
}
