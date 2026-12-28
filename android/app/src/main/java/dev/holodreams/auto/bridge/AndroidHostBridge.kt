package dev.holodreams.auto.bridge

import android.content.Context
import android.util.Log
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import dev.holodreams.auto.capture.ScreenCaptureService
import dev.holodreams.auto.shizuku.ShizukuTouchClient

/**
 * Kotlin ↔ Python (`holodreams_auto/device/android_local.py` & `android_entry.py`) 本机宿主桥接器。
 *
 * 暴露 Python 侧约定的全部宿主方法：
 * - `get_frame_size()` -> `IntArray(w, h)`
 * - `grab_frame()` -> `Array<Any>(rgbaBytes, w, h, "RGBA", ts)`
 * - `touch_flush_batch(payload: ByteArray)` -> 一次 JNI 转发至 ShizukuTouchClient
 * - `app_running(pkg)` / `app_in_front(pkg)` -> 保守返回 true
 */
class AndroidHostBridge(
    private val appContext: Context,
    val touchClient: ShizukuTouchClient,
) {
    interface LogListener {
        fun onLog(level: String, message: String)
    }

    companion object {
        private const val TAG = "AndroidHostBridge"
        private const val ENTRY_MODULE = "holodreams_auto.android_entry"

        @Volatile
        private var sharedBridge: AndroidHostBridge? = null

        fun getOrCreate(context: Context): AndroidHostBridge {
            sharedBridge?.let { return it }
            synchronized(this) {
                sharedBridge?.let { return it }
                val app = context.applicationContext
                return AndroidHostBridge(app, ShizukuTouchClient(app)).also {
                    sharedBridge = it
                }
            }
        }
    }

    @Volatile
    private var runtimeInitialized = false

    fun ensurePythonStarted(): Python {
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(appContext))
        }
        return Python.getInstance()
    }

    fun ensureRuntimeInitialized(): String {
        val py = ensurePythonStarted()
        val entry = py.getModule(ENTRY_MODULE)
        val res = entry.callAttr("init_runtime", appContext.filesDir.absolutePath, this).toString()
        runtimeInitialized = true
        return res
    }

    fun listSongs(refresh: Boolean = false): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("list_songs", refresh).toString()
    }

    fun startStandalonePlay(
        songQuery: String,
        difficulty: String,
        offsetMs: Double,
        noteSpeed: Double,
        loopMode: Boolean,
        listener: LogListener?,
    ): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        touchClient.ensureBound(2500L)
        val py = ensurePythonStarted()
        val entry = py.getModule(ENTRY_MODULE)
        val pyLogCallback: PyObject? = if (listener != null) {
            py.builtins
                .callAttr("eval", "lambda sink: (lambda lvl, msg: sink.onLog(str(lvl), str(msg)))")
                .call(listener)
        } else {
            null
        }
        return entry.callAttr(
            "start_standalone_play",
            songQuery,
            difficulty,
            offsetMs,
            noteSpeed,
            loopMode,
            pyLogCallback,
        ).toString()
    }

    fun stopPlay(): String {
        if (!Python.isStarted()) {
            touchClient.releaseAll()
            return """{"ok":true,"stopped":true}"""
        }
        return try {
            val entry = Python.getInstance().getModule(ENTRY_MODULE)
            entry.callAttr("stop_play").toString()
        } catch (t: Throwable) {
            Log.w(TAG, "stopPlay 异常: ${t.message}")
            """{"ok":false,"error":"${t.message}"}"""
        } finally {
            touchClient.releaseAll()
        }
    }

    fun updateOffset(offsetMs: Double): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("update_offset", offsetMs).toString()
    }

    fun getStatus(): String {
        if (!runtimeInitialized) {
            return """{"running":false,"song":"","difficulty":"expert","offset_ms":-20.0,"last_message":"未初始化"}"""
        }
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("get_status").toString()
    }

    // -----------------------------------------------------------------------
    // 以下方法供 Python holodreams_auto/device/android_local.py 反向回调
    // -----------------------------------------------------------------------

    @Suppress("FunctionName")
    fun get_frame_size(): IntArray {
        val (w, h) = ScreenCaptureService.getFrameSize()
        return intArrayOf(w, h)
    }

    @Suppress("FunctionName")
    fun grab_frame(): Array<Any> {
        val pkt = ScreenCaptureService.grabLatestFrame()
        if (pkt != null) {
            return arrayOf(pkt.rgba, pkt.width, pkt.height, "RGBA", pkt.timestampSec)
        }
        // 首帧尚未就绪时返回对应尺寸纯黑占位帧（避免等待 HUD 阶段误抛异常）
        val (w, h) = ScreenCaptureService.getFrameSize()
        val blank = ByteArray(w * h * 4)
        val ts = System.nanoTime() / 1_000_000_000.0
        return arrayOf(blank, w, h, "RGBA", ts)
    }

    @Suppress("FunctionName")
    fun touch_flush_batch(payload: ByteArray) {
        if (payload.isEmpty()) return
        val (capW, capH) = ScreenCaptureService.getFrameSize()
        val (dispW, dispH) = ScreenCaptureService.getDisplaySize()
        val ok = touchClient.dispatchBatch(payload, capW, capH, dispW, dispH)
        if (!ok) {
            Log.w(TAG, "touch_flush_batch 注入失败（Shizuku 未授权或未绑定）")
        }
    }

    @Suppress("FunctionName", "UNUSED_PARAMETER")
    fun app_running(pkg: String): Boolean = true

    @Suppress("FunctionName", "UNUSED_PARAMETER")
    fun app_in_front(pkg: String): Boolean = true
}
