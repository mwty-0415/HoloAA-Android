package dev.holoaa.app.bridge

import android.content.Context
import android.content.Intent
import android.os.Process
import android.util.Log
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import dev.holoaa.app.capture.ScreenCaptureService
import dev.holoaa.app.ocr.AndroidOnnxOcrRunner
import dev.holoaa.app.onnx.AndroidOnnxModelRunner
import dev.holoaa.app.shizuku.ShizukuTouchClient
import dev.holoaa.app.update.CoreHotUpdater
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CopyOnWriteArraySet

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
    val ocrRunner: AndroidOnnxOcrRunner = AndroidOnnxOcrRunner(appContext),
    val onnxModelRunner: AndroidOnnxModelRunner = AndroidOnnxModelRunner(appContext),
) {
    interface LogListener {
        fun onLog(level: String, message: String)
    }

    interface StateListener {
        fun onUiStateChanged()
    }

    companion object {
        private const val TAG = "HoloAAHostBridge"
        private const val ENTRY_MODULE = "holodreams_auto.android_entry"
        private const val MAX_LOG_LINES = 300
        const val CAPTURE_PREEMPTED_MSG =
            "截屏权限被系统录屏或其他应用抢占，请回主界面重新点「授权截屏」"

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

    private val initLock = Any()

    @Volatile
    private var runtimeInitialized = false

    @Volatile
    private var cachedInitResultJson: String? = null

    @Volatile
    private var lastRegionSeq: Long = -1L

    @Volatile
    private var capturePreempted: Boolean = false

    @Volatile
    private var activePlayListener: LogListener? = null

    private val logLock = Any()
    private val logRing = ArrayDeque<String>(MAX_LOG_LINES)
    private val timeFmt = SimpleDateFormat("HH:mm:ss", Locale.US)
    private val logListeners = CopyOnWriteArraySet<LogListener>()
    private val stateListeners = CopyOnWriteArraySet<StateListener>()

    private val pythonLogSink = object : LogListener {
        override fun onLog(level: String, message: String) {
            recordLog(level, message)
        }
    }

    init {
        ScreenCaptureService.onProjectionStoppedListener = {
            capturePreempted = true
            recordLog("WARNING", CAPTURE_PREEMPTED_MSG)
        }
    }

    fun isCapturePreempted(): Boolean = capturePreempted

    fun clearCapturePreempted() {
        capturePreempted = false
    }

    fun addLogListener(listener: LogListener) {
        logListeners.add(listener)
    }

    fun removeLogListener(listener: LogListener) {
        logListeners.remove(listener)
    }

    fun addStateListener(listener: StateListener) {
        stateListeners.add(listener)
    }

    fun removeStateListener(listener: StateListener) {
        stateListeners.remove(listener)
    }

    fun notifyUiStateChanged() {
        for (l in stateListeners) {
            try {
                l.onUiStateChanged()
            } catch (_: Throwable) {
            }
        }
    }

    fun getDebugDirPath(): String {
        val base = appContext.getExternalFilesDir(null) ?: appContext.filesDir
        return File(base, "debug/nav").absolutePath
    }

    fun clearLogs() {
        synchronized(logLock) {
            logRing.clear()
        }
    }

    fun getRecentLogsText(): String {
        synchronized(logLock) {
            return logRing.joinToString("\n")
        }
    }

    fun recordLog(level: String, message: String) {
        val lvl = level.trim().ifEmpty { "INFO" }.uppercase(Locale.US)
        synchronized(logLock) {
            val ts = timeFmt.format(Date())
            val line = "$ts [$lvl] $message"
            while (logRing.size >= MAX_LOG_LINES) {
                logRing.removeFirst()
            }
            logRing.addLast(line)
        }
        for (l in logListeners) {
            try {
                l.onLog(lvl, message)
            } catch (_: Throwable) {
            }
        }
        val playListener = activePlayListener
        if (playListener != null && !logListeners.contains(playListener)) {
            try {
                playListener.onLog(lvl, message)
            } catch (_: Throwable) {
            }
        }
    }

    fun ensurePythonStarted(): Python {
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(appContext))
        }
        return Python.getInstance()
    }

    fun ensureRuntimeInitialized(): String {
        if (runtimeInitialized) {
            cachedInitResultJson?.let { return it }
        }
        synchronized(initLock) {
            if (runtimeInitialized) {
                cachedInitResultJson?.let { return it }
            }
            val py = ensurePythonStarted()
            val overridePath = CoreHotUpdater.prepareOverrideForPythonBoot(appContext) { warnMsg ->
                recordLog("WARNING", warnMsg)
            }
            if (overridePath != null) {
                try {
                    py.getModule("sys").get("path")!!.callAttr("insert", 0, overridePath)
                    recordLog("INFO", "已挂载热更核心目录至 sys.path[0]：$overridePath")
                } catch (t: Throwable) {
                    CoreHotUpdater.rollbackToBuiltin(appContext)
                    recordLog("ERROR", "挂载热更核心 sys.path 失败，已回滚至内置核心，请重启应用：${t.message}")
                    throw t
                }
            }
            return try {
                val entry = py.getModule(ENTRY_MODULE)
                val debugDir = File(appContext.getExternalFilesDir(null) ?: appContext.filesDir, "debug/nav")
                try {
                    debugDir.mkdirs()
                } catch (_: Throwable) {
                }
                val res = try {
                    entry.callAttr("init_runtime", appContext.filesDir.absolutePath, this, debugDir.absolutePath).toString()
                } catch (argErr: Throwable) {
                    val msg = argErr.message.orEmpty()
                    if (msg.contains("TypeError") || msg.contains("positional argument") || msg.contains("takes 2")) {
                        recordLog("WARNING", "当前热更核心 init_runtime 为旧版 2 参接口，已自动兼容回退；请更新核心热更包以启用外部调试截图目录")
                        entry.callAttr("init_runtime", appContext.filesDir.absolutePath, this).toString()
                    } else {
                        throw argErr
                    }
                }
                val ok = try {
                    JSONObject(res).optBoolean("ok", false)
                } catch (_: Throwable) {
                    false
                }
                if (ok) {
                    CoreHotUpdater.markPythonBootSucceeded(appContext)
                    runtimeInitialized = true
                    cachedInitResultJson = res
                } else if (overridePath != null) {
                    CoreHotUpdater.rollbackToBuiltin(appContext)
                    recordLog("WARNING", "热更核心 init_runtime 返回失败，已自动回滚至内置核心，请重启应用")
                }
                res
            } catch (t: Throwable) {
                if (overridePath != null) {
                    CoreHotUpdater.rollbackToBuiltin(appContext)
                    recordLog("ERROR", "热更核心启动异常，已自动回滚至内置核心，请重启应用恢复内置版：${t.message}")
                }
                throw t
            }
        }
    }

    fun listSongs(refresh: Boolean = false): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("list_songs", refresh).toString()
    }

    fun isOcrReady(): Boolean {
        return try {
            JSONObject(ocrRunner.ortOcrStatus()).optBoolean("ready", false)
        } catch (_: Throwable) {
            false
        }
    }

    fun testOcrOnce(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("test_ocr_once").toString()
    }

    fun startStandalonePlay(
        songQuery: String,
        difficulty: String,
        offsetMs: Double,
        noteSpeed: Double,
        loopMode: Boolean,
        listener: LogListener?,
        autoDetect: Boolean = false,
        playMethod: String = "chart",
        noLifeGuard: Boolean = true,
        chartHumanizeEnabled: Boolean = false,
        chartHumanizeCount: Int = 8,
        chartHumanizeMinMs: Double = 28.0,
        chartHumanizeMaxMs: Double = 42.0,
        visionOffsetMs: Double? = null,
    ): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        lastRegionSeq = -1L
        activePlayListener = listener
        touchClient.ensureBound(2500L)
        val py = ensurePythonStarted()
        val entry = py.getModule(ENTRY_MODULE)
        return try {
            entry.callAttr(
                "start_standalone_play",
                songQuery,
                difficulty,
                offsetMs,
                noteSpeed,
                loopMode,
                pythonLogSink,
                true,
                autoDetect,
                playMethod,
                noLifeGuard,
                chartHumanizeEnabled,
                chartHumanizeCount,
                chartHumanizeMinMs,
                chartHumanizeMaxMs,
                visionOffsetMs,
            ).toString()
        } catch (argErr: Throwable) {
            val msg = argErr.message.orEmpty()
            if (msg.contains("TypeError") || msg.contains("positional argument")) {
                entry.callAttr(
                    "start_standalone_play",
                    songQuery,
                    difficulty,
                    offsetMs,
                    noteSpeed,
                    loopMode,
                    pythonLogSink,
                    true,
                    autoDetect,
                ).toString()
            } else {
                throw argErr
            }
        }
    }

    fun startAutoTask(taskJson: String, listener: LogListener?): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        lastRegionSeq = -1L
        activePlayListener = listener
        touchClient.ensureBound(2500L)
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("start_auto_task", taskJson, pythonLogSink).toString()
    }

    fun startTaskQueue(queueJson: String, listener: LogListener?): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        lastRegionSeq = -1L
        activePlayListener = listener
        touchClient.ensureBound(2500L)
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("start_task_queue", queueJson, pythonLogSink).toString()
        } catch (t: Throwable) {
            val msg = t.message.orEmpty()
            if (
                msg.contains("AttributeError") ||
                msg.contains("start_task_queue") ||
                msg.contains("has no attribute")
            ) {
                recordLog("WARNING", "当前热更核心版本过旧，不支持多任务队列，请恢复内置核心或检查热更新后重启应用")
                """{"ok":false,"error":"当前热更核心版本过旧，不支持多任务队列，请点「恢复内置核心」或「检查热更新」后重启应用"}"""
            } else {
                Log.w(TAG, "startTaskQueue 异常: $msg")
                JSONObject().apply {
                    put("ok", false)
                    put("error", msg.ifBlank { "任务队列启动失败" })
                }.toString()
            }
        }
    }

    fun loadUiState(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("load_ui_state").toString()
        } catch (_: Throwable) {
            val fallback = File(appContext.filesDir, "android_ui_state.json")
            if (fallback.isFile) {
                try {
                    val obj = JSONObject(fallback.readText(Charsets.UTF_8))
                    JSONObject().apply {
                        put("ok", true)
                        put("exists", true)
                        put("path", fallback.absolutePath)
                        put("state", obj)
                    }.toString()
                } catch (t: Throwable) {
                    JSONObject().apply {
                        put("ok", false)
                        put("exists", true)
                        put("error", t.message ?: "读取失败")
                    }.toString()
                }
            } else {
                """{"ok":true,"exists":false,"state":{}}"""
            }
        }
    }

    fun saveUiState(stateJson: String): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("save_ui_state", stateJson).toString()
        } catch (_: Throwable) {
            try {
                val target = File(appContext.filesDir, "android_ui_state.json")
                val tmp = File(appContext.filesDir, ".android_ui_state.json.tmp")
                tmp.writeText(stateJson, Charsets.UTF_8)
                if (!tmp.renameTo(target)) {
                    target.writeText(stateJson, Charsets.UTF_8)
                    tmp.delete()
                }
                JSONObject().apply {
                    put("ok", true)
                    put("path", target.absolutePath)
                }.toString()
            } catch (t: Throwable) {
                JSONObject().apply {
                    put("ok", false)
                    put("error", t.message ?: "保存失败")
                }.toString()
            }
        }
    }

    fun listDebugScreenshots(limit: Int = 50): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("list_debug_screenshots", limit).toString()
        } catch (_: Throwable) {
            val dir = File(getDebugDirPath())
            val files = dir.listFiles()
                ?.filter { it.isFile && it.name.lowercase(Locale.US).endsWith(".png") }
                ?.sortedByDescending { it.lastModified() }
                .orEmpty()
            val arr = JSONArray()
            for (f in files.take(limit.coerceAtLeast(1))) {
                arr.put(
                    JSONObject().apply {
                        put("name", f.name)
                        put("path", f.absolutePath)
                        put("size_bytes", f.length())
                        put("mtime_ms", f.lastModified())
                    },
                )
            }
            JSONObject().apply {
                put("ok", true)
                put("debug_dir", dir.absolutePath)
                put("total", files.size)
                put("items", arr)
            }.toString()
        }
    }

    fun clearDebugScreenshots(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("clear_debug_screenshots").toString()
        } catch (_: Throwable) {
            val dir = File(getDebugDirPath())
            var deleted = 0
            dir.listFiles()?.forEach { f ->
                if (f.isFile && f.name.lowercase(Locale.US).endsWith(".png") && f.delete()) {
                    deleted++
                }
            }
            JSONObject().apply {
                put("ok", true)
                put("debug_dir", dir.absolutePath)
                put("deleted", deleted)
            }.toString()
        }
    }

    fun getBoardExtractorJs(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("get_board_extractor_js").toString()
    }

    fun saveBoardPlanJson(rawJson: String): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("save_board_plan_json_str", rawJson).toString()
    }

    fun getSavedBoardPlanSummary(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("get_saved_board_plan_summary").toString()
    }

    fun startBoardOptimize(optionsJson: String, listener: LogListener?): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        lastRegionSeq = -1L
        activePlayListener = listener
        touchClient.ensureBound(2500L)
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return entry.callAttr("start_board_optimize", optionsJson, pythonLogSink).toString()
    }

    fun stopPlay(): String {
        if (!Python.isStarted()) {
            touchClient.releaseAll()
            onnxModelRunner.ortReleaseCookingModels()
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
            try {
                onnxModelRunner.ortReleaseCookingModels()
            } catch (_: Throwable) {
            }
        }
    }

    fun checkCookingModels(pointModel: String = "resnet18", verifyHash: Boolean = false): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("check_cooking_models", pointModel, verifyHash).toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("ready", false)
                put("error", t.message ?: "检查模型失败")
                put("summary", "当前核心暂不支持拼配厨房模型检查，请升级热更包或 APK")
            }.toString()
        }
    }

    fun downloadCookingModels(pointModel: String = "resnet18", forceRedownload: Boolean = false): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("download_cooking_models", pointModel, pythonLogSink, forceRedownload).toString()
        } catch (t: Throwable) {
            recordLog("WARNING", "拼配厨房模型下载异常：${t.message}")
            JSONObject().apply {
                put("ok", false)
                put("ready", false)
                put("error", t.message ?: "下载模型失败")
                put("summary", "下载失败：${t.message}")
            }.toString()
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

    fun getPlayRecords(limit: Int = 50): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("get_play_records", limit.coerceAtLeast(1)).toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("total_plays", 0)
                put("ap_count", 0)
                put("ap_rate", 0.0)
                put("avg_score", 0)
                put("best_score", 0)
                put("items", JSONArray())
                put("error", "当前核心暂不支持演出记录查询，请检查热更新或升级 APK：${t.message}")
            }.toString()
        }
    }

    fun clearPlayRecords(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("clear_play_records").toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("error", "当前核心暂不支持清空演出记录：${t.message}")
            }.toString()
        }
    }

    fun listProfiles(): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("list_profiles").toString()
        } catch (_: Throwable) {
            """{"ok":true,"active_id":"default","profiles":[{"id":"default","name":"默认配置","is_default":true,"active":true}]}"""
        }
    }

    fun createProfile(name: String): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("create_profile", name).toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("error", "当前核心暂不支持新建配置方案：${t.message}")
            }.toString()
        }
    }

    fun switchProfile(profileId: String): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("switch_profile", profileId).toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("error", "当前核心暂不支持切换配置方案：${t.message}")
            }.toString()
        }
    }

    fun renameProfile(profileId: String, newName: String): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("rename_profile", profileId, newName).toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("error", "当前核心暂不支持重命名配置方案：${t.message}")
            }.toString()
        }
    }

    fun deleteProfile(profileId: String): String {
        if (!runtimeInitialized) ensureRuntimeInitialized()
        val entry = ensurePythonStarted().getModule(ENTRY_MODULE)
        return try {
            entry.callAttr("delete_profile", profileId).toString()
        } catch (t: Throwable) {
            JSONObject().apply {
                put("ok", false)
                put("error", "当前核心暂不支持删除配置方案：${t.message}")
            }.toString()
        }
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
    fun grab_region(y0: Int, y1: Int): Array<Any> {
        val pkt = ScreenCaptureService.grabRegion(y0, y1, afterSeq = lastRegionSeq, waitMs = 8L)
        if (pkt != null) {
            lastRegionSeq = pkt.frameSeq
            return arrayOf(pkt.rgba, pkt.width, pkt.height, "RGBA", pkt.timestampSec)
        }
        val (w, h) = ScreenCaptureService.getFrameSize()
        val yc0 = y0.coerceIn(0, (h - 1).coerceAtLeast(0))
        val yc1 = y1.coerceIn(yc0 + 1, h.coerceAtLeast(1))
        val outH = (yc1 - yc0).coerceAtLeast(1)
        val blank = ByteArray(w * outH * 4)
        val ts = System.nanoTime() / 1_000_000_000.0
        return arrayOf(blank, w, outH, "RGBA", ts)
    }

    @Suppress("FunctionName")
    fun grab_rect(x: Int, y: Int, w: Int, h: Int): Array<Any> {
        val pkt = ScreenCaptureService.grabRect(x, y, w, h)
        if (pkt != null) {
            return arrayOf(pkt.rgba, pkt.width, pkt.height, "RGBA", pkt.timestampSec)
        }
        val (cw, ch) = ScreenCaptureService.getFrameSize()
        val x0 = x.coerceIn(0, (cw - 1).coerceAtLeast(0))
        val y0 = y.coerceIn(0, (ch - 1).coerceAtLeast(0))
        val x1 = (x0 + w.coerceAtLeast(1)).coerceIn(x0 + 1, cw.coerceAtLeast(1))
        val y1 = (y0 + h.coerceAtLeast(1)).coerceIn(y0 + 1, ch.coerceAtLeast(1))
        val outW = (x1 - x0).coerceAtLeast(1)
        val outH = (y1 - y0).coerceAtLeast(1)
        val blank = ByteArray(outW * outH * 4)
        val ts = System.nanoTime() / 1_000_000_000.0
        return arrayOf(blank, outW, outH, "RGBA", ts)
    }

    @Suppress("FunctionName")
    fun ort_ocr_status(): String = ocrRunner.ortOcrStatus()

    @Suppress("FunctionName")
    fun ort_run_det(inputFloatBytes: ByteArray, height: Int, width: Int): ByteArray =
        ocrRunner.ortRunDet(inputFloatBytes, height, width)

    @Suppress("FunctionName")
    fun ort_run_rec_ctc(inputFloatBytes: ByteArray, batch: Int, height: Int, width: Int): Array<Any> =
        ocrRunner.ortRunRecCtc(inputFloatBytes, batch, height, width)

    @Suppress("FunctionName")
    fun ort_run_float32_model(
        modelPath: String,
        inputName: String,
        shape: LongArray,
        inputFloatBytes: ByteArray,
        outputNames: Array<String>,
    ): Array<Any> = onnxModelRunner.ortRunFloat32Model(modelPath, inputName, shape, inputFloatBytes, outputNames)

    @Suppress("FunctionName")
    fun ort_release_cooking_models(): Int = onnxModelRunner.ortReleaseCookingModels()

    @Suppress("FunctionName")
    fun get_capture_fps(): Double = ScreenCaptureService.getCaptureFps()

    @Suppress("FunctionName")
    fun set_current_thread_high_priority(): Boolean {
        return try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            true
        } catch (t: Throwable) {
            Log.w(TAG, "提升打歌线程优先级失败（忽略）: ${t.message}")
            false
        }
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

    @Suppress("FunctionName")
    fun launch_game_app(pkg: String): Boolean {
        val targetPkg = pkg.trim()
        val autoMode = targetPkg.isEmpty() || targetPkg.equals("auto", ignoreCase = true)
        val candidates = if (autoMode) {
            listOf("game.qualiarts.hololive.dreams.com", "game.qualiarts.hololive.dreams.jp")
        } else {
            listOf(targetPkg)
        }
        return try {
            for (cand in candidates) {
                val launchIntent = appContext.packageManager.getLaunchIntentForPackage(cand)
                if (launchIntent != null) {
                    launchIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    appContext.startActivity(launchIntent)
                    recordLog("INFO", "已拉起目标游戏：$cand")
                    return true
                }
            }
            if (autoMode) {
                recordLog("WARNING", "未找到已安装的 hololive Dreams 游戏包（已检测：${candidates.joinToString(" / ")}）")
            } else {
                recordLog("WARNING", "未找到已安装的游戏包名：$targetPkg")
            }
            false
        } catch (t: Throwable) {
            recordLog("WARNING", "拉起目标游戏失败 (${targetPkg.ifEmpty { "auto" }})：${t.message}")
            false
        }
    }

    @Suppress("FunctionName", "UNUSED_PARAMETER")
    fun app_running(pkg: String): Boolean = true

    @Suppress("FunctionName", "UNUSED_PARAMETER")
    fun app_in_front(pkg: String): Boolean = true
}
