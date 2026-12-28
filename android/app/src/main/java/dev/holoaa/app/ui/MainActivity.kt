package dev.holoaa.app.ui

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import dev.holoaa.app.R
import dev.holoaa.app.bridge.AndroidHostBridge
import dev.holoaa.app.capture.ScreenCaptureService
import dev.holoaa.app.databinding.ActivityMainBinding
import dev.holoaa.app.shizuku.ShizukuTouchClient
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import rikka.shizuku.Shizuku
import java.util.Locale

/**
 * 独立 Android APK 主界面：
 * - 权限检查向导（Shizuku 授权 + 小米/澎湃OS「USB调试（安全设置）」提示、悬浮窗、通知、屏幕共享）；
 * - 曲目搜索下拉/输入框、难度/偏移/流速/连打循环配置；
 * - 一键开启悬浮控制条与实时日志展示。
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val SHIZUKU_PACKAGE = "moe.shizuku.privileged.api"
        private const val SHIZUKU_DOWNLOAD_URL = "https://shizuku.rikka.app/zh-hans/download/"
    }

    private lateinit var binding: ActivityMainBinding
    private lateinit var bridge: AndroidHostBridge

    private val songLabels = mutableListOf<String>()
    private val songLabelToQuery = linkedMapOf<String, String>()

    private val bridgeLogListener = object : AndroidHostBridge.LogListener {
        override fun onLog(level: String, message: String) {
            runOnUiThread {
                syncLogsFromBridge()
                if (message.contains("截屏权限被系统录屏")) {
                    refreshPermissionBadges()
                }
            }
        }
    }

    private val shizukuPermissionListener = Shizuku.OnRequestPermissionResultListener { requestCode, grantResult ->
        if (requestCode == ShizukuTouchClient.REQUEST_CODE_SHIZUKU) {
            val granted = grantResult == PackageManager.PERMISSION_GRANTED
            appendLog(if (granted) "INFO" else "WARNING", if (granted) "Shizuku 权限已授予" else "Shizuku 权限被拒绝")
            if (granted) {
                lifecycleScope.launch(Dispatchers.IO) {
                    val bound = bridge.touchClient.ensureBound(3000L)
                    withContext(Dispatchers.Main) {
                        appendLog(
                            if (bound) "INFO" else "WARNING",
                            if (bound) "Shizuku 10 指触控服务已连接" else "Shizuku 触控服务暂未连上，请检查 Shizuku 状态",
                        )
                        refreshPermissionBadges()
                    }
                }
            } else {
                refreshPermissionBadges()
            }
        }
    }

    private val shizukuBinderListener = Shizuku.OnBinderReceivedListener {
        runOnUiThread { refreshPermissionBadges() }
    }

    private val notifPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        appendLog("INFO", if (granted) "通知权限已开启" else "通知权限未授予（前台保活通知可能不可见）")
        refreshPermissionBadges()
    }

    private val screenCaptureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val data = result.data
        if (result.resultCode == Activity.RESULT_OK && data != null) {
            bridge.clearCapturePreempted()
            ScreenCaptureService.startCapture(this, result.resultCode, data)
            appendLog("INFO", "屏幕共享截帧前台服务已启动")
        } else {
            appendLog("WARNING", "未授予屏幕共享权限，无法抓取游戏画面")
        }
        refreshPermissionBadges()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        bridge = AndroidHostBridge.getOrCreate(this)

        Shizuku.addRequestPermissionResultListener(shizukuPermissionListener)
        Shizuku.addBinderReceivedListenerSticky(shizukuBinderListener)

        setupDifficultySpinner()
        setupClickListeners()
        refreshPermissionBadges()
        initPythonAndSongs(refreshSongs = false)
    }

    override fun onStart() {
        super.onStart()
        bridge.addLogListener(bridgeLogListener)
        syncLogsFromBridge()
        refreshPermissionBadges()
    }

    override fun onResume() {
        super.onResume()
        syncLogsFromBridge()
        refreshPermissionBadges()
    }

    override fun onStop() {
        bridge.removeLogListener(bridgeLogListener)
        super.onStop()
    }

    override fun onDestroy() {
        Shizuku.removeRequestPermissionResultListener(shizukuPermissionListener)
        Shizuku.removeBinderReceivedListener(shizukuBinderListener)
        super.onDestroy()
    }

    private fun setupDifficultySpinner() {
        val diffs = listOf("expert", "hard", "normal", "easy")
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, diffs).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerDifficulty.adapter = adapter
        binding.spinnerDifficulty.setSelection(0)
    }

    private fun setupClickListeners() {
        binding.btnOpenOrDownloadShizuku.setOnClickListener {
            openOrDownloadShizuku()
        }

        binding.btnGrantShizuku.setOnClickListener {
            if (!bridge.touchClient.isShizukuAvailable()) {
                Toast.makeText(this, "请先安装并启动 Shizuku 服务", Toast.LENGTH_LONG).show()
                appendLog("WARNING", "未检测到运行中的 Shizuku 服务")
                return@setOnClickListener
            }
            if (bridge.touchClient.hasPermission()) {
                lifecycleScope.launch(Dispatchers.IO) {
                    val ok = bridge.touchClient.ensureBound(3000L)
                    withContext(Dispatchers.Main) {
                        appendLog("INFO", if (ok) "Shizuku 触控服务连接正常" else "Shizuku 绑定失败")
                        refreshPermissionBadges()
                    }
                }
            } else {
                bridge.touchClient.requestPermission()
            }
        }

        binding.btnGrantOverlay.setOnClickListener {
            if (!Settings.canDrawOverlays(this)) {
                val intent = Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName"),
                )
                startActivity(intent)
            } else {
                Toast.makeText(this, "悬浮窗权限已就绪", Toast.LENGTH_SHORT).show()
            }
        }

        binding.btnGrantNotif.setOnClickListener {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                notifPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            } else {
                Toast.makeText(this, "当前系统无需单独申请通知权限", Toast.LENGTH_SHORT).show()
            }
        }

        binding.btnGrantCapture.setOnClickListener {
            val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            screenCaptureLauncher.launch(mpm.createScreenCaptureIntent())
        }

        binding.btnRefreshSongs.setOnClickListener {
            initPythonAndSongs(refreshSongs = true)
        }

        binding.btnTestOcr.setOnClickListener {
            runTestOcrOnce()
        }

        binding.btnSaveOffset.setOnClickListener {
            val off = parseOffsetMs()
            lifecycleScope.launch(Dispatchers.IO) {
                val res = bridge.updateOffset(off)
                withContext(Dispatchers.Main) {
                    appendLog("INFO", "已保存偏移：${"%.1f".format(off)} ms ($res)")
                }
            }
        }

        binding.btnStartFloating.setOnClickListener {
            if (!Settings.canDrawOverlays(this)) {
                Toast.makeText(this, "请先授予「悬浮窗」权限", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            if (!ScreenCaptureService.isRunning()) {
                Toast.makeText(this, "提示：尚未启动屏幕共享，请先点「授权截屏」", Toast.LENGTH_SHORT).show()
            }
            val songQuery = resolveSelectedSongQuery()
            val diff = binding.spinnerDifficulty.selectedItem?.toString() ?: "expert"
            val offsetMs = parseOffsetMs()
            val noteSpeed = parseNoteSpeed()
            val loopMode = binding.switchLoop.isChecked
            val autoDetect = binding.switchAutoDetect.isChecked

            val intent = Intent(this, FloatingControlService::class.java).apply {
                action = FloatingControlService.ACTION_SHOW
                putExtra(FloatingControlService.EXTRA_SONG, songQuery)
                putExtra(FloatingControlService.EXTRA_DIFFICULTY, diff)
                putExtra(FloatingControlService.EXTRA_OFFSET_MS, offsetMs)
                putExtra(FloatingControlService.EXTRA_NOTE_SPEED, noteSpeed)
                putExtra(FloatingControlService.EXTRA_LOOP_MODE, loopMode)
                putExtra(FloatingControlService.EXTRA_AUTO_DETECT, autoDetect)
            }
            startService(intent)
            val modeTag = if (autoDetect) "自动识曲" else "手动选曲"
            appendLog("INFO", "已开启悬浮控制条（$modeTag）：曲目=${songQuery.ifBlank { "(未指定)" }} [$diff] offset=${offsetMs}ms")
        }

        binding.btnStopAll.setOnClickListener {
            lifecycleScope.launch(Dispatchers.IO) {
                bridge.stopPlay()
                withContext(Dispatchers.Main) {
                    stopService(Intent(this@MainActivity, FloatingControlService::class.java))
                    appendLog("INFO", "已停止打歌并关闭悬浮控制条")
                }
            }
        }

        binding.btnCopyLogs.setOnClickListener {
            val text = bridge.getRecentLogsText()
            if (text.isBlank()) {
                Toast.makeText(this, "暂无可复制日志", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("HoloAA Logs", text))
            Toast.makeText(this, "已复制日志到剪贴板", Toast.LENGTH_SHORT).show()
        }

        binding.btnClearLogs.setOnClickListener {
            bridge.clearLogs()
            syncLogsFromBridge()
            Toast.makeText(this, "日志已清空", Toast.LENGTH_SHORT).show()
        }
    }

    private fun runTestOcrOnce() {
        binding.btnTestOcr.isEnabled = false
        appendLog("INFO", "正在抓帧测试离线 OCR 识屏…")
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val resJson = bridge.testOcrOnce()
                val obj = JSONObject(resJson)
                withContext(Dispatchers.Main) {
                    if (!obj.optBoolean("ok", false)) {
                        appendLog("ERROR", "识屏测试失败：${obj.optString("error", "未知错误")}")
                    } else {
                        val elapsedMs = obj.optDouble("elapsed_ms", 0.0)
                        val count = obj.optInt("count", 0)
                        val detected = obj.optJSONObject("detected")
                        val songInfo = if (detected != null) {
                            "命中《${detected.optString("title")}》[${detected.optString("difficulty").uppercase(Locale.US)}] (${detected.optString("music_id")})"
                        } else {
                            "未命中曲目"
                        }
                        val samplesArr = obj.optJSONArray("sample_texts")
                        val sampleList = mutableListOf<String>()
                        if (samplesArr != null) {
                            for (i in 0 until samplesArr.length().coerceAtMost(8)) {
                                sampleList.add(samplesArr.optString(i))
                            }
                        }
                        val sampleStr = if (sampleList.isNotEmpty()) " | 样本=${sampleList.joinToString(" / ")}" else ""
                        appendLog(
                            "INFO",
                            String.format(
                                Locale.US,
                                "识屏自检完成：耗时 %.1fms，识别 %d 条，%s%s",
                                elapsedMs,
                                count,
                                songInfo,
                                sampleStr,
                            ),
                        )
                    }
                    refreshPermissionBadges()
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    appendLog("ERROR", "识屏测试异常：${t.message}")
                }
            } finally {
                withContext(Dispatchers.Main) {
                    binding.btnTestOcr.isEnabled = true
                }
            }
        }
    }

    private fun openOrDownloadShizuku() {
        val launchIntent = packageManager.getLaunchIntentForPackage(SHIZUKU_PACKAGE)
        if (launchIntent != null) {
            try {
                startActivity(launchIntent)
                appendLog("INFO", "已打开 Shizuku 应用，请启动服务后返回授权")
                return
            } catch (t: Throwable) {
                appendLog("WARNING", "打开 Shizuku 失败，将跳转官方下载页：${t.message}")
            }
        }
        try {
            val viewIntent = Intent(Intent.ACTION_VIEW, Uri.parse(SHIZUKU_DOWNLOAD_URL))
            startActivity(viewIntent)
            appendLog("INFO", "未检测到 Shizuku，已打开官方下载与无线调试教程页")
        } catch (t: Throwable) {
            Toast.makeText(this, "请访问：$SHIZUKU_DOWNLOAD_URL", Toast.LENGTH_LONG).show()
            appendLog("ERROR", "无法打开浏览器：${t.message}")
        }
    }

    private fun initPythonAndSongs(refreshSongs: Boolean) {
        binding.btnRefreshSongs.isEnabled = false
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val initJson = bridge.ensureRuntimeInitialized()
                val initObj = JSONObject(initJson)
                val savedOffset = initObj.optDouble("offset_ms", -20.0)
                val savedSpeed = initObj.optDouble("note_speed", 10.0)

                val songsJson = bridge.listSongs(refresh = refreshSongs)
                val arr = JSONArray(songsJson)
                val labels = ArrayList<String>(arr.length())
                val map = LinkedHashMap<String, String>(arr.length())
                for (i in 0 until arr.length()) {
                    val item = arr.getJSONObject(i)
                    val mid = item.optString("music_id", "")
                    val title = item.optString("title", mid)
                    val aliasesArr = item.optJSONArray("aliases")
                    val aliasPart = if (aliasesArr != null && aliasesArr.length() > 0) {
                        " / ${aliasesArr.optString(0)}"
                    } else {
                        ""
                    }
                    val label = "$mid - $title$aliasPart"
                    labels.add(label)
                    map[label] = mid.ifBlank { title }
                }

                withContext(Dispatchers.Main) {
                    if (!refreshSongs) {
                        binding.editOffsetMs.setText(String.format(Locale.US, "%.1f", savedOffset))
                        binding.editNoteSpeed.setText(String.format(Locale.US, "%.1f", savedSpeed))
                    }
                    songLabels.clear()
                    songLabels.addAll(labels)
                    songLabelToQuery.clear()
                    songLabelToQuery.putAll(map)
                    val adapter = ArrayAdapter(
                        this@MainActivity,
                        android.R.layout.simple_dropdown_item_1line,
                        songLabels,
                    )
                    binding.inputSong.setAdapter(adapter)
                    appendLog("INFO", "Python 核心就绪，已加载曲库 ${labels.size} 首")
                    refreshPermissionBadges()
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    appendLog("ERROR", "初始化/加载曲库失败：${t.message}")
                }
            } finally {
                withContext(Dispatchers.Main) {
                    binding.btnRefreshSongs.isEnabled = true
                }
            }
        }
    }

    private fun resolveSelectedSongQuery(): String {
        val raw = binding.inputSong.text?.toString()?.trim().orEmpty()
        return songLabelToQuery[raw] ?: raw
    }

    private fun parseOffsetMs(): Double =
        binding.editOffsetMs.text?.toString()?.trim()?.toDoubleOrNull() ?: -20.0

    private fun parseNoteSpeed(): Double =
        (binding.editNoteSpeed.text?.toString()?.trim()?.toDoubleOrNull() ?: 10.0).coerceIn(1.0, 15.0)

    private fun refreshPermissionBadges() {
        val shizukuOk = bridge.touchClient.hasPermission()
        val shizukuBound = bridge.touchClient.isConnected()
        val overlayOk = Settings.canDrawOverlays(this)
        val notifOk = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) ==
                PackageManager.PERMISSION_GRANTED
        } else {
            true
        }
        val captureOk = ScreenCaptureService.isRunning()
        val (cw, ch) = ScreenCaptureService.getFrameSize()
        val capFps = ScreenCaptureService.getCaptureFps()
        val ocrOk = bridge.isOcrReady()

        binding.txtPermSummary.text = buildString {
            append("1. Shizuku 触控：")
            append(
                when {
                    shizukuBound -> "已授权并连接"
                    shizukuOk -> "已授权（待连接）"
                    bridge.touchClient.isShizukuAvailable() -> "运行中（未授权）"
                    else -> "未运行"
                },
            )
            append("\n2. 悬浮窗权限：").append(if (overlayOk) "已授予" else "未授予")
            append("\n3. 通知权限：").append(if (notifOk) "已授予" else "未授予")
            append("\n4. 屏幕共享截帧：")
            append(
                if (captureOk) {
                    if (capFps > 0.0) {
                        String.format(Locale.US, "运行中 (%dx%d, %.1f FPS)", cw, ch, capFps)
                    } else {
                        "运行中 (${cw}x${ch})"
                    }
                } else {
                    "未启动"
                },
            )
            append("\n5. OCR: ").append(if (ocrOk) "离线就绪" else "未就绪")
        }

        val preempted = bridge.isCapturePreempted() && !captureOk
        binding.txtCaptureWarning.visibility = if (preempted) View.VISIBLE else View.GONE
        if (preempted) {
            binding.txtCaptureWarning.text = AndroidHostBridge.CAPTURE_PREEMPTED_MSG
        }
    }

    private fun syncLogsFromBridge() {
        val text = bridge.getRecentLogsText()
        binding.txtLogs.text = if (text.isBlank()) getString(R.string.log_placeholder) else text
        binding.scrollLogs.post {
            binding.scrollLogs.fullScroll(View.FOCUS_DOWN)
        }
    }

    private fun appendLog(level: String, message: String) {
        bridge.recordLog(level, message)
    }
}
