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
import android.os.Process
import android.provider.Settings
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import dev.holoaa.app.R
import dev.holoaa.app.bridge.AndroidHostBridge
import dev.holoaa.app.capture.ScreenCaptureService
import dev.holoaa.app.databinding.ActivityMainBinding
import dev.holoaa.app.shizuku.ShizukuTouchClient
import dev.holoaa.app.update.CoreHotUpdater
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
    private var hasSavedBoardPlan: Boolean = false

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

    private val boardWebViewLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) {
        refreshBoardPlanSummary()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        bridge = AndroidHostBridge.getOrCreate(this)

        Shizuku.addRequestPermissionResultListener(shizukuPermissionListener)
        Shizuku.addBinderReceivedListenerSticky(shizukuBinderListener)

        setupTaskModeAndSpinners()
        setupClickListeners()
        refreshPermissionBadges()
        refreshCoreHotUpdateStatus()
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

    private fun setupTaskModeAndSpinners() {
        val modes = listOf(
            "单机打歌（看谱 10 指）",
            "目标刷分 / 自动清体力",
            "自动补 AP/S",
            "自动点面板（0 钻石保护）",
            "一键日常（7 项全自动，0 钻石保护）",
            "共同演出（公开匹配 / 派对房）",
        )
        binding.spinnerTaskMode.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, modes).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerTaskMode.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                updateModeCardsVisibility(position)
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {
                updateModeCardsVisibility(0)
            }
        }
        binding.spinnerTaskMode.setSelection(0)
        updateModeCardsVisibility(0)

        val diffs = listOf("expert", "hard", "normal", "easy")
        val diffAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, diffs).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerDifficulty.adapter = diffAdapter
        binding.spinnerDifficulty.setSelection(0)

        val farmDiffAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, diffs).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerFarmDifficulty.adapter = farmDiffAdapter
        binding.spinnerFarmDifficulty.setSelection(0)

        val lbOptions = listOf("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "自动", "保持设置")
        val farmLbAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, lbOptions).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerFarmLbCost.adapter = farmLbAdapter
        binding.spinnerFarmLbCost.setSelection(lbOptions.indexOf("自动").coerceAtLeast(0))

        val apsLbAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, lbOptions).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerApsLbCost.adapter = apsLbAdapter
        binding.spinnerApsLbCost.setSelection(0)

        val apsTargets = listOf("AP+S", "仅AP", "仅S")
        val apsTargetAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, apsTargets).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerApsTarget.adapter = apsTargetAdapter
        binding.spinnerApsTarget.setSelection(0)

        val apsDiffOptions = listOf(
            "全难度 (EASY~EXPERT)",
            "EXPERT",
            "HARD",
            "NORMAL",
            "EASY",
        )
        val apsDiffAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, apsDiffOptions).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerApsDifficulties.adapter = apsDiffAdapter
        binding.spinnerApsDifficulties.setSelection(1)

        val multiRoomTypes = listOf("公开匹配 (GRADE)", "派对房间 (PARTY)")
        val multiRoomAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, multiRoomTypes).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerMultiRoomType.adapter = multiRoomAdapter
        binding.spinnerMultiRoomType.setSelection(0)

        val multiDiffAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, diffs).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerMultiDifficulty.adapter = multiDiffAdapter
        binding.spinnerMultiDifficulty.setSelection(0)

        val multiLbAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, lbOptions).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerMultiLbCost.adapter = multiLbAdapter
        binding.spinnerMultiLbCost.setSelection(lbOptions.indexOf("自动").coerceAtLeast(0))
    }

    private fun updateModeCardsVisibility(position: Int) {
        binding.cardModeStandalone.visibility = if (position == 0) View.VISIBLE else View.GONE
        binding.cardModeFarm.visibility = if (position == 1) View.VISIBLE else View.GONE
        binding.cardModeAps.visibility = if (position == 2) View.VISIBLE else View.GONE
        binding.cardModeBoard.visibility = if (position == 3) View.VISIBLE else View.GONE
        binding.cardModeDaily.visibility = if (position == 4) View.VISIBLE else View.GONE
        binding.cardModeMulti.visibility = if (position == 5) View.VISIBLE else View.GONE
        if (position == 3) {
            refreshBoardPlanSummary()
        }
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

        binding.btnCheckHotUpdate.setOnClickListener {
            runCheckHotUpdate()
        }

        binding.btnRollbackCore.setOnClickListener {
            runRollbackBuiltinCore()
        }

        binding.btnRefreshSongs.setOnClickListener {
            initPythonAndSongs(refreshSongs = true)
        }

        binding.btnTestOcr.setOnClickListener {
            runTestOcrOnce()
        }

        binding.btnOpenBoardWebview.setOnClickListener {
            boardWebViewLauncher.launch(Intent(this, BoardWebViewActivity::class.java))
        }

        binding.btnImportBoardClipboard.setOnClickListener {
            importBoardPlanFromClipboard()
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
            val offsetMs = parseOffsetMs()
            val noteSpeed = parseNoteSpeed()
            val modeIdx = binding.spinnerTaskMode.selectedItemPosition

            val songQuery = resolveSelectedSongQuery()
            val diff = binding.spinnerDifficulty.selectedItem?.toString() ?: "expert"
            val loopMode = binding.switchLoop.isChecked
            val autoDetect = binding.switchAutoDetect.isChecked

            var taskMode = "standalone"
            val payload = JSONObject()
            var modeDesc = if (autoDetect) "单机打歌/自动识曲" else "单机打歌/手动选曲"

            when (modeIdx) {
                1 -> {
                    val targetScore = binding.editTargetScore.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull() ?: 0L
                    val clearBoost = binding.switchClearBoost.isChecked
                    if (targetScore <= 0L && !clearBoost) {
                        Toast.makeText(this, "请输入目标分数或勾选「清完体力即停」", Toast.LENGTH_LONG).show()
                        return@setOnClickListener
                    }
                    taskMode = if (targetScore > 0L) "target_score" else "clear_boost"
                    val farmSongRaw = binding.inputFarmSong.text?.toString()?.trim().orEmpty()
                    val farmSong = songLabelToQuery[farmSongRaw] ?: farmSongRaw
                    val farmDiff = binding.spinnerFarmDifficulty.selectedItem?.toString() ?: "expert"
                    val farmRuns = binding.editFarmRuns.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0
                    var lbSel = binding.spinnerFarmLbCost.selectedItem?.toString() ?: "自动"
                    if (taskMode == "clear_boost" && lbSel == "0") {
                        lbSel = "自动"
                        val autoIdx = (0 until binding.spinnerFarmLbCost.count)
                            .firstOrNull { binding.spinnerFarmLbCost.getItemAtPosition(it)?.toString() == "自动" }
                        if (autoIdx != null) {
                            binding.spinnerFarmLbCost.setSelection(autoIdx)
                        }
                        Toast.makeText(this, "清体力模式不能使用 0 能耗，已自动切换为「自动」", Toast.LENGTH_LONG).show()
                        appendLog("WARNING", "清体力模式检测到能耗为 0，已自动切换为「自动」")
                    }

                    payload.put("mode", taskMode)
                    payload.put("target_score", targetScore)
                    payload.put("clear_boost", clearBoost || taskMode == "clear_boost")
                    payload.put("song", farmSong)
                    payload.put("difficulty", farmDiff)
                    payload.put("runs", farmRuns)
                    payload.put("offset_ms", offsetMs)
                    payload.put("note_speed", noteSpeed)
                    applyLbOptionToPayload(payload, lbSel)
                    modeDesc = if (taskMode == "target_score") "目标刷分($targetScore)" else "自动清体力"
                }

                2 -> {
                    taskMode = "ap_s"
                    val apsTarget = when (binding.spinnerApsTarget.selectedItemPosition) {
                        1 -> "ap"
                        2 -> "s"
                        else -> "both"
                    }
                    val apsDiffs = when (binding.spinnerApsDifficulties.selectedItemPosition) {
                        0 -> "all"
                        1 -> "expert"
                        2 -> "hard"
                        3 -> "normal"
                        4 -> "easy"
                        else -> "expert"
                    }
                    val apsRetries = binding.editApsMaxRetries.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(1) ?: 2
                    val lbSel = binding.spinnerApsLbCost.selectedItem?.toString() ?: "0"

                    payload.put("mode", "ap_s")
                    payload.put("ap_s_target", apsTarget)
                    payload.put("ap_s_difficulties", apsDiffs)
                    payload.put("ap_s_max_retries", apsRetries)
                    payload.put("ap_s_use_filter", binding.switchApsUseFilter.isChecked)
                    payload.put("runs", 0)
                    payload.put("offset_ms", offsetMs)
                    payload.put("note_speed", noteSpeed)
                    applyLbOptionToPayload(payload, lbSel)
                    modeDesc = "自动补 AP/S ($apsTarget, $apsDiffs)"
                }

                3 -> {
                    if (!hasSavedBoardPlan) {
                        Toast.makeText(this, "请先通过内置浏览器抓取或从剪贴板导入面板方案", Toast.LENGTH_LONG).show()
                        return@setOnClickListener
                    }
                    taskMode = "board"
                    payload.put("fast_path", true)
                    payload.put("equip_connect_cards", binding.switchBoardConnectCards.isChecked)
                    payload.put("skip_if_matched", binding.switchBoardSkipMatched.isChecked)
                    payload.put("reconcile", binding.switchBoardReconcile.isChecked)
                    payload.put("dry_run", binding.switchBoardDryRun.isChecked)
                    modeDesc = "自动点面板(0钻石保护)"
                }

                4 -> {
                    val jobs = JSONArray()
                    if (binding.switchDailyPark.isChecked) jobs.put("park")
                    if (binding.switchDailyCapsule.isChecked) jobs.put("capsule")
                    if (binding.switchDailyMissions.isChecked) jobs.put("missions")
                    if (binding.switchDailyPass.isChecked) jobs.put("pass")
                    if (binding.switchDailyEvent.isChecked) jobs.put("event")
                    if (binding.switchDailyShop.isChecked) jobs.put("shop")
                    if (binding.switchDailyGifts.isChecked) jobs.put("gifts")
                    if (jobs.length() == 0) {
                        Toast.makeText(this, "请至少勾选 1 项日常任务", Toast.LENGTH_LONG).show()
                        return@setOnClickListener
                    }
                    taskMode = "daily"
                    payload.put("mode", "daily")
                    payload.put("daily_jobs", jobs)
                    payload.put("offset_ms", offsetMs)
                    payload.put("note_speed", noteSpeed)
                    modeDesc = "一键日常(${jobs.length()}项/0钻保护)"
                }

                5 -> {
                    taskMode = if (binding.spinnerMultiRoomType.selectedItemPosition == 1) {
                        "multi_party"
                    } else {
                        "multi_grade"
                    }
                    val multiDiff = binding.spinnerMultiDifficulty.selectedItem?.toString() ?: "expert"
                    val multiRuns = binding.editMultiRuns.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0
                    val multiClearBoost = binding.switchMultiClearBoost.isChecked
                    val multiLbSel = binding.spinnerMultiLbCost.selectedItem?.toString() ?: "自动"

                    payload.put("mode", taskMode)
                    payload.put("difficulty", multiDiff)
                    payload.put("runs", multiRuns)
                    payload.put("clear_boost", multiClearBoost)
                    payload.put("offset_ms", offsetMs)
                    payload.put("note_speed", noteSpeed)
                    applyLbOptionToPayload(payload, multiLbSel)
                    val roomTag = if (taskMode == "multi_party") "派对房" else "公开匹配"
                    modeDesc = "共同演出/$roomTag [$multiDiff]"
                }
            }

            val intent = Intent(this, FloatingControlService::class.java).apply {
                action = FloatingControlService.ACTION_SHOW
                putExtra(FloatingControlService.EXTRA_SONG, songQuery)
                putExtra(FloatingControlService.EXTRA_DIFFICULTY, diff)
                putExtra(FloatingControlService.EXTRA_OFFSET_MS, offsetMs)
                putExtra(FloatingControlService.EXTRA_NOTE_SPEED, noteSpeed)
                putExtra(FloatingControlService.EXTRA_LOOP_MODE, loopMode)
                putExtra(FloatingControlService.EXTRA_AUTO_DETECT, autoDetect)
                putExtra(FloatingControlService.EXTRA_TASK_MODE, taskMode)
                putExtra(FloatingControlService.EXTRA_TASK_PAYLOAD_JSON, payload.toString())
            }
            startService(intent)
            appendLog("INFO", "已开启悬浮控制条（$modeDesc）：offset=${offsetMs}ms")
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

    private fun refreshCoreHotUpdateStatus() {
        val info = CoreHotUpdater.getLocalCoreInfo(this)
        binding.txtCoreStatus.text = if (info.isOverrideActive) {
            val tag = info.gitCommit.ifBlank { info.version.ifBlank { info.bundleSha256.take(8) } }
            "当前核心：热更核心 $tag"
        } else {
            getString(R.string.core_status_builtin)
        }
        binding.btnRollbackCore.isEnabled = info.isOverrideActive
    }

    private fun runCheckHotUpdate() {
        binding.btnCheckHotUpdate.isEnabled = false
        appendLog("INFO", "正在检查核心热更新…")
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val res = CoreHotUpdater.checkUpdate(this@MainActivity)
                withContext(Dispatchers.Main) {
                    refreshCoreHotUpdateStatus()
                    if (!res.compatible || !res.hasUpdate || res.remote == null) {
                        appendLog("INFO", res.message)
                        Toast.makeText(this@MainActivity, res.message, Toast.LENGTH_LONG).show()
                    } else {
                        val meta = res.remote
                        val sizeKb = String.format(Locale.US, "%.1f KiB", meta.sizeBytes / 1024.0)
                        AlertDialog.Builder(this@MainActivity)
                            .setTitle("发现新核心热更新")
                            .setMessage(
                                "版本：${meta.version}\n" +
                                    "提交：${meta.gitCommit.ifBlank { "-" }}\n" +
                                    "体积：$sizeKb（${meta.fileCount} 个文件）\n" +
                                    "构建时间：${meta.builtAtUtc}\n\n" +
                                    "下载校验并安装后重启生效；若启动异常将自动回滚内置核心。",
                            )
                            .setPositiveButton("立即下载更新") { _, _ ->
                                runDownloadAndInstallHotUpdate(meta)
                            }
                            .setNegativeButton("暂不更新", null)
                            .show()
                    }
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    val err = "检查热更新失败：${t.message}"
                    appendLog("WARNING", err)
                    Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                }
            } finally {
                withContext(Dispatchers.Main) {
                    binding.btnCheckHotUpdate.isEnabled = true
                }
            }
        }
    }

    private fun runDownloadAndInstallHotUpdate(meta: CoreHotUpdater.RemoteCoreMeta) {
        binding.btnCheckHotUpdate.isEnabled = false
        appendLog("INFO", "开始下载核心热更包（${meta.gitCommit.ifBlank { meta.version }}）…")
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val installed = CoreHotUpdater.downloadAndInstall(this@MainActivity, meta) { pct ->
                    runOnUiThread {
                        binding.txtCoreStatus.text = "正在下载并校验核心热更包… $pct%"
                    }
                }
                withContext(Dispatchers.Main) {
                    refreshCoreHotUpdateStatus()
                    val tag = installed.gitCommit.ifBlank { installed.version }
                    appendLog("INFO", "核心热更新安装完成（$tag），重启应用后生效")
                    AlertDialog.Builder(this@MainActivity)
                        .setTitle("热更新安装完成")
                        .setMessage("已校验并安装新核心（$tag），是否立即重启 HoloAA 生效？")
                        .setPositiveButton("立即重启生效") { _, _ ->
                            restartAppProcess()
                        }
                        .setNegativeButton("稍后手动重启", null)
                        .show()
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    refreshCoreHotUpdateStatus()
                    val err = "安装热更新失败：${t.message}"
                    appendLog("ERROR", err)
                    Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                }
            } finally {
                withContext(Dispatchers.Main) {
                    binding.btnCheckHotUpdate.isEnabled = true
                }
            }
        }
    }

    private fun runRollbackBuiltinCore() {
        val removed = CoreHotUpdater.rollbackToBuiltin(this)
        refreshCoreHotUpdateStatus()
        if (!removed) {
            Toast.makeText(this, "当前已处于内置核心", Toast.LENGTH_SHORT).show()
            return
        }
        appendLog("INFO", "已清除热更覆盖层，重启应用后恢复内置核心")
        AlertDialog.Builder(this)
            .setTitle("已恢复内置核心")
            .setMessage("已删除热更覆盖包，是否立即重启应用生效？")
            .setPositiveButton("立即重启生效") { _, _ ->
                restartAppProcess()
            }
            .setNegativeButton("稍后重启", null)
            .show()
    }

    private fun restartAppProcess() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                bridge.stopPlay()
            } catch (_: Throwable) {
            }
            withContext(Dispatchers.Main) {
                stopService(Intent(this@MainActivity, FloatingControlService::class.java))
                val launch = packageManager.getLaunchIntentForPackage(packageName)?.apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK)
                }
                if (launch != null) {
                    startActivity(launch)
                }
                finishAffinity()
                Process.killProcess(Process.myPid())
            }
        }
    }

    private fun applyLbOptionToPayload(payload: JSONObject, selection: String) {
        when (selection) {
            "自动" -> {
                payload.put("lb_auto", true)
            }
            "保持设置" -> {
                payload.put("lb_auto", false)
            }
            else -> {
                payload.put("lb_auto", false)
                val v = selection.toIntOrNull()
                if (v != null) {
                    payload.put("lb_cost", v)
                }
            }
        }
    }

    private fun importBoardPlanFromClipboard() {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = cm.primaryClip
        val raw = if (clip != null && clip.itemCount > 0) {
            clip.getItemAt(0).coerceToText(this)?.toString().orEmpty()
        } else {
            ""
        }
        if (raw.isBlank()) {
            Toast.makeText(this, "剪贴板为空，请先复制 holodori.best 面板 JSON", Toast.LENGTH_LONG).show()
            return
        }
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val resJson = bridge.saveBoardPlanJson(raw)
                val obj = JSONObject(resJson)
                withContext(Dispatchers.Main) {
                    if (obj.optBoolean("ok", false)) {
                        val mc = obj.optInt("member_count", 0)
                        val resets = obj.optInt("total_resets", 0)
                        val unlocks = obj.optInt("total_unlocks", 0)
                        val cards = obj.optInt("total_connect_cards", 0)
                        val msg = "已从剪贴板导入面板方案：$mc 名成员（重置 $resets / 解锁 $unlocks / 连结卡 $cards）"
                        appendLog("INFO", msg)
                        Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                        refreshBoardPlanSummary()
                    } else {
                        val err = obj.optString("error", "导入失败")
                        appendLog("WARNING", "导入面板 JSON 失败：$err")
                        Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                    }
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    appendLog("ERROR", "导入面板 JSON 异常：${t.message}")
                }
            }
        }
    }

    private fun refreshBoardPlanSummary() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val resJson = bridge.getSavedBoardPlanSummary()
                val obj = JSONObject(resJson)
                withContext(Dispatchers.Main) {
                    val exists = obj.optBoolean("ok", false) && obj.optBoolean("exists", false)
                    hasSavedBoardPlan = exists
                    if (!exists) {
                        binding.txtBoardSummary.text = getString(R.string.board_summary_empty)
                    } else {
                        val mc = obj.optInt("member_count", 0)
                        val resets = obj.optInt("total_resets", 0)
                        val unlocks = obj.optInt("total_unlocks", 0)
                        val cards = obj.optInt("total_connect_cards", 0)
                        val membersArr = obj.optJSONArray("members")
                        val names = mutableListOf<String>()
                        if (membersArr != null) {
                            for (i in 0 until membersArr.length().coerceAtMost(6)) {
                                names.add(membersArr.getJSONObject(i).optString("member", ""))
                            }
                        }
                        val tail = if (names.isNotEmpty()) "\n成员：${names.joinToString("、")}" else ""
                        binding.txtBoardSummary.text =
                            "已就绪面板方案：$mc 名成员（重置 $resets / 解锁 $unlocks / 连结卡 $cards）$tail"
                    }
                }
            } catch (_: Throwable) {
            }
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
                    val farmSongAdapter = ArrayAdapter(
                        this@MainActivity,
                        android.R.layout.simple_dropdown_item_1line,
                        songLabels,
                    )
                    binding.inputFarmSong.setAdapter(farmSongAdapter)
                    appendLog("INFO", "Python 核心就绪，已加载曲库 ${labels.size} 首")
                    refreshPermissionBadges()
                    refreshCoreHotUpdateStatus()
                    refreshBoardPlanSummary()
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
