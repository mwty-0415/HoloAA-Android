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
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.provider.Settings
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.Spinner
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
import dev.holoaa.app.databinding.ViewHumanizeSectionBinding
import dev.holoaa.app.databinding.ViewLiveTaskSectionBinding
import dev.holoaa.app.shizuku.ShizukuTouchClient
import dev.holoaa.app.update.CoreHotUpdater
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import rikka.shizuku.Shizuku
import java.io.File
import java.util.Locale

/**
 * 独立 Android APK 主界面：
 * - 权限检查向导（Shizuku 授权 + 小米/澎湃OS「USB调试（安全设置）」提示、悬浮窗、通知、屏幕共享）；
 * - 核心热更新卡片；
 * - 多任务连续队列总览（与常驻悬浮窗实时双向同步，一次开启无需切换重按）；
 * - 8 个独立模式全量 PC 配置编辑器（所有修改自动持久化至 `android_ui_state.json`）；
 * - 全局打歌偏移/流速、任务推送通知（密钥遮罩防泄露）、调试截图管理与相册导出、实时运行日志。
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val SHIZUKU_PACKAGE = "moe.shizuku.privileged.api"
        private const val SHIZUKU_DOWNLOAD_URL = "https://shizuku.rikka.app/zh-hans/download/"
        private const val AUTO_SAVE_DEBOUNCE_MS = 250L
    }

    private lateinit var binding: ActivityMainBinding
    private lateinit var bridge: AndroidHostBridge
    private val mainHandler = Handler(Looper.getMainLooper())

    private val songLabels = mutableListOf<String>()
    private val songLabelToQuery = linkedMapOf<String, String>()
    private var hasSavedBoardPlan: Boolean = false
    private var bindingDepth: Int = 0
    private val isBindingUi: Boolean
        get() = bindingDepth > 0
    private var hasPendingSave: Boolean = false

    private inline fun runWhileBinding(deferUnlock: Boolean = false, block: () -> Unit) {
        bindingDepth++
        try {
            block()
        } finally {
            if (deferUnlock) {
                binding.root.post {
                    bindingDepth = (bindingDepth - 1).coerceAtLeast(0)
                }
            } else {
                bindingDepth = (bindingDepth - 1).coerceAtLeast(0)
            }
        }
    }

    private fun setSpinnerSelection(spinner: Spinner, position: Int) {
        spinner.tag = position
        spinner.setSelection(position, false)
    }

    private val pendingSaveRunnable = Runnable {
        hasPendingSave = false
        persistCurrentUiToStore()
    }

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

    private val bridgeStateListener = object : AndroidHostBridge.StateListener {
        override fun onUiStateChanged() {
            runOnUiThread {
                if (isBindingUi) return@runOnUiThread
                val st = AndroidUiStateStore.getCachedState()
                runWhileBinding {
                    renderQueueSummary(st)
                    binding.switchContinueOnError.isChecked = st.continueOnError
                    if (!binding.editOffsetMs.hasFocus()) {
                        binding.editOffsetMs.setText(String.format(Locale.US, "%.1f", st.offsetMs))
                    }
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
        val initialState = AndroidUiStateStore.preloadFromDiskSync(this)

        Shizuku.addRequestPermissionResultListener(shizukuPermissionListener)
        Shizuku.addBinderReceivedListenerSticky(shizukuBinderListener)

        runWhileBinding(deferUnlock = true) {
            setupTaskModeAndSpinners()
            setupAutoPersistListeners()
            setupClickListeners()
            applyStateToUi(initialState)
        }
        refreshPermissionBadges()
        refreshCoreHotUpdateStatus()
        binding.txtDebugDirPath.text = "目录：${bridge.getDebugDirPath()}"
        initPythonAndSongs(refreshSongs = false)
    }

    override fun onStart() {
        super.onStart()
        bridge.addLogListener(bridgeLogListener)
        bridge.addStateListener(bridgeStateListener)
        syncLogsFromBridge()
        refreshPermissionBadges()
        renderQueueSummary(AndroidUiStateStore.getCachedState())
    }

    override fun onResume() {
        super.onResume()
        syncLogsFromBridge()
        refreshPermissionBadges()
        renderQueueSummary(AndroidUiStateStore.getCachedState())
        refreshDebugScreenshotsStatus()
    }

    override fun onPause() {
        flushPendingSaveNow()
        super.onPause()
    }

    override fun onStop() {
        bridge.removeLogListener(bridgeLogListener)
        bridge.removeStateListener(bridgeStateListener)
        super.onStop()
    }

    override fun onDestroy() {
        mainHandler.removeCallbacks(pendingSaveRunnable)
        Shizuku.removeRequestPermissionResultListener(shizukuPermissionListener)
        Shizuku.removeBinderReceivedListener(shizukuBinderListener)
        super.onDestroy()
    }

    private fun makeSpinnerAdapter(items: List<String>): ArrayAdapter<String> =
        ArrayAdapter(this, android.R.layout.simple_spinner_item, items).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }

    private fun setupTaskModeAndSpinners() {
        val modeLabels = listOf(
            "1. 一键日常（7 项全自动，0 钻石保护）",
            "2. 单人清体力（Solo 清体/刷活动）",
            "3. 多人公开匹配（GRADE 共同演出）",
            "4. 多人派对房（PARTY 组排，含退房保护）",
            "5. 目标刷分（精准刷分停止）",
            "6. 自动补 AP/S（多难度筛选补标）",
            "7. 自动点面板（0 钻石保护）",
            "8. 单机打歌（看谱 10 指 / 实时视觉）",
        )
        binding.spinnerTaskMode.adapter = makeSpinnerAdapter(modeLabels)
        watchSpinner(binding.spinnerTaskMode) { position, _ ->
            updateModeCardsVisibility(position)
        }

        setupLiveSectionSpinners(
            section = binding.cardModeClearSolo,
            hint = "单人清体力：支持看谱 / 视觉 / AUTO券、歌单轮询、活动停止目标与 0 钻石道具回体",
            showTargetScore = false,
            showMultiOptions = false,
            showEventTargets = true,
            showClearBoost = true,
            defaultLbCost = "自动",
        )
        setupLiveSectionSpinners(
            section = binding.cardModeMultiGrade,
            hint = "多人公开匹配（GRADE）：默认开启 Pickup 加成曲；切领队默认关闭以防耗时",
            showTargetScore = false,
            showMultiOptions = true,
            showEventTargets = true,
            showClearBoost = true,
            defaultLbCost = "自动",
        )
        setupLiveSectionSpinners(
            section = binding.cardModeMultiParty,
            hint = "多人派对房（PARTY）：默认 0 能耗、不清体即停、含退房保护与 Pickup 默认开启",
            showTargetScore = false,
            showMultiOptions = true,
            showEventTargets = true,
            showClearBoost = true,
            defaultLbCost = "0",
        )
        setupLiveSectionSpinners(
            section = binding.cardModeTargetScore,
            hint = "目标刷分：单人达到目标分数后自动停止，默认 0 能耗",
            showTargetScore = true,
            showMultiOptions = false,
            showEventTargets = false,
            showClearBoost = false,
            defaultLbCost = "0",
        )

        binding.spinnerApsTarget.adapter = makeSpinnerAdapter(AndroidUiStateStore.APS_TARGET_LABELS)
        binding.spinnerApsPlayMethod.adapter = makeSpinnerAdapter(AndroidUiStateStore.PLAY_METHOD_LABELS)
        binding.spinnerApsLbCost.adapter = makeSpinnerAdapter(AndroidUiStateStore.LB_COST_OPTIONS)

        binding.spinnerStandalonePlayMethod.adapter = makeSpinnerAdapter(AndroidUiStateStore.STANDALONE_PLAY_METHOD_LABELS)
        binding.spinnerDifficulty.adapter = makeSpinnerAdapter(AndroidUiStateStore.DIFFICULTY_VALUES)

        binding.spinnerNotifyChannel.adapter = makeSpinnerAdapter(AndroidUiStateStore.NOTIFY_CHANNEL_LABELS)

        setSpinnerSelection(binding.spinnerTaskMode, 0)
        updateModeCardsVisibility(0)
    }

    private fun setupLiveSectionSpinners(
        section: ViewLiveTaskSectionBinding,
        hint: String,
        showTargetScore: Boolean,
        showMultiOptions: Boolean,
        showEventTargets: Boolean,
        showClearBoost: Boolean,
        defaultLbCost: String,
    ) {
        section.txtLiveModeHint.text = hint
        section.layoutTargetScoreRow.visibility = if (showTargetScore) View.VISIBLE else View.GONE
        section.layoutMultiOptions.visibility = if (showMultiOptions) View.VISIBLE else View.GONE
        section.layoutEventTargets.visibility = if (showEventTargets) View.VISIBLE else View.GONE
        section.switchLiveClearBoost.visibility = if (showClearBoost) View.VISIBLE else View.GONE

        section.spinnerLivePlayMethod.adapter = makeSpinnerAdapter(AndroidUiStateStore.PLAY_METHOD_LABELS)
        section.spinnerLiveDifficulty.adapter = makeSpinnerAdapter(AndroidUiStateStore.DIFFICULTY_VALUES)
        section.spinnerLiveSongMode.adapter = makeSpinnerAdapter(AndroidUiStateStore.SONG_MODE_LABELS)
        section.spinnerLiveLbCost.adapter = makeSpinnerAdapter(AndroidUiStateStore.LB_COST_OPTIONS)
        val lbIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf(defaultLbCost).coerceAtLeast(0)
        setSpinnerSelection(section.spinnerLiveLbCost, lbIdx)
    }

    private fun updateModeCardsVisibility(position: Int) {
        binding.cardModeDaily.visibility = if (position == 0) View.VISIBLE else View.GONE
        binding.cardModeClearSolo.root.visibility = if (position == 1) View.VISIBLE else View.GONE
        binding.cardModeMultiGrade.root.visibility = if (position == 2) View.VISIBLE else View.GONE
        binding.cardModeMultiParty.root.visibility = if (position == 3) View.VISIBLE else View.GONE
        binding.cardModeTargetScore.root.visibility = if (position == 4) View.VISIBLE else View.GONE
        binding.cardModeAps.visibility = if (position == 5) View.VISIBLE else View.GONE
        binding.cardModeBoard.visibility = if (position == 6) View.VISIBLE else View.GONE
        binding.cardModeStandalone.visibility = if (position == 7) View.VISIBLE else View.GONE
        if (position == 6) {
            refreshBoardPlanSummary()
        }
    }

    private fun scheduleDebouncedSave() {
        if (isBindingUi) return
        hasPendingSave = true
        mainHandler.removeCallbacks(pendingSaveRunnable)
        mainHandler.postDelayed(pendingSaveRunnable, AUTO_SAVE_DEBOUNCE_MS)
    }

    private fun flushPendingSaveNow() {
        if (!hasPendingSave) return
        mainHandler.removeCallbacks(pendingSaveRunnable)
        hasPendingSave = false
        persistCurrentUiToStore()
    }

    private fun watchText(edit: EditText) {
        edit.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                scheduleDebouncedSave()
            }
        })
    }

    private fun watchSpinner(spinner: Spinner, onChanged: ((Int, Boolean) -> Unit)? = null) {
        spinner.tag = spinner.selectedItemPosition
        spinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val prevPos = spinner.tag as? Int
                spinner.tag = position
                val userChanged = !isBindingUi && prevPos != position
                onChanged?.invoke(position, userChanged)
                if (!userChanged) {
                    return
                }
                persistCurrentUiToStore()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun wireHumanizeSection(h: ViewHumanizeSectionBinding) {
        h.switchHumanizeEnabled.setOnCheckedChangeListener { _, checked ->
            h.layoutHumanizeFields.visibility = if (checked) View.VISIBLE else View.GONE
            if (!isBindingUi) {
                persistCurrentUiToStore()
            }
        }
        watchText(h.editHumanizeCount)
        watchText(h.editHumanizeMinMs)
        watchText(h.editHumanizeMaxMs)
    }

    private fun wireLiveSectionListeners(section: ViewLiveTaskSectionBinding, enforceNonZeroWhenClearBoost: Boolean) {
        watchSpinner(section.spinnerLivePlayMethod) { pos, _ ->
            val isChart = AndroidUiStateStore.PLAY_METHOD_VALUES.getOrNull(pos) == "chart"
            section.humanize.root.visibility = if (isChart) View.VISIBLE else View.GONE
        }
        watchSpinner(section.spinnerLiveDifficulty)
        watchSpinner(section.spinnerLiveSongMode) { pos, _ ->
            val sm = AndroidUiStateStore.SONG_MODE_VALUES.getOrNull(pos) ?: "current"
            section.editLiveSongList.visibility = if (sm == "list") View.VISIBLE else View.GONE
            section.inputLiveSong.visibility = if (sm == "random") View.GONE else View.VISIBLE
        }
        watchSpinner(section.spinnerLiveLbCost) { pos, userChanged ->
            if (userChanged && enforceNonZeroWhenClearBoost && section.switchLiveClearBoost.isChecked) {
                val lbSel = AndroidUiStateStore.LB_COST_OPTIONS.getOrNull(pos)
                if (lbSel == "0") {
                    val autoIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf("自动").coerceAtLeast(0)
                    setSpinnerSelection(section.spinnerLiveLbCost, autoIdx)
                    Toast.makeText(this, "清体力模式不能使用 0 能耗，已自动切换为「自动」", Toast.LENGTH_LONG).show()
                    appendLog("WARNING", "清体力模式检测到能耗为 0，已自动切换为「自动」")
                }
            }
        }
        watchText(section.editLiveTargetScore)
        watchText(section.inputLiveSong)
        watchText(section.editLiveSongList)
        watchText(section.editLiveRuns)
        watchText(section.editTargetEventPt)
        watchText(section.editTargetEventBadges)
        watchText(section.editLiveLbRefillLimit)

        section.switchLiveClearBoost.setOnCheckedChangeListener { _, checked ->
            if (!isBindingUi && enforceNonZeroWhenClearBoost && checked) {
                val lbSel = section.spinnerLiveLbCost.selectedItem?.toString()
                if (lbSel == "0") {
                    val autoIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf("自动").coerceAtLeast(0)
                    setSpinnerSelection(section.spinnerLiveLbCost, autoIdx)
                    Toast.makeText(this, "清体力模式不能使用 0 能耗，已自动切换为「自动」", Toast.LENGTH_LONG).show()
                }
            }
            if (!isBindingUi) persistCurrentUiToStore()
        }
        section.switchMultiPickup.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }
        section.switchMultiReselectLeader.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }
        section.switchLiveLbRefill.setOnCheckedChangeListener { _, checked ->
            section.layoutLiveLbRefillLimit.visibility = if (checked) View.VISIBLE else View.GONE
            if (!isBindingUi) persistCurrentUiToStore()
        }
        wireHumanizeSection(section.humanize)
    }

    private fun setupAutoPersistListeners() {
        binding.switchContinueOnError.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }

        // 1. Daily
        val dailySwitches = listOf(
            binding.switchDailyPark,
            binding.switchDailyCapsule,
            binding.switchDailyMissions,
            binding.switchDailyPass,
            binding.switchDailyEvent,
            binding.switchDailyShop,
            binding.switchDailyGifts,
        )
        for (sw in dailySwitches) {
            sw.setOnCheckedChangeListener { _, _ ->
                if (!isBindingUi) persistCurrentUiToStore()
            }
        }

        // 2-5. Live sections
        wireLiveSectionListeners(binding.cardModeClearSolo, enforceNonZeroWhenClearBoost = true)
        wireLiveSectionListeners(binding.cardModeMultiGrade, enforceNonZeroWhenClearBoost = true)
        wireLiveSectionListeners(binding.cardModeMultiParty, enforceNonZeroWhenClearBoost = false)
        wireLiveSectionListeners(binding.cardModeTargetScore, enforceNonZeroWhenClearBoost = false)

        // 6. AP/S
        watchSpinner(binding.spinnerApsTarget)
        watchSpinner(binding.spinnerApsPlayMethod) { pos, _ ->
            val isChart = AndroidUiStateStore.PLAY_METHOD_VALUES.getOrNull(pos) == "chart"
            binding.humanizeAps.root.visibility = if (isChart) View.VISIBLE else View.GONE
        }
        watchSpinner(binding.spinnerApsLbCost)
        for (cb in listOf(binding.chkApsEasy, binding.chkApsNormal, binding.chkApsHard, binding.chkApsExpert)) {
            cb.setOnCheckedChangeListener { _, _ ->
                if (!isBindingUi) persistCurrentUiToStore()
            }
        }
        watchText(binding.editApsMaxRetries)
        watchText(binding.editApsRuns)
        watchText(binding.editApsLbRefillLimit)
        binding.switchApsUseFilter.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }
        binding.switchApsLbRefill.setOnCheckedChangeListener { _, checked ->
            binding.layoutApsLbRefillLimit.visibility = if (checked) View.VISIBLE else View.GONE
            if (!isBindingUi) persistCurrentUiToStore()
        }
        wireHumanizeSection(binding.humanizeAps)

        // 7. Board
        for (sw in listOf(
            binding.switchBoardFastPath,
            binding.switchBoardConnectCards,
            binding.switchBoardSkipMatched,
            binding.switchBoardReconcile,
            binding.switchBoardDryRun,
        )) {
            sw.setOnCheckedChangeListener { _, _ ->
                if (!isBindingUi) persistCurrentUiToStore()
            }
        }

        // 8. Standalone
        watchSpinner(binding.spinnerStandalonePlayMethod) { pos, _ ->
            val isChart = AndroidUiStateStore.STANDALONE_PLAY_METHOD_VALUES.getOrNull(pos) == "chart"
            binding.humanizeStandalone.root.visibility = if (isChart) View.VISIBLE else View.GONE
        }
        watchSpinner(binding.spinnerDifficulty)
        watchText(binding.inputSong)
        binding.switchAutoDetect.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }
        binding.switchLoop.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }
        binding.switchStandaloneNoLifeGuard.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }
        wireHumanizeSection(binding.humanizeStandalone)

        // Global + Notify
        watchText(binding.editOffsetMs)
        watchText(binding.editVisionOffsetMs)
        watchText(binding.editNoteSpeed)
        watchSpinner(binding.spinnerNotifyChannel)
        watchText(binding.editNotifyTarget)
        for (cb in listOf(binding.chkNotifyDone, binding.chkNotifyError, binding.chkNotifyMaintenance)) {
            cb.setOnCheckedChangeListener { _, _ ->
                if (!isBindingUi) persistCurrentUiToStore()
            }
        }
    }

    private fun applyHumanizeToUi(h: ViewHumanizeSectionBinding, cfg: AndroidUiStateStore.HumanizeConfig, isChart: Boolean) {
        h.root.visibility = if (isChart) View.VISIBLE else View.GONE
        h.switchHumanizeEnabled.isChecked = cfg.enabled
        h.layoutHumanizeFields.visibility = if (cfg.enabled) View.VISIBLE else View.GONE
        h.editHumanizeCount.setText(cfg.count.toString())
        h.editHumanizeMinMs.setText(String.format(Locale.US, "%.0f", cfg.minMs))
        h.editHumanizeMaxMs.setText(String.format(Locale.US, "%.0f", cfg.maxMs))
    }

    private fun readHumanizeFromUi(h: ViewHumanizeSectionBinding): AndroidUiStateStore.HumanizeConfig {
        val cnt = h.editHumanizeCount.text?.toString()?.trim()?.toIntOrNull()?.coerceIn(0, 500) ?: 8
        val minMs = h.editHumanizeMinMs.text?.toString()?.trim()?.toDoubleOrNull()?.coerceIn(0.0, 120.0) ?: 28.0
        val maxMs = h.editHumanizeMaxMs.text?.toString()?.trim()?.toDoubleOrNull()?.coerceIn(0.0, 120.0) ?: 42.0
        return AndroidUiStateStore.HumanizeConfig(
            enabled = h.switchHumanizeEnabled.isChecked,
            count = cnt,
            minMs = minOf(minMs, maxMs),
            maxMs = maxOf(minMs, maxMs),
        )
    }

    private fun applyLiveSectionToUi(section: ViewLiveTaskSectionBinding, cfg: AndroidUiStateStore.LiveTaskConfig) {
        val pmIdx = AndroidUiStateStore.PLAY_METHOD_VALUES.indexOf(cfg.playMethod).coerceAtLeast(0)
        setSpinnerSelection(section.spinnerLivePlayMethod, pmIdx)
        val diffIdx = AndroidUiStateStore.DIFFICULTY_VALUES.indexOf(cfg.difficulty).coerceAtLeast(0)
        setSpinnerSelection(section.spinnerLiveDifficulty, diffIdx)
        val smIdx = AndroidUiStateStore.SONG_MODE_VALUES.indexOf(cfg.songMode).coerceAtLeast(0)
        setSpinnerSelection(section.spinnerLiveSongMode, smIdx)
        section.inputLiveSong.setText(cfg.song)
        section.editLiveSongList.setText(cfg.songList)
        section.inputLiveSong.visibility = if (cfg.songMode == "random") View.GONE else View.VISIBLE
        section.editLiveSongList.visibility = if (cfg.songMode == "list") View.VISIBLE else View.GONE

        val lbIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf(cfg.lbCost).coerceAtLeast(0)
        setSpinnerSelection(section.spinnerLiveLbCost, lbIdx)
        section.editLiveRuns.setText(cfg.runs.toString())
        section.switchLiveClearBoost.isChecked = cfg.clearBoost
        section.switchMultiPickup.isChecked = cfg.multiPickup
        section.switchMultiReselectLeader.isChecked = cfg.multiReselectLeader
        section.editTargetEventPt.setText(cfg.targetEventPt.toString())
        section.editTargetEventBadges.setText(cfg.targetEventBadges.toString())
        section.editLiveTargetScore.setText(if (cfg.targetScore > 0L) cfg.targetScore.toString() else "")
        section.switchLiveLbRefill.isChecked = cfg.lbRefill
        section.layoutLiveLbRefillLimit.visibility = if (cfg.lbRefill) View.VISIBLE else View.GONE
        section.editLiveLbRefillLimit.setText(cfg.lbRefillLimit.toString())
        applyHumanizeToUi(section.humanize, cfg.humanize, isChart = cfg.playMethod == "chart")
    }

    private fun readLiveSectionFromUi(
        section: ViewLiveTaskSectionBinding,
        isMulti: Boolean,
        isTargetScore: Boolean,
    ): AndroidUiStateStore.LiveTaskConfig {
        val pm = AndroidUiStateStore.PLAY_METHOD_VALUES
            .getOrElse(section.spinnerLivePlayMethod.selectedItemPosition) { "chart" }
        val diff = AndroidUiStateStore.DIFFICULTY_VALUES
            .getOrElse(section.spinnerLiveDifficulty.selectedItemPosition) { "expert" }
        val sm = AndroidUiStateStore.SONG_MODE_VALUES
            .getOrElse(section.spinnerLiveSongMode.selectedItemPosition) { "current" }
        val rawSong = section.inputLiveSong.text?.toString()?.trim().orEmpty()
        val resolvedSong = songLabelToQuery[rawSong] ?: rawSong
        val lb = AndroidUiStateStore.LB_COST_OPTIONS
            .getOrElse(section.spinnerLiveLbCost.selectedItemPosition) { "自动" }
        val runs = section.editLiveRuns.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0
        val pt = section.editTargetEventPt.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L
        val badges = section.editTargetEventBadges.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L
        val tScore = section.editLiveTargetScore.text?.toString()?.replace(",", "")?.trim()?.toLongOrNull()?.coerceAtLeast(0L) ?: 0L
        val refillLimit = section.editLiveLbRefillLimit.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0

        return AndroidUiStateStore.LiveTaskConfig(
            playMethod = pm,
            difficulty = diff,
            songMode = sm,
            song = resolvedSong,
            songList = section.editLiveSongList.text?.toString()?.trim().orEmpty(),
            lbCost = lb,
            runs = runs,
            clearBoost = if (isTargetScore) false else section.switchLiveClearBoost.isChecked,
            lbRefill = section.switchLiveLbRefill.isChecked,
            lbRefillLimit = refillLimit,
            targetEventPt = if (isTargetScore) 0L else pt,
            targetEventBadges = if (isTargetScore) 0L else badges,
            targetScore = if (isTargetScore) tScore else 0L,
            multiPickup = if (isMulti) section.switchMultiPickup.isChecked else false,
            multiReselectLeader = if (isMulti) section.switchMultiReselectLeader.isChecked else false,
            humanize = readHumanizeFromUi(section.humanize),
        )
    }

    private fun applyStateToUi(state: AndroidUiStateStore.AndroidUiState) {
        runWhileBinding(deferUnlock = true) {
            binding.switchContinueOnError.isChecked = state.continueOnError
            renderQueueSummary(state)

            val editIdx = AndroidUiStateStore.ALL_TASK_KEYS.indexOf(state.selectedEditMode).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerTaskMode, editIdx)
            updateModeCardsVisibility(editIdx)

            // 1. Daily
            binding.switchDailyPark.isChecked = state.daily.park
            binding.switchDailyCapsule.isChecked = state.daily.capsule
            binding.switchDailyMissions.isChecked = state.daily.missions
            binding.switchDailyPass.isChecked = state.daily.pass
            binding.switchDailyEvent.isChecked = state.daily.event
            binding.switchDailyShop.isChecked = state.daily.shop
            binding.switchDailyGifts.isChecked = state.daily.gifts

            // 2-5. Live sections
            applyLiveSectionToUi(binding.cardModeClearSolo, state.clearSolo)
            applyLiveSectionToUi(binding.cardModeMultiGrade, state.multiGrade)
            applyLiveSectionToUi(binding.cardModeMultiParty, state.multiParty)
            applyLiveSectionToUi(binding.cardModeTargetScore, state.targetScore)

            // 6. AP/S
            val apsTgtIdx = AndroidUiStateStore.APS_TARGET_VALUES.indexOf(state.apS.target).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerApsTarget, apsTgtIdx)
            val apsPmIdx = AndroidUiStateStore.PLAY_METHOD_VALUES.indexOf(state.apS.playMethod).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerApsPlayMethod, apsPmIdx)
            binding.chkApsEasy.isChecked = state.apS.diffEasy
            binding.chkApsNormal.isChecked = state.apS.diffNormal
            binding.chkApsHard.isChecked = state.apS.diffHard
            binding.chkApsExpert.isChecked = state.apS.diffExpert
            binding.editApsMaxRetries.setText(state.apS.maxRetries.toString())
            binding.editApsRuns.setText(state.apS.runs.toString())
            val apsLbIdx = AndroidUiStateStore.LB_COST_OPTIONS.indexOf(state.apS.lbCost).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerApsLbCost, apsLbIdx)
            binding.switchApsUseFilter.isChecked = state.apS.useFilter
            binding.switchApsLbRefill.isChecked = state.apS.lbRefill
            binding.layoutApsLbRefillLimit.visibility = if (state.apS.lbRefill) View.VISIBLE else View.GONE
            binding.editApsLbRefillLimit.setText(state.apS.lbRefillLimit.toString())
            applyHumanizeToUi(binding.humanizeAps, state.apS.humanize, isChart = state.apS.playMethod == "chart")

            // 7. Board
            binding.switchBoardFastPath.isChecked = state.board.fastPath
            binding.switchBoardConnectCards.isChecked = state.board.equipConnectCards
            binding.switchBoardSkipMatched.isChecked = state.board.skipIfMatched
            binding.switchBoardReconcile.isChecked = state.board.reconcile
            binding.switchBoardDryRun.isChecked = state.board.dryRun

            // 8. Standalone
            val stPmIdx = AndroidUiStateStore.STANDALONE_PLAY_METHOD_VALUES.indexOf(state.standalone.playMethod).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerStandalonePlayMethod, stPmIdx)
            binding.inputSong.setText(state.standalone.songQuery)
            binding.switchAutoDetect.isChecked = state.standalone.autoDetect
            val stDiffIdx = AndroidUiStateStore.DIFFICULTY_VALUES.indexOf(state.standalone.difficulty).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerDifficulty, stDiffIdx)
            binding.switchLoop.isChecked = state.standalone.loopMode
            binding.switchStandaloneNoLifeGuard.isChecked = state.standalone.noLifeGuard
            applyHumanizeToUi(
                binding.humanizeStandalone,
                state.standalone.humanize,
                isChart = state.standalone.playMethod == "chart",
            )

            // Global + Notify
            binding.editOffsetMs.setText(String.format(Locale.US, "%.1f", state.offsetMs))
            binding.editVisionOffsetMs.setText(String.format(Locale.US, "%.1f", state.visionOffsetMs))
            binding.editNoteSpeed.setText(String.format(Locale.US, "%.1f", state.noteSpeed))
            val chIdx = AndroidUiStateStore.NOTIFY_CHANNEL_VALUES.indexOf(state.notifyChannel).coerceAtLeast(0)
            setSpinnerSelection(binding.spinnerNotifyChannel, chIdx)
            binding.editNotifyTarget.setText(state.notifyTarget)
            binding.chkNotifyDone.isChecked = state.notifyEventDone
            binding.chkNotifyError.isChecked = state.notifyEventError
            binding.chkNotifyMaintenance.isChecked = state.notifyEventMaintenance
        }
    }

    private fun collectStateFromUi(): AndroidUiStateStore.AndroidUiState {
        val currentQueue = AndroidUiStateStore.getCachedState().queueItems
        val selectedKey = AndroidUiStateStore.ALL_TASK_KEYS
            .getOrElse(binding.spinnerTaskMode.selectedItemPosition) { AndroidUiStateStore.TASK_DAILY }

        val daily = AndroidUiStateStore.DailyConfig(
            park = binding.switchDailyPark.isChecked,
            capsule = binding.switchDailyCapsule.isChecked,
            missions = binding.switchDailyMissions.isChecked,
            pass = binding.switchDailyPass.isChecked,
            event = binding.switchDailyEvent.isChecked,
            shop = binding.switchDailyShop.isChecked,
            gifts = binding.switchDailyGifts.isChecked,
        )

        val aps = AndroidUiStateStore.ApSConfig(
            target = AndroidUiStateStore.APS_TARGET_VALUES
                .getOrElse(binding.spinnerApsTarget.selectedItemPosition) { "both" },
            playMethod = AndroidUiStateStore.PLAY_METHOD_VALUES
                .getOrElse(binding.spinnerApsPlayMethod.selectedItemPosition) { "chart" },
            diffEasy = binding.chkApsEasy.isChecked,
            diffNormal = binding.chkApsNormal.isChecked,
            diffHard = binding.chkApsHard.isChecked,
            diffExpert = binding.chkApsExpert.isChecked,
            maxRetries = binding.editApsMaxRetries.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(1) ?: 2,
            runs = binding.editApsRuns.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            lbCost = AndroidUiStateStore.LB_COST_OPTIONS
                .getOrElse(binding.spinnerApsLbCost.selectedItemPosition) { "0" },
            useFilter = binding.switchApsUseFilter.isChecked,
            lbRefill = binding.switchApsLbRefill.isChecked,
            lbRefillLimit = binding.editApsLbRefillLimit.text?.toString()?.trim()?.toIntOrNull()?.coerceAtLeast(0) ?: 0,
            humanize = readHumanizeFromUi(binding.humanizeAps),
        )

        val board = AndroidUiStateStore.BoardConfig(
            fastPath = binding.switchBoardFastPath.isChecked,
            equipConnectCards = binding.switchBoardConnectCards.isChecked,
            skipIfMatched = binding.switchBoardSkipMatched.isChecked,
            reconcile = binding.switchBoardReconcile.isChecked,
            dryRun = binding.switchBoardDryRun.isChecked,
        )

        val standalone = AndroidUiStateStore.StandaloneConfig(
            playMethod = AndroidUiStateStore.STANDALONE_PLAY_METHOD_VALUES
                .getOrElse(binding.spinnerStandalonePlayMethod.selectedItemPosition) { "chart" },
            songQuery = resolveSelectedSongQuery(),
            autoDetect = binding.switchAutoDetect.isChecked,
            difficulty = AndroidUiStateStore.DIFFICULTY_VALUES
                .getOrElse(binding.spinnerDifficulty.selectedItemPosition) { "expert" },
            loopMode = binding.switchLoop.isChecked,
            noLifeGuard = binding.switchStandaloneNoLifeGuard.isChecked,
            humanize = readHumanizeFromUi(binding.humanizeStandalone),
        )

        val notifyChannel = AndroidUiStateStore.NOTIFY_CHANNEL_VALUES
            .getOrElse(binding.spinnerNotifyChannel.selectedItemPosition) { "" }

        return AndroidUiStateStore.AndroidUiState(
            offsetMs = parseOffsetMs(),
            visionOffsetMs = parseVisionOffsetMs(),
            noteSpeed = parseNoteSpeed(),
            continueOnError = binding.switchContinueOnError.isChecked,
            notifyChannel = notifyChannel,
            notifyTarget = binding.editNotifyTarget.text?.toString()?.trim().orEmpty(),
            notifyEventDone = binding.chkNotifyDone.isChecked,
            notifyEventError = binding.chkNotifyError.isChecked,
            notifyEventMaintenance = binding.chkNotifyMaintenance.isChecked,
            selectedEditMode = selectedKey,
            daily = daily,
            clearSolo = readLiveSectionFromUi(binding.cardModeClearSolo, isMulti = false, isTargetScore = false),
            multiGrade = readLiveSectionFromUi(binding.cardModeMultiGrade, isMulti = true, isTargetScore = false),
            multiParty = readLiveSectionFromUi(binding.cardModeMultiParty, isMulti = true, isTargetScore = false),
            targetScore = readLiveSectionFromUi(binding.cardModeTargetScore, isMulti = false, isTargetScore = true),
            apS = aps,
            board = board,
            standalone = standalone,
            queueItems = currentQueue,
        )
    }

    private fun persistCurrentUiToStore() {
        val next = collectStateFromUi()
        AndroidUiStateStore.updateState(bridge, next)
        renderQueueSummary(next)
    }

    private fun renderQueueSummary(state: AndroidUiStateStore.AndroidUiState) {
        val enabled = AndroidUiStateStore.normalizeQueueItems(state.queueItems).filter { it.enabled }
        binding.txtQueueSummary.text = if (enabled.isEmpty()) {
            "当前未勾选任何队列任务（请点下方「开启 / 唤出悬浮控制台」在悬浮窗中勾选任务与调整顺序）"
        } else {
            buildString {
                append("当前执行顺序（共 ${enabled.size} 步，悬浮窗可随时勾选与调序）：")
                for ((i, item) in enabled.withIndex()) {
                    val name = AndroidUiStateStore.taskDisplayName(item.taskKey)
                    val sub = AndroidUiStateStore.taskSummary(state, item.taskKey, hasSavedBoardPlan)
                    append("\n${i + 1}. $name（$sub）")
                }
            }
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
            flushPendingSaveNow()
            val off = parseOffsetMs()
            AndroidUiStateStore.updateOffsetAndSave(bridge, off)
            appendLog("INFO", String.format(Locale.US, "已保存看谱偏移：%+.1f ms（悬浮窗已同步）", off))
        }

        binding.btnStartFloating.setOnClickListener {
            if (!Settings.canDrawOverlays(this)) {
                Toast.makeText(this, "请先授予「悬浮窗」权限", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            if (!ScreenCaptureService.isRunning()) {
                Toast.makeText(this, "提示：尚未启动屏幕共享，请先点「授权截屏」", Toast.LENGTH_SHORT).show()
            }
            flushPendingSaveNow()
            persistCurrentUiToStore()
            val intent = Intent(this, FloatingControlService::class.java).apply {
                action = FloatingControlService.ACTION_SHOW
            }
            startService(intent)
            val cnt = AndroidUiStateStore.getCachedState().queueItems.count { it.enabled }
            appendLog("INFO", "已唤出常驻多任务悬浮控制台（当前已勾选 $cnt 项任务，修改配置即时生效）")
        }

        binding.btnStopAll.setOnClickListener {
            lifecycleScope.launch(Dispatchers.IO) {
                bridge.stopPlay()
                withContext(Dispatchers.Main) {
                    stopService(Intent(this@MainActivity, FloatingControlService::class.java))
                    appendLog("INFO", "已停止全部任务并关闭悬浮控制台")
                }
            }
        }

        binding.btnRefreshDebugScreenshots.setOnClickListener {
            refreshDebugScreenshotsStatus()
        }

        binding.btnExportDebugAlbum.setOnClickListener {
            exportDebugScreenshotsToAlbum()
        }

        binding.btnClearDebugScreenshots.setOnClickListener {
            clearDebugScreenshotsNow()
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

    private fun refreshDebugScreenshotsStatus() {
        val dirPath = bridge.getDebugDirPath()
        binding.txtDebugDirPath.text = "目录：$dirPath"
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val resJson = bridge.listDebugScreenshots(limit = 50)
                val obj = JSONObject(resJson)
                val total = obj.optInt("total", 0)
                val realDir = obj.optString("debug_dir", dirPath).ifBlank { dirPath }
                withContext(Dispatchers.Main) {
                    binding.txtDebugDirPath.text = "目录：$realDir"
                    binding.txtDebugCount.text = "当前调试截图：$total 张（最多保留 50 张）"
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun exportDebugScreenshotsToAlbum() {
        binding.btnExportDebugAlbum.isEnabled = false
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val dir = File(bridge.getDebugDirPath())
                val res = DebugScreenshotExporter.exportDirectoryToGallery(this@MainActivity, dir)
                withContext(Dispatchers.Main) {
                    val msg = if (res.total == 0) {
                        "调试目录暂无可导出的截图"
                    } else {
                        "已导出 ${res.exported} 张至相册 ${res.albumPath}（跳过已存在 ${res.skipped} 张，失败 ${res.failed} 张）"
                    }
                    appendLog("INFO", msg)
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                    refreshDebugScreenshotsStatus()
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    val err = "导出调试截图失败：${t.message}"
                    appendLog("ERROR", err)
                    Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                }
            } finally {
                withContext(Dispatchers.Main) {
                    binding.btnExportDebugAlbum.isEnabled = true
                }
            }
        }
    }

    private fun clearDebugScreenshotsNow() {
        binding.btnClearDebugScreenshots.isEnabled = false
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val resJson = bridge.clearDebugScreenshots()
                val obj = JSONObject(resJson)
                val deleted = obj.optInt("deleted", 0)
                withContext(Dispatchers.Main) {
                    val msg = "已清理调试截图：$deleted 张"
                    appendLog("INFO", msg)
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_SHORT).show()
                    refreshDebugScreenshotsStatus()
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    appendLog("ERROR", "清空调试截图失败：${t.message}")
                }
            } finally {
                withContext(Dispatchers.Main) {
                    binding.btnClearDebugScreenshots.isEnabled = true
                }
            }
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
        flushPendingSaveNow()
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
                    renderQueueSummary(AndroidUiStateStore.getCachedState())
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

                val verBeforeBridgeLoad = AndroidUiStateStore.getStateVersion()
                val loadedState = if (!refreshSongs && !AndroidUiStateStore.isLoadedFromDisk()) {
                    AndroidUiStateStore.loadFromBridge(
                        bridge,
                        fallbackOffsetMs = savedOffset,
                        fallbackNoteSpeed = savedSpeed,
                    )
                } else {
                    null
                }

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
                    if (
                        loadedState != null &&
                        !hasPendingSave &&
                        AndroidUiStateStore.getStateVersion() == verBeforeBridgeLoad
                    ) {
                        applyStateToUi(loadedState)
                    }
                    songLabels.clear()
                    songLabels.addAll(labels)
                    songLabelToQuery.clear()
                    songLabelToQuery.putAll(map)
                    val songAdapter = {
                        ArrayAdapter(
                            this@MainActivity,
                            android.R.layout.simple_dropdown_item_1line,
                            songLabels,
                        )
                    }
                    binding.inputSong.setAdapter(songAdapter())
                    binding.cardModeClearSolo.inputLiveSong.setAdapter(songAdapter())
                    binding.cardModeMultiGrade.inputLiveSong.setAdapter(songAdapter())
                    binding.cardModeMultiParty.inputLiveSong.setAdapter(songAdapter())
                    binding.cardModeTargetScore.inputLiveSong.setAdapter(songAdapter())

                    appendLog("INFO", "Python 核心就绪，已加载曲库 ${labels.size} 首，配置已自动恢复")
                    refreshPermissionBadges()
                    refreshCoreHotUpdateStatus()
                    refreshBoardPlanSummary()
                    refreshDebugScreenshotsStatus()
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

    private fun parseVisionOffsetMs(): Double =
        binding.editVisionOffsetMs.text?.toString()?.trim()?.toDoubleOrNull() ?: 0.0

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
