package dev.holoaa.app.ui

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.provider.Settings
import android.text.Editable
import android.text.TextUtils
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Spinner
import android.widget.TextView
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
import dev.holoaa.app.shizuku.ShizukuTouchClient
import dev.holoaa.app.update.CoreHotUpdater
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import rikka.shizuku.Shizuku
import java.io.File
import java.text.NumberFormat
import java.util.Locale

/**
 * HoloAA 独立 Android APK 4 分页清爽主界面：
 * - 分页 1「队列」：10 项串联任务直观展示、直接勾选/大号 ↑↓ 调序/独立配置弹窗、权限提醒与底部常驻操作条；
 * - 分页 2「小工具」：独立打歌、自动点面板（0 钻石保护）、调试截图管理与相册导出；
 * - 分页 3「记录/日志」：顶层独立 ScrollView 丝滑自由拖动日志 + 本地演出记录统计与明细；
 * - 分页 4「设置」：权限引导、多配置方案 Profiles 管理、全局打歌偏移/流速、密码遮罩推送通知、核心热更新。
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val SHIZUKU_PACKAGE = "moe.shizuku.privileged.api"
        private const val SHIZUKU_DOWNLOAD_URL = "https://shizuku.rikka.app/zh-hans/download/"
        private const val AUTO_SAVE_DEBOUNCE_MS = 250L
    }

    private data class ProfileItem(
        val id: String,
        val name: String,
        val isDefault: Boolean,
        val active: Boolean,
    )

    private lateinit var binding: ActivityMainBinding
    private lateinit var bridge: AndroidHostBridge
    private val mainHandler = Handler(Looper.getMainLooper())

    private val songLabels = mutableListOf<String>()
    private val songLabelToQuery = linkedMapOf<String, String>()
    private val profileItems = mutableListOf<ProfileItem>()
    private var activeProfileId: String = "default"
    private var hasSavedBoardPlan: Boolean = false
    private var currentMainTab: Int = 0
    private var showingRecordsSubTab: Boolean = false

    private var bindingDepth: Int = 0
    private val isBindingUi: Boolean
        get() = bindingDepth > 0
    private var hasPendingSave: Boolean = false

    private val pendingSaveRunnable = Runnable {
        hasPendingSave = false
        persistCurrentUiToStore()
    }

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
                    rebuildMainQueueCards(st)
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
            setupSpinners()
            setupNavigationAndSubTabs()
            setupAutoPersistListeners()
            setupClickListeners()
            applyStateToUi(initialState)
        }
        selectMainTab(0)
        selectRecordsSubTab(showRecords = false)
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
        rebuildMainQueueCards(AndroidUiStateStore.getCachedState())
    }

    override fun onResume() {
        super.onResume()
        syncLogsFromBridge()
        refreshPermissionBadges()
        rebuildMainQueueCards(AndroidUiStateStore.getCachedState())
        refreshDebugScreenshotsStatus()
        if (currentMainTab == 2 && showingRecordsSubTab) {
            refreshPlayRecords()
        }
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

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun makeSpinnerAdapter(items: List<String>): ArrayAdapter<String> =
        ArrayAdapter(this, android.R.layout.simple_spinner_item, items).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }

    private fun setupSpinners() {
        binding.spinnerStandalonePlayMethod.adapter = makeSpinnerAdapter(AndroidUiStateStore.STANDALONE_PLAY_METHOD_LABELS)
        binding.spinnerDifficulty.adapter = makeSpinnerAdapter(AndroidUiStateStore.DIFFICULTY_VALUES)
        binding.spinnerNotifyChannel.adapter = makeSpinnerAdapter(AndroidUiStateStore.NOTIFY_CHANNEL_LABELS)
        binding.spinnerProfiles.adapter = makeSpinnerAdapter(listOf("默认配置"))
    }

    private fun setupNavigationAndSubTabs() {
        binding.btnNavQueue.setOnClickListener { selectMainTab(0) }
        binding.btnNavTools.setOnClickListener { selectMainTab(1) }
        binding.btnNavRecords.setOnClickListener { selectMainTab(2) }
        binding.btnNavSettings.setOnClickListener { selectMainTab(3) }

        binding.txtHeaderPermBadge.setOnClickListener { selectMainTab(3) }
        binding.txtHeaderProfileBadge.setOnClickListener { selectMainTab(3) }
        binding.btnQueueGotoSettings.setOnClickListener { selectMainTab(3) }

        binding.btnSubtabLogs.setOnClickListener { selectRecordsSubTab(showRecords = false) }
        binding.btnSubtabRecords.setOnClickListener { selectRecordsSubTab(showRecords = true) }
    }

    private fun selectMainTab(tabIdx: Int) {
        currentMainTab = tabIdx.coerceIn(0, 3)
        binding.pageQueue.visibility = if (currentMainTab == 0) View.VISIBLE else View.GONE
        binding.pageTools.visibility = if (currentMainTab == 1) View.VISIBLE else View.GONE
        binding.pageRecordsLogs.visibility = if (currentMainTab == 2) View.VISIBLE else View.GONE
        binding.pageSettings.visibility = if (currentMainTab == 3) View.VISIBLE else View.GONE

        val tabs = listOf(
            binding.btnNavQueue,
            binding.btnNavTools,
            binding.btnNavRecords,
            binding.btnNavSettings,
        )
        for ((idx, tv) in tabs.withIndex()) {
            val active = idx == currentMainTab
            if (active) {
                tv.setBackgroundResource(R.drawable.bg_tab_active)
                tv.setTextColor(Color.parseColor("#1D4ED8"))
                tv.setTypeface(null, Typeface.BOLD)
            } else {
                tv.background = null
                tv.setTextColor(Color.parseColor("#4B5563"))
                tv.setTypeface(null, Typeface.NORMAL)
            }
        }

        if (currentMainTab == 1) {
            refreshBoardPlanSummary()
            refreshDebugScreenshotsStatus()
        } else if (currentMainTab == 2) {
            if (showingRecordsSubTab) {
                refreshPlayRecords()
            } else {
                syncLogsFromBridge()
            }
        } else if (currentMainTab == 3) {
            refreshPermissionBadges()
            refreshCoreHotUpdateStatus()
            refreshProfilesList()
        }
    }

    private fun selectRecordsSubTab(showRecords: Boolean) {
        showingRecordsSubTab = showRecords
        binding.layoutSubpageLogs.visibility = if (showRecords) View.GONE else View.VISIBLE
        binding.layoutSubpageRecords.visibility = if (showRecords) View.VISIBLE else View.GONE
        binding.btnSubtabLogs.alpha = if (showRecords) 0.6f else 1.0f
        binding.btnSubtabRecords.alpha = if (showRecords) 1.0f else 0.6f
        if (showRecords) {
            refreshPlayRecords()
        } else {
            syncLogsFromBridge()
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
                if (!userChanged) return
                persistCurrentUiToStore()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun wireHumanizeSection(h: ViewHumanizeSectionBinding) {
        h.switchHumanizeEnabled.setOnCheckedChangeListener { _, checked ->
            h.layoutHumanizeFields.visibility = if (checked) View.VISIBLE else View.GONE
            if (!isBindingUi) persistCurrentUiToStore()
        }
        watchText(h.editHumanizeCount)
        watchText(h.editHumanizeMinMs)
        watchText(h.editHumanizeMaxMs)
    }

    private fun setupAutoPersistListeners() {
        binding.switchContinueOnError.setOnCheckedChangeListener { _, _ ->
            if (!isBindingUi) persistCurrentUiToStore()
        }

        // Tools: Standalone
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

        // Tools: Board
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

        // Settings: Global + Notify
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

        // Settings: Profiles Spinner
        binding.spinnerProfiles.tag = 0
        binding.spinnerProfiles.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val prev = binding.spinnerProfiles.tag as? Int
                binding.spinnerProfiles.tag = position
                if (isBindingUi || prev == position) return
                val target = profileItems.getOrNull(position) ?: return
                if (target.id != activeProfileId) {
                    performSwitchProfile(target.id)
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
    }

    private fun applyHumanizeToUi(
        h: ViewHumanizeSectionBinding,
        cfg: AndroidUiStateStore.HumanizeConfig,
        isChart: Boolean,
    ) {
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

    private fun applyStateToUi(state: AndroidUiStateStore.AndroidUiState) {
        runWhileBinding(deferUnlock = true) {
            binding.switchContinueOnError.isChecked = state.continueOnError
            rebuildMainQueueCards(state)

            // Tools: Standalone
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

            // Tools: Board
            binding.switchBoardFastPath.isChecked = state.board.fastPath
            binding.switchBoardConnectCards.isChecked = state.board.equipConnectCards
            binding.switchBoardSkipMatched.isChecked = state.board.skipIfMatched
            binding.switchBoardReconcile.isChecked = state.board.reconcile
            binding.switchBoardDryRun.isChecked = state.board.dryRun

            // Settings: Global + Notify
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
        val base = AndroidUiStateStore.getCachedState()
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
        val board = AndroidUiStateStore.BoardConfig(
            fastPath = binding.switchBoardFastPath.isChecked,
            equipConnectCards = binding.switchBoardConnectCards.isChecked,
            skipIfMatched = binding.switchBoardSkipMatched.isChecked,
            reconcile = binding.switchBoardReconcile.isChecked,
            dryRun = binding.switchBoardDryRun.isChecked,
        )
        val notifyChannel = AndroidUiStateStore.NOTIFY_CHANNEL_VALUES
            .getOrElse(binding.spinnerNotifyChannel.selectedItemPosition) { "" }

        return base.copy(
            offsetMs = parseOffsetMs(),
            visionOffsetMs = parseVisionOffsetMs(),
            noteSpeed = parseNoteSpeed(),
            continueOnError = binding.switchContinueOnError.isChecked,
            notifyChannel = notifyChannel,
            notifyTarget = binding.editNotifyTarget.text?.toString()?.trim().orEmpty(),
            notifyEventDone = binding.chkNotifyDone.isChecked,
            notifyEventError = binding.chkNotifyError.isChecked,
            notifyEventMaintenance = binding.chkNotifyMaintenance.isChecked,
            board = board,
            standalone = standalone,
        )
    }

    private fun persistCurrentUiToStore() {
        val next = collectStateFromUi()
        AndroidUiStateStore.updateState(bridge, next)
    }

    /**
     * 在主界面 Tab 1 渲染 10 项串联任务卡片（直观勾选 + 清晰摘要 + 大号 ↑/↓ 调序 + ⚙ 配置弹窗）。
     */
    private fun rebuildMainQueueCards(state: AndroidUiStateStore.AndroidUiState) {
        val container = binding.layoutMainQueueList
        container.removeAllViews()
        val items = AndroidUiStateStore.normalizeQueueItems(state.queueItems)
        val enabledCount = items.count { it.enabled }
        binding.txtQueueHeaderInfo.text = "已选 $enabledCount/${items.size} 项 · 按顺序连续执行"

        for ((index, item) in items.withIndex()) {
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setBackgroundResource(if (item.enabled) R.drawable.bg_card_surface else R.drawable.bg_card_surface)
                alpha = if (item.enabled) 1.0f else 0.78f
                setPadding(dp(10), dp(10), dp(10), dp(10))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply {
                    bottomMargin = dp(8)
                }
            }

            val cb = CheckBox(this).apply {
                isChecked = item.enabled
                minWidth = 0
                minHeight = dp(36)
                setOnCheckedChangeListener { _, checked ->
                    if (isBindingUi) return@setOnCheckedChangeListener
                    AndroidUiStateStore.toggleQueueItem(bridge, item.taskKey, checked)
                }
            }

            val textCol = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = dp(4)
                    marginEnd = dp(6)
                }
            }

            val titleTv = TextView(this).apply {
                text = "${index + 1}. ${AndroidUiStateStore.taskDisplayName(item.taskKey)}"
                setTextColor(Color.parseColor(if (item.enabled) "#111827" else "#6B7280"))
                textSize = 14f
                setTypeface(null, Typeface.BOLD)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }

            val subTv = TextView(this).apply {
                text = AndroidUiStateStore.taskSummary(state, item.taskKey, hasSavedBoardPlan)
                setTextColor(Color.parseColor("#4B5563"))
                textSize = 11f
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }

            textCol.addView(titleTv)
            textCol.addView(subTv)
            textCol.setOnClickListener {
                TaskConfigDialogHelper.showTaskConfigDialog(
                    this,
                    bridge,
                    item.taskKey,
                    songLabels,
                    songLabelToQuery,
                )
            }

            val btnUp = makeMainOrderPill(symbol = "↑", enabled = index > 0, marginStartDp = 0) {
                AndroidUiStateStore.moveQueueItem(bridge, item.taskKey, -1)
            }
            val btnDown = makeMainOrderPill(symbol = "↓", enabled = index < items.lastIndex, marginStartDp = 4) {
                AndroidUiStateStore.moveQueueItem(bridge, item.taskKey, +1)
            }
            val btnConfig = makeMainConfigPill {
                TaskConfigDialogHelper.showTaskConfigDialog(
                    this,
                    bridge,
                    item.taskKey,
                    songLabels,
                    songLabelToQuery,
                )
            }

            card.addView(cb)
            card.addView(textCol)
            card.addView(btnUp)
            card.addView(btnDown)
            card.addView(btnConfig)
            container.addView(card)
        }
    }

    private fun makeMainOrderPill(
        symbol: String,
        enabled: Boolean,
        marginStartDp: Int,
        onTap: () -> Unit,
    ): TextView {
        val bg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(8).toFloat()
            setColor(Color.parseColor(if (enabled) "#EFF6FF" else "#F3F4F6"))
            setStroke(dp(1).coerceAtLeast(1), Color.parseColor(if (enabled) "#93C5FD" else "#E5E7EB"))
        }
        return TextView(this).apply {
            text = symbol
            textSize = 15f
            gravity = Gravity.CENTER
            includeFontPadding = false
            setTextColor(Color.parseColor(if (enabled) "#1D4ED8" else "#9CA3AF"))
            background = bg
            isEnabled = enabled
            isClickable = enabled
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply {
                if (marginStartDp > 0) marginStart = dp(marginStartDp)
            }
            if (enabled) setOnClickListener { onTap() }
        }
    }

    private fun makeMainConfigPill(onTap: () -> Unit): TextView {
        val bg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(8).toFloat()
            setColor(Color.parseColor("#F9FAFB"))
            setStroke(dp(1).coerceAtLeast(1), Color.parseColor("#D1D5DB"))
        }
        return TextView(this).apply {
            text = "⚙ 配置"
            textSize = 12f
            gravity = Gravity.CENTER
            setTextColor(Color.parseColor("#111827"))
            setTypeface(null, Typeface.BOLD)
            background = bg
            setPadding(dp(8), 0, dp(8), 0)
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, dp(34)).apply {
                marginStart = dp(6)
            }
            setOnClickListener { onTap() }
        }
    }

    private fun checkPermissionsOrShowDialog(): Boolean {
        val err = AndroidUiStateStore.checkStartPrerequisites(bridge, ScreenCaptureService.isRunning())
        if (err != null) {
            appendLog("WARNING", err)
            AlertDialog.Builder(this)
                .setTitle("请先完成必要授权")
                .setMessage(err)
                .setPositiveButton("前往设置页授权") { _, _ -> selectMainTab(3) }
                .setNegativeButton("取消", null)
                .show()
            return false
        }
        return true
    }

    private fun startQueueFromMain() {
        flushPendingSaveNow()
        if (!checkPermissionsOrShowDialog()) return
        val snapshot = AndroidUiStateStore.getCachedState()
        val built = AndroidUiStateStore.buildTaskQueuePayloadJson(snapshot, hasSavedBoardPlan)
        for (w in built.warnings) appendLog("WARNING", w)
        if (!built.ok) {
            Toast.makeText(this, built.error, Toast.LENGTH_LONG).show()
            return
        }
        lifecycleScope.launch(Dispatchers.IO) {
            val res = bridge.startTaskQueue(built.payloadJson, null)
            val obj = try {
                JSONObject(res)
            } catch (_: Throwable) {
                JSONObject().put("ok", false).put("error", res)
            }
            withContext(Dispatchers.Main) {
                if (obj.optBoolean("ok", false)) {
                    Toast.makeText(this@MainActivity, "已启动 ${built.stepCount} 项连续任务队列", Toast.LENGTH_SHORT).show()
                } else {
                    val err = obj.optString("error", "队列启动失败")
                    appendLog("ERROR", err)
                    Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun startStandaloneFromMain() {
        flushPendingSaveNow()
        if (!checkPermissionsOrShowDialog()) return
        val snapshot = AndroidUiStateStore.getCachedState()
        val built = AndroidUiStateStore.buildStandaloneStepQueueJson(snapshot)
        if (!built.ok) {
            Toast.makeText(this, built.error, Toast.LENGTH_LONG).show()
            return
        }
        lifecycleScope.launch(Dispatchers.IO) {
            val res = bridge.startTaskQueue(built.payloadJson, null)
            val obj = try {
                JSONObject(res)
            } catch (_: Throwable) {
                JSONObject().put("ok", false).put("error", res)
            }
            withContext(Dispatchers.Main) {
                if (obj.optBoolean("ok", false)) {
                    Toast.makeText(this@MainActivity, "已启动独立打歌", Toast.LENGTH_SHORT).show()
                } else {
                    val err = obj.optString("error", "独立打歌启动失败")
                    appendLog("ERROR", err)
                    Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun startBoardFromMain() {
        flushPendingSaveNow()
        if (!checkPermissionsOrShowDialog()) return
        val snapshot = AndroidUiStateStore.getCachedState()
        lifecycleScope.launch(Dispatchers.IO) {
            val boardReady = try {
                val bObj = JSONObject(bridge.getSavedBoardPlanSummary())
                bObj.optBoolean("ok", false) && bObj.optBoolean("exists", false)
            } catch (_: Throwable) {
                false
            }
            val built = AndroidUiStateStore.buildBoardStepQueueJson(snapshot, boardReady)
            if (!built.ok) {
                withContext(Dispatchers.Main) {
                    hasSavedBoardPlan = boardReady
                    Toast.makeText(this@MainActivity, built.error, Toast.LENGTH_LONG).show()
                }
                return@launch
            }
            val res = bridge.startTaskQueue(built.payloadJson, null)
            val obj = try {
                JSONObject(res)
            } catch (_: Throwable) {
                JSONObject().put("ok", false).put("error", res)
            }
            withContext(Dispatchers.Main) {
                hasSavedBoardPlan = boardReady
                if (obj.optBoolean("ok", false)) {
                    Toast.makeText(this@MainActivity, "已启动自动点面板（0 钻石保护）", Toast.LENGTH_SHORT).show()
                } else {
                    val err = obj.optString("error", "自动点面板启动失败")
                    appendLog("ERROR", err)
                    Toast.makeText(this@MainActivity, err, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun setupClickListeners() {
        // Tab 1 actions
        binding.btnStartFloating.setOnClickListener {
            if (!Settings.canDrawOverlays(this)) {
                Toast.makeText(this, "请先在「设置」页授予「悬浮窗」权限", Toast.LENGTH_SHORT).show()
                selectMainTab(3)
                return@setOnClickListener
            }
            flushPendingSaveNow()
            persistCurrentUiToStore()
            val intent = Intent(this, FloatingControlService::class.java).apply {
                action = FloatingControlService.ACTION_SHOW
            }
            startService(intent)
            val cnt = AndroidUiStateStore.getCachedState().queueItems.count { it.enabled }
            appendLog("INFO", "已唤出清爽常驻悬浮窗（当前已选 $cnt 项队列任务）")
        }

        binding.btnStartQueueMain.setOnClickListener { startQueueFromMain() }

        binding.btnStopAll.setOnClickListener {
            lifecycleScope.launch(Dispatchers.IO) {
                bridge.stopPlay()
                withContext(Dispatchers.Main) {
                    stopService(Intent(this@MainActivity, FloatingControlService::class.java))
                    appendLog("INFO", "已停止全部任务并关闭悬浮控制台")
                }
            }
        }

        // Tab 2 tools
        binding.btnRefreshSongs.setOnClickListener { initPythonAndSongs(refreshSongs = true) }
        binding.btnTestOcr.setOnClickListener { runTestOcrOnce() }
        binding.btnStartStandaloneTool.setOnClickListener { startStandaloneFromMain() }

        binding.btnOpenBoardWebview.setOnClickListener {
            boardWebViewLauncher.launch(Intent(this, BoardWebViewActivity::class.java))
        }
        binding.btnImportBoardClipboard.setOnClickListener { importBoardPlanFromClipboard() }
        binding.btnStartBoardTool.setOnClickListener { startBoardFromMain() }

        binding.btnRefreshDebugScreenshots.setOnClickListener { refreshDebugScreenshotsStatus() }
        binding.btnExportDebugAlbum.setOnClickListener { exportDebugScreenshotsToAlbum() }
        binding.btnClearDebugScreenshots.setOnClickListener { clearDebugScreenshotsNow() }

        // Tab 3 logs & records
        binding.btnLogsBottom.setOnClickListener {
            binding.scrollLogs.post { binding.scrollLogs.fullScroll(View.FOCUS_DOWN) }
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
        binding.btnRefreshRecords.setOnClickListener { refreshPlayRecords() }
        binding.btnClearRecords.setOnClickListener { confirmAndClearPlayRecords() }

        // Tab 4 settings: permissions
        binding.btnOpenOrDownloadShizuku.setOnClickListener { openOrDownloadShizuku() }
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

        // Tab 4 settings: profiles
        binding.btnProfileCreate.setOnClickListener { promptCreateProfile() }
        binding.btnProfileRename.setOnClickListener { promptRenameProfile() }
        binding.btnProfileDelete.setOnClickListener { confirmDeleteActiveProfile() }

        // Tab 4 settings: global offset & hot update
        binding.btnSaveOffset.setOnClickListener {
            flushPendingSaveNow()
            val off = parseOffsetMs()
            AndroidUiStateStore.updateOffsetAndSave(bridge, off)
            appendLog("INFO", String.format(Locale.US, "已保存看谱偏移：%+.1f ms（悬浮窗已同步）", off))
        }
        binding.btnCheckHotUpdate.setOnClickListener { runCheckHotUpdate() }
        binding.btnRollbackCore.setOnClickListener { runRollbackBuiltinCore() }
    }

    // -----------------------------------------------------------------------
    // 多配置方案管理（Profiles）
    // -----------------------------------------------------------------------

    private fun refreshProfilesList() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val obj = JSONObject(bridge.listProfiles())
                if (!obj.optBoolean("ok", false)) return@launch
                val actId = obj.optString("active_id", "default")
                val arr = obj.optJSONArray("profiles") ?: JSONArray()
                val list = mutableListOf<ProfileItem>()
                for (i in 0 until arr.length()) {
                    val it = arr.optJSONObject(i) ?: continue
                    list.add(
                        ProfileItem(
                            id = it.optString("id", "default"),
                            name = it.optString("name", "默认配置"),
                            isDefault = it.optBoolean("is_default", false),
                            active = it.optBoolean("active", false),
                        ),
                    )
                }
                withContext(Dispatchers.Main) {
                    applyProfilesListToUi(list, actId)
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun applyProfilesListToUi(list: List<ProfileItem>, actId: String) {
        if (list.isEmpty()) return
        profileItems.clear()
        profileItems.addAll(list)
        activeProfileId = actId
        val names = list.map { if (it.isDefault) "${it.name}（默认）" else it.name }
        val activeIdx = list.indexOfFirst { it.id == actId }.coerceAtLeast(0)
        val activeItem = list[activeIdx]
        binding.txtHeaderProfileBadge.text = activeItem.name
        binding.btnProfileDelete.isEnabled = !activeItem.isDefault
        runWhileBinding(deferUnlock = true) {
            binding.spinnerProfiles.adapter = makeSpinnerAdapter(names)
            setSpinnerSelection(binding.spinnerProfiles, activeIdx)
        }
    }

    private fun promptCreateProfile() {
        val input = EditText(this).apply {
            hint = "输入新配置方案名称（如 活动冲榜）"
            setSingleLine(true)
        }
        AlertDialog.Builder(this)
            .setTitle("新建配置方案")
            .setMessage("将复制当前方案配置到独立目录，与默认配置完全隔离。")
            .setView(input)
            .setPositiveButton("创建并切换") { _, _ ->
                val name = input.text?.toString()?.trim().orEmpty()
                if (name.isBlank()) {
                    Toast.makeText(this, "方案名称不能为空", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                flushPendingSaveNow()
                lifecycleScope.launch(Dispatchers.IO) {
                    val res = JSONObject(bridge.createProfile(name))
                    if (!res.optBoolean("ok", false)) {
                        withContext(Dispatchers.Main) {
                            Toast.makeText(this@MainActivity, res.optString("error", "创建失败"), Toast.LENGTH_LONG).show()
                        }
                        return@launch
                    }
                    val newId = res.optJSONObject("profile")?.optString("id", "").orEmpty()
                    if (newId.isNotBlank()) {
                        withContext(Dispatchers.Main) {
                            appendLog("INFO", "已新建配置方案「$name」，正在切换…")
                            performSwitchProfile(newId)
                        }
                    } else {
                        withContext(Dispatchers.Main) { refreshProfilesList() }
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun promptRenameProfile() {
        val current = profileItems.firstOrNull { it.id == activeProfileId } ?: return
        val input = EditText(this).apply {
            setText(current.name)
            setSingleLine(true)
        }
        AlertDialog.Builder(this)
            .setTitle("重命名配置方案")
            .setView(input)
            .setPositiveButton("保存") { _, _ ->
                val newName = input.text?.toString()?.trim().orEmpty()
                if (newName.isBlank()) return@setPositiveButton
                lifecycleScope.launch(Dispatchers.IO) {
                    val res = JSONObject(bridge.renameProfile(current.id, newName))
                    withContext(Dispatchers.Main) {
                        if (res.optBoolean("ok", false)) {
                            appendLog("INFO", "配置方案已重命名为「$newName」")
                            refreshProfilesList()
                        } else {
                            Toast.makeText(this@MainActivity, res.optString("error", "重命名失败"), Toast.LENGTH_LONG).show()
                        }
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun confirmDeleteActiveProfile() {
        val current = profileItems.firstOrNull { it.id == activeProfileId } ?: return
        if (current.isDefault) {
            Toast.makeText(this, "默认配置不可删除", Toast.LENGTH_SHORT).show()
            return
        }
        AlertDialog.Builder(this)
            .setTitle("删除配置方案")
            .setMessage("确认删除「${current.name}」及其独立配置与记录吗？删除后将自动切回默认配置。")
            .setPositiveButton("确认删除") { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    val res = JSONObject(bridge.deleteProfile(current.id))
                    if (!res.optBoolean("ok", false)) {
                        withContext(Dispatchers.Main) {
                            Toast.makeText(this@MainActivity, res.optString("error", "删除失败"), Toast.LENGTH_LONG).show()
                        }
                        return@launch
                    }
                    val loaded = JSONObject(bridge.loadUiState())
                    val stateObj = loaded.optJSONObject("state")
                    val st = AndroidUiStateStore.reloadAfterProfileSwitch(bridge, stateObj)
                    withContext(Dispatchers.Main) {
                        applyStateToUi(st)
                        refreshProfilesList()
                        refreshPlayRecords()
                        appendLog("INFO", "已删除配置方案「${current.name}」并切回默认配置")
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun performSwitchProfile(targetProfileId: String) {
        flushPendingSaveNow()
        lifecycleScope.launch(Dispatchers.IO) {
            val res = JSONObject(bridge.switchProfile(targetProfileId))
            if (!res.optBoolean("ok", false)) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MainActivity, res.optString("error", "切换方案失败"), Toast.LENGTH_LONG).show()
                    refreshProfilesList()
                }
                return@launch
            }
            val uiObj = res.optJSONObject("ui_state")
            val off = res.optDouble("offset_ms", -20.0)
            val spd = res.optDouble("note_speed", 10.0)
            val reloaded = AndroidUiStateStore.reloadAfterProfileSwitch(
                bridge = bridge,
                uiStateJsonObj = uiObj,
                fallbackOffsetMs = off,
                fallbackNoteSpeed = spd,
            )
            val profName = res.optJSONObject("profile")?.optString("name", targetProfileId) ?: targetProfileId
            withContext(Dispatchers.Main) {
                applyStateToUi(reloaded)
                refreshProfilesList()
                refreshPlayRecords()
                appendLog("INFO", "已切换至配置方案「$profName」，主界面与悬浮窗已热刷新")
            }
        }
    }

    // -----------------------------------------------------------------------
    // 演出记录查询与渲染
    // -----------------------------------------------------------------------

    private fun refreshPlayRecords() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val obj = JSONObject(bridge.getPlayRecords(limit = 50))
                withContext(Dispatchers.Main) {
                    if (!obj.optBoolean("ok", false)) {
                        binding.txtRecordsEmpty.visibility = View.VISIBLE
                        binding.txtRecordsEmpty.text = obj.optString("error", "读取演出记录失败")
                        return@withContext
                    }
                    val total = obj.optInt("total_plays", 0)
                    val apCount = obj.optInt("ap_count", 0)
                    val apRate = obj.optDouble("ap_rate", 0.0)
                    val avgScore = obj.optLong("avg_score", 0L)
                    val bestScore = obj.optLong("best_score", 0L)
                    val numFmt = NumberFormat.getIntegerInstance(Locale.US)

                    binding.txtStatTotalPlays.text = total.toString()
                    binding.txtStatApSummary.text = String.format(Locale.US, "%d (%.1f%%)", apCount, apRate)
                    binding.txtStatBestScore.text = numFmt.format(bestScore)
                    binding.txtStatAvgScore.text = numFmt.format(avgScore)

                    val itemsArr = obj.optJSONArray("items") ?: JSONArray()
                    val listContainer = binding.layoutRecordsList
                    listContainer.removeAllViews()
                    if (itemsArr.length() == 0) {
                        binding.txtRecordsEmpty.visibility = View.VISIBLE
                        binding.txtRecordsEmpty.text = "暂无本地演出记录，完成打歌后将自动汇总展示"
                        listContainer.addView(binding.txtRecordsEmpty)
                        return@withContext
                    }

                    for (i in 0 until itemsArr.length()) {
                        val rec = itemsArr.optJSONObject(i) ?: continue
                        val card = LinearLayout(this@MainActivity).apply {
                            orientation = LinearLayout.VERTICAL
                            setBackgroundResource(R.drawable.bg_card_surface)
                            setPadding(dp(12), dp(10), dp(12), dp(10))
                            layoutParams = LinearLayout.LayoutParams(
                                LinearLayout.LayoutParams.MATCH_PARENT,
                                LinearLayout.LayoutParams.WRAP_CONTENT,
                            ).apply { bottomMargin = dp(8) }
                        }

                        val title = rec.optString("title", "未知曲目")
                        val diff = rec.optString("difficulty", "expert").uppercase(Locale.US)
                        val method = rec.optString("method", "chart")
                        val isAp = rec.optBoolean("is_ap", false)
                        val score = rec.optLong("score", 0L)
                        val p = rec.optInt("perfect", 0)
                        val gr = rec.optInt("great", 0)
                        val go = rec.optInt("good", 0)
                        val bd = rec.optInt("bad", 0)
                        val ms = rec.optInt("miss", 0)
                        val ts = rec.optString("ts", "")

                        val topRow = TextView(this@MainActivity).apply {
                            val apBadge = if (isAp) "  [AP]" else ""
                            text = "$title [$diff]$apBadge"
                            setTextColor(Color.parseColor(if (isAp) "#047857" else "#111827"))
                            textSize = 14f
                            setTypeface(null, Typeface.BOLD)
                        }
                        val detailRow = TextView(this@MainActivity).apply {
                            text = "得分 ${numFmt.format(score)}  ·  P:$p / Gr:$gr / Go:$go / B:$bd / M:$ms"
                            setTextColor(Color.parseColor("#374151"))
                            textSize = 12f
                            setPadding(0, dp(3), 0, 0)
                        }
                        val metaRow = TextView(this@MainActivity).apply {
                            text = "$ts  ·  $method  ·  ${rec.optString("live_mode", "solo")}"
                            setTextColor(Color.parseColor("#6B7280"))
                            textSize = 11f
                            setPadding(0, dp(2), 0, 0)
                        }
                        card.addView(topRow)
                        card.addView(detailRow)
                        card.addView(metaRow)
                        listContainer.addView(card)
                    }
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun confirmAndClearPlayRecords() {
        AlertDialog.Builder(this)
            .setTitle("清空演出记录")
            .setMessage("确认清空当前配置方案的全部本地演出记录吗？此操作不可撤销。")
            .setPositiveButton("清空") { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    val res = JSONObject(bridge.clearPlayRecords())
                    withContext(Dispatchers.Main) {
                        val cleared = res.optInt("cleared", 0)
                        appendLog("INFO", "已清空当前方案演出记录（共 $cleared 条）")
                        Toast.makeText(this@MainActivity, "已清空 $cleared 条记录", Toast.LENGTH_SHORT).show()
                        refreshPlayRecords()
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    // -----------------------------------------------------------------------
    // 调试截图 / 热更新 / 面板 / OCR / 初始化
    // -----------------------------------------------------------------------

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
            .setPositiveButton("立即重启生效") { _, _ -> restartAppProcess() }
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
                if (launch != null) startActivity(launch)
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
                    binding.inputSong.setAdapter(
                        ArrayAdapter(
                            this@MainActivity,
                            android.R.layout.simple_dropdown_item_1line,
                            songLabels,
                        ),
                    )
                    appendLog("INFO", "Python 核心就绪，已加载曲库 ${labels.size} 首，配置已自动恢复")
                    refreshPermissionBadges()
                    refreshCoreHotUpdateStatus()
                    refreshProfilesList()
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

        val allCoreReady = shizukuOk && captureOk
        binding.txtHeaderPermBadge.text = if (allCoreReady) "✓ 权限就绪" else "⚠ 待授权"
        binding.txtHeaderPermBadge.setTextColor(Color.parseColor(if (allCoreReady) "#047857" else "#B45309"))
        binding.txtHeaderPermBadge.setBackgroundResource(if (allCoreReady) R.drawable.bg_card_accent else R.drawable.bg_card_warn)

        val missing = buildList {
            if (!shizukuOk) add("Shizuku 触控")
            if (!captureOk) add("屏幕共享截帧")
        }
        if (missing.isNotEmpty()) {
            binding.cardQueuePermBanner.visibility = View.VISIBLE
            binding.txtQueuePermWarn.text = "尚未授权：${missing.joinToString("、")}（启动前需先授权）"
        } else {
            binding.cardQueuePermBanner.visibility = View.GONE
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
        if (binding.chkLogAutoScroll.isChecked) {
            binding.scrollLogs.post {
                binding.scrollLogs.fullScroll(View.FOCUS_DOWN)
            }
        }
    }

    private fun appendLog(level: String, message: String) {
        bridge.recordLog(level, message)
    }
}
