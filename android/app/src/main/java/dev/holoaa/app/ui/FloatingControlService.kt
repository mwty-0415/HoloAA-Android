package dev.holoaa.app.ui

import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.text.TextUtils
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.TextView
import dev.holoaa.app.R
import dev.holoaa.app.bridge.AndroidHostBridge
import org.json.JSONObject
import java.util.Locale
import kotlin.math.abs

/**
 * 常驻不抢焦（FLAG_NOT_FOCUSABLE）多任务连续队列悬浮控制台：
 * - 一次开启常驻，直接共享并双向同步 AndroidUiStateStore 全量配置与 8 项任务队列；
 * - 展开态提供 8 项任务勾选/上下调序、参数摘要、遇错继续开关、一键回主界面与可折叠偏移微调；
 * - 点击「▶ 开始」按当前勾选顺序调用 `bridge.startTaskQueue()` 连续执行并自动折叠为小圆球；
 * - 停止或销毁服务时强制调用 `bridge.stopPlay()` 并 `bridge.touchClient.releaseAll()`。
 */
class FloatingControlService : Service() {

    companion object {
        const val ACTION_SHOW = "dev.holoaa.app.action.SHOW_FLOATING"
        const val ACTION_HIDE = "dev.holoaa.app.action.HIDE_FLOATING"

        // 保留旧版 Intent Extra 常量以维持向后兼容
        const val EXTRA_SONG = "extra_song"
        const val EXTRA_DIFFICULTY = "extra_difficulty"
        const val EXTRA_OFFSET_MS = "extra_offset_ms"
        const val EXTRA_NOTE_SPEED = "extra_note_speed"
        const val EXTRA_LOOP_MODE = "extra_loop_mode"
        const val EXTRA_AUTO_DETECT = "extra_auto_detect"
        const val EXTRA_TASK_MODE = "extra_task_mode"
        const val EXTRA_TASK_PAYLOAD_JSON = "extra_task_payload_json"

        private val QUEUE_PROGRESS_REGEX = Regex("""\[队列\s+(\d+)/(\d+)\]\s*(.*)""")
    }

    private lateinit var windowManager: WindowManager
    private lateinit var bridge: AndroidHostBridge
    private val mainHandler = Handler(Looper.getMainLooper())

    private var rootView: View? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var expandedPanel: LinearLayout? = null
    private var collapsedBall: TextView? = null
    private var txtTitle: TextView? = null
    private var btnTogglePlay: Button? = null
    private var layoutQueueList: LinearLayout? = null
    private var txtStatusLine: TextView? = null
    private var chkContinueOnError: CheckBox? = null
    private var btnOffsetToggle: Button? = null
    private var layoutOffsetRow: LinearLayout? = null
    private var txtOffsetBadge: TextView? = null

    private var isPlaying: Boolean = false
    private var isCollapsed: Boolean = false
    private var isOffsetExpanded: Boolean = false
    private var queueIndex: Int = 0
    private var queueTotal: Int = 0
    private var currentStepLabel: String = ""
    private var hasSavedBoardPlan: Boolean = false
    private var isBindingUi: Boolean = false

    private val logListener = object : AndroidHostBridge.LogListener {
        override fun onLog(level: String, message: String) {
            mainHandler.post {
                txtStatusLine?.text = message
                val match = QUEUE_PROGRESS_REGEX.find(message)
                if (match != null) {
                    val idx = match.groupValues[1].toIntOrNull() ?: queueIndex
                    val total = match.groupValues[2].toIntOrNull() ?: queueTotal
                    val detail = match.groupValues[3].removePrefix("开始执行：").trim()
                    queueIndex = idx
                    queueTotal = total
                    if (detail.isNotEmpty() && !detail.startsWith("已完成") && !detail.startsWith("执行异常")) {
                        currentStepLabel = detail
                    }
                    updateHeaderAndBadges()
                }
                if (
                    message.contains("任务队列已停止") ||
                    message.contains("单机打歌已停止") ||
                    message.contains("自动任务已停止") ||
                    message.contains("自动点面板已停止") ||
                    level == "ERROR"
                ) {
                    refreshPlayStateFromPython()
                }
            }
        }
    }

    private val stateListener = object : AndroidHostBridge.StateListener {
        override fun onUiStateChanged() {
            mainHandler.post {
                renderFromStateStore()
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        bridge = AndroidHostBridge.getOrCreate(this)
        AndroidUiStateStore.preloadFromDiskSync(this)
        bridge.addLogListener(logListener)
        bridge.addStateListener(stateListener)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_HIDE -> {
                stopPlayingAndRelease()
                stopSelf()
                return START_NOT_STICKY
            }

            ACTION_SHOW, null -> {
                val alreadyAttached = rootView != null
                ensureOverlayAttached()
                if (alreadyAttached) {
                    setCollapsed(false)
                }
                syncStateAndStatusFromPythonAsync()
            }
        }
        return START_NOT_STICKY
    }

    private fun ensureOverlayAttached() {
        if (rootView != null) return

        val view = LayoutInflater.from(this).inflate(R.layout.view_floating_bar, null)
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = 24
            y = 100
        }

        expandedPanel = view.findViewById(R.id.layout_expanded)
        collapsedBall = view.findViewById(R.id.btn_collapsed_ball)
        txtTitle = view.findViewById(R.id.txt_float_title)
        btnTogglePlay = view.findViewById(R.id.btn_float_toggle)
        layoutQueueList = view.findViewById(R.id.layout_float_queue_list)
        txtStatusLine = view.findViewById(R.id.txt_float_status)
        chkContinueOnError = view.findViewById(R.id.chk_float_continue_on_error)
        btnOffsetToggle = view.findViewById(R.id.btn_float_offset_toggle)
        layoutOffsetRow = view.findViewById(R.id.layout_float_offset_row)
        txtOffsetBadge = view.findViewById(R.id.txt_float_offset)

        val btnMinus = view.findViewById<Button>(R.id.btn_float_offset_minus)
        val btnPlus = view.findViewById<Button>(R.id.btn_float_offset_plus)
        val btnCollapse = view.findViewById<Button>(R.id.btn_float_collapse)
        val btnSettings = view.findViewById<Button>(R.id.btn_float_settings)
        val dragHandle = view.findViewById<View>(R.id.txt_float_handle)

        btnTogglePlay?.setOnClickListener {
            if (isPlaying) {
                stopPlayingAndRelease()
            } else {
                startQueueAsync()
            }
        }

        btnCollapse.setOnClickListener { setCollapsed(true) }
        btnMinus.setOnClickListener { adjustOffset(-2.0) }
        btnPlus.setOnClickListener { adjustOffset(+2.0) }

        btnOffsetToggle?.setOnClickListener {
            isOffsetExpanded = !isOffsetExpanded
            layoutOffsetRow?.visibility = if (isOffsetExpanded) View.VISIBLE else View.GONE
            updateHeaderAndBadges()
        }

        btnSettings.setOnClickListener {
            val openMain = Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            try {
                startActivity(openMain)
            } catch (_: Throwable) {
            }
        }

        chkContinueOnError?.setOnCheckedChangeListener { _, isChecked ->
            if (isBindingUi) return@setOnCheckedChangeListener
            val cur = AndroidUiStateStore.getCachedState()
            if (cur.continueOnError != isChecked) {
                AndroidUiStateStore.updateState(bridge, cur.copy(continueOnError = isChecked))
            }
        }

        attachDragListener(dragHandle, onClick = null)
        txtTitle?.let { title ->
            attachDragListener(title, onClick = null)
        }
        collapsedBall?.let { ball ->
            attachDragListener(ball, onClick = { setCollapsed(false) })
        }

        windowManager.addView(view, params)
        rootView = view
        layoutParams = params
        renderFromStateStore()
    }

    private fun syncStateAndStatusFromPythonAsync() {
        Thread {
            try {
                if (!AndroidUiStateStore.isLoadedFromDisk()) {
                    AndroidUiStateStore.loadFromBridge(bridge)
                }
                val boardOk = try {
                    val bObj = JSONObject(bridge.getSavedBoardPlanSummary())
                    bObj.optBoolean("ok", false) && bObj.optBoolean("exists", false)
                } catch (_: Throwable) {
                    false
                }
                val stObj = try {
                    JSONObject(bridge.getStatus())
                } catch (_: Throwable) {
                    JSONObject()
                }
                val running = stObj.optBoolean("running", false)
                val qIdx = stObj.optInt("queue_index", 0)
                val qTotal = stObj.optInt("queue_total", 0)
                val stepLabel = stObj.optString("current_step_label", "")
                val lastMsg = stObj.optString("last_message", "")
                mainHandler.post {
                    hasSavedBoardPlan = boardOk
                    isPlaying = running
                    queueIndex = qIdx
                    queueTotal = qTotal
                    currentStepLabel = stepLabel
                    if (lastMsg.isNotBlank()) {
                        txtStatusLine?.text = lastMsg
                    }
                    renderFromStateStore()
                }
            } catch (_: Throwable) {
                mainHandler.post { renderFromStateStore() }
            }
        }.start()
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun renderFromStateStore() {
        val state = AndroidUiStateStore.getCachedState()
        isBindingUi = true
        try {
            chkContinueOnError?.isChecked = state.continueOnError
            rebuildQueueRows(state)
            updateHeaderAndBadges()
        } finally {
            isBindingUi = false
        }
    }

    private fun rebuildQueueRows(state: AndroidUiStateStore.AndroidUiState) {
        val container = layoutQueueList ?: return
        container.removeAllViews()
        val items = AndroidUiStateStore.normalizeQueueItems(state.queueItems)
        val total = items.size

        for ((index, item) in items.withIndex()) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(2), dp(3), dp(2), dp(3))
            }

            val cb = CheckBox(this).apply {
                isChecked = item.enabled
                buttonTintList = ColorStateList.valueOf(Color.parseColor("#60A5FA"))
                minWidth = 0
                minHeight = 0
                setPadding(0, 0, dp(2), 0)
                setOnCheckedChangeListener { _, checked ->
                    if (isBindingUi) return@setOnCheckedChangeListener
                    AndroidUiStateStore.toggleQueueItem(bridge, item.taskKey, checked)
                }
            }

            val textCol = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(4)
                }
            }

            val titleTv = TextView(this).apply {
                text = AndroidUiStateStore.taskDisplayName(item.taskKey)
                setTextColor(if (item.enabled) Color.WHITE else Color.parseColor("#9CA3AF"))
                textSize = 12f
                setTypeface(typeface, android.graphics.Typeface.BOLD)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }

            val subTv = TextView(this).apply {
                text = AndroidUiStateStore.taskSummary(state, item.taskKey, hasSavedBoardPlan)
                setTextColor(Color.parseColor("#9CA3AF"))
                textSize = 10f
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }

            textCol.addView(titleTv)
            textCol.addView(subTv)
            textCol.setOnClickListener {
                cb.isChecked = !cb.isChecked
            }

            val btnUp = makeOrderTextButton(
                symbol = "↑",
                enabled = index > 0,
                marginStartDp = 0,
            ) {
                AndroidUiStateStore.moveQueueItem(bridge, item.taskKey, -1)
            }

            val btnDown = makeOrderTextButton(
                symbol = "↓",
                enabled = index < total - 1,
                marginStartDp = 2,
            ) {
                AndroidUiStateStore.moveQueueItem(bridge, item.taskKey, +1)
            }

            row.addView(cb)
            row.addView(textCol)
            row.addView(btnUp)
            row.addView(btnDown)
            container.addView(row)
        }
    }

    private fun makeOrderTextButton(
        symbol: String,
        enabled: Boolean,
        marginStartDp: Int,
        onTap: () -> Unit,
    ): TextView {
        val bg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(6).toFloat()
            setColor(Color.parseColor(if (enabled) "#374151" else "#1F2937"))
            setStroke(dp(1).coerceAtLeast(1), Color.parseColor(if (enabled) "#6B7280" else "#374151"))
        }
        return TextView(this).apply {
            text = symbol
            textSize = 13f
            gravity = Gravity.CENTER
            includeFontPadding = false
            setTextColor(Color.parseColor(if (enabled) "#FFFFFF" else "#6B7280"))
            background = bg
            isEnabled = enabled
            isClickable = enabled
            layoutParams = LinearLayout.LayoutParams(dp(28), dp(26)).apply {
                if (marginStartDp > 0) {
                    marginStart = dp(marginStartDp)
                }
            }
            if (enabled) {
                setOnClickListener { onTap() }
            }
        }
    }

    private fun attachDragListener(target: View, onClick: (() -> Unit)?) {
        var initX = 0
        var initY = 0
        var touchX = 0f
        var touchY = 0f
        var moved = false

        target.setOnTouchListener { _, event ->
            val lp = layoutParams ?: return@setOnTouchListener false
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initX = lp.x
                    initY = lp.y
                    touchX = event.rawX
                    touchY = event.rawY
                    moved = false
                    true
                }

                MotionEvent.ACTION_MOVE -> {
                    val dx = (event.rawX - touchX).toInt()
                    val dy = (event.rawY - touchY).toInt()
                    if (abs(dx) > 6 || abs(dy) > 6) {
                        moved = true
                        lp.x = initX + dx
                        lp.y = initY + dy
                        rootView?.let { v ->
                            try {
                                windowManager.updateViewLayout(v, lp)
                            } catch (_: Throwable) {
                            }
                        }
                    }
                    true
                }

                MotionEvent.ACTION_UP -> {
                    if (!moved && onClick != null) {
                        onClick()
                    }
                    true
                }

                else -> false
            }
        }
    }

    private fun setCollapsed(collapsed: Boolean) {
        isCollapsed = collapsed
        expandedPanel?.visibility = if (collapsed) View.GONE else View.VISIBLE
        collapsedBall?.visibility = if (collapsed) View.VISIBLE else View.GONE
    }

    private fun adjustOffset(deltaMs: Double) {
        val nextOffset = AndroidUiStateStore.getCachedState().offsetMs + deltaMs
        AndroidUiStateStore.updateOffsetAndSave(bridge, nextOffset)
        updateHeaderAndBadges()
        txtStatusLine?.text = String.format(Locale.US, "看谱偏移已调整为 %+.1f ms（下局生效）", nextOffset)
    }

    private fun startQueueAsync() {
        val snapshot = AndroidUiStateStore.getCachedState()
        val enabledKeys = AndroidUiStateStore.normalizeQueueItems(snapshot.queueItems)
            .filter { it.enabled }
            .map { it.taskKey }
        if (enabledKeys.isEmpty()) {
            txtStatusLine?.text = "请至少勾选 1 个任务再开始执行"
            return
        }

        isPlaying = true
        queueIndex = 1
        queueTotal = enabledKeys.size
        currentStepLabel = AndroidUiStateStore.taskDisplayName(enabledKeys.first())
        updateHeaderAndBadges()
        txtStatusLine?.text = "正在校验并启动 ${enabledKeys.size} 项任务队列…"

        Thread {
            try {
                val boardReady = if (AndroidUiStateStore.TASK_BOARD in enabledKeys) {
                    try {
                        val bObj = JSONObject(bridge.getSavedBoardPlanSummary())
                        bObj.optBoolean("ok", false) && bObj.optBoolean("exists", false)
                    } catch (_: Throwable) {
                        false
                    }
                } else {
                    hasSavedBoardPlan
                }

                val built = AndroidUiStateStore.buildTaskQueuePayloadJson(snapshot, boardReady)
                for (w in built.warnings) {
                    bridge.recordLog("WARNING", w)
                }
                if (!built.ok) {
                    mainHandler.post {
                        hasSavedBoardPlan = boardReady
                        isPlaying = false
                        queueIndex = 0
                        queueTotal = 0
                        currentStepLabel = ""
                        renderFromStateStore()
                        txtStatusLine?.text = built.error
                    }
                    return@Thread
                }

                val res = bridge.startTaskQueue(built.payloadJson, logListener)
                val obj = JSONObject(res)
                if (!obj.optBoolean("ok", false)) {
                    val err = obj.optString("error", "队列启动失败")
                    mainHandler.post {
                        isPlaying = false
                        queueIndex = 0
                        queueTotal = 0
                        currentStepLabel = ""
                        updateHeaderAndBadges()
                        txtStatusLine?.text = err
                    }
                } else {
                    mainHandler.post {
                        hasSavedBoardPlan = boardReady
                        queueIndex = 1
                        queueTotal = built.stepCount
                        updateHeaderAndBadges()
                        setCollapsed(true)
                    }
                }
            } catch (t: Throwable) {
                mainHandler.post {
                    isPlaying = false
                    queueIndex = 0
                    queueTotal = 0
                    currentStepLabel = ""
                    updateHeaderAndBadges()
                    txtStatusLine?.text = "启动异常: ${t.message}"
                }
            }
        }.start()
    }

    private fun stopPlayingAndRelease() {
        isPlaying = false
        queueIndex = 0
        queueTotal = 0
        currentStepLabel = ""
        updateHeaderAndBadges()
        txtStatusLine?.text = "正在停止队列并释放触点..."
        Thread {
            try {
                bridge.stopPlay()
            } catch (_: Throwable) {
            } finally {
                try {
                    bridge.touchClient.releaseAll()
                } catch (_: Throwable) {
                }
            }
            mainHandler.post {
                isPlaying = false
                queueIndex = 0
                queueTotal = 0
                currentStepLabel = ""
                updateHeaderAndBadges()
                txtStatusLine?.text = "已停止"
            }
        }.start()
    }

    private fun refreshPlayStateFromPython() {
        Thread {
            try {
                val st = JSONObject(bridge.getStatus())
                val running = st.optBoolean("running", false)
                val qIdx = st.optInt("queue_index", 0)
                val qTotal = st.optInt("queue_total", 0)
                val stepLabel = st.optString("current_step_label", "")
                mainHandler.post {
                    isPlaying = running
                    queueIndex = if (running) qIdx else 0
                    queueTotal = if (running) qTotal else 0
                    currentStepLabel = if (running) stepLabel else ""
                    updateHeaderAndBadges()
                }
            } catch (_: Throwable) {
            }
        }.start()
    }

    private fun updateHeaderAndBadges() {
        val state = AndroidUiStateStore.getCachedState()
        val selectedCount = state.queueItems.count { it.enabled }

        btnTogglePlay?.text = if (isPlaying) "⏹ 停止" else "▶ 开始"

        txtTitle?.text = if (isPlaying) {
            if (queueTotal > 0 && queueIndex > 0) {
                val suffix = if (currentStepLabel.isNotBlank()) " · $currentStepLabel" else ""
                "队列 $queueIndex/$queueTotal$suffix"
            } else {
                "运行中"
            }
        } else {
            "就绪 · 已选 $selectedCount 项"
        }

        collapsedBall?.text = if (isPlaying) {
            if (queueTotal > 0 && queueIndex > 0) "$queueIndex/$queueTotal" else "▶"
        } else {
            "AA"
        }

        val arrow = if (isOffsetExpanded) "▴" else "▾"
        btnOffsetToggle?.text = String.format(Locale.US, "偏移 %+.0fms %s", state.offsetMs, arrow)
        txtOffsetBadge?.text = String.format(Locale.US, "%+.1fms", state.offsetMs)
    }

    override fun onDestroy() {
        bridge.removeLogListener(logListener)
        bridge.removeStateListener(stateListener)
        try {
            bridge.stopPlay()
        } catch (_: Throwable) {
        }
        try {
            bridge.touchClient.releaseAll()
        } catch (_: Throwable) {
        }
        rootView?.let { v ->
            try {
                windowManager.removeView(v)
            } catch (_: Throwable) {
            }
        }
        rootView = null
        super.onDestroy()
    }
}
