package dev.holoaa.app.ui

import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import dev.holoaa.app.R
import dev.holoaa.app.bridge.AndroidHostBridge
import org.json.JSONObject
import java.util.Locale
import kotlin.math.abs

/**
 * 不抢焦（FLAG_NOT_FOCUSABLE）可拖拽悬浮控制条：
 * - 提供「▶ 开始 / ⏹ 停止」、「偏移 -2ms / +2ms」、折叠成小圆球与单行实时状态；
 * - 停止或销毁服务时强制调用 `stopPlay()` 并 `touchClient.releaseAll()`。
 */
class FloatingControlService : Service() {

    companion object {
        const val ACTION_SHOW = "dev.holoaa.app.action.SHOW_FLOATING"
        const val ACTION_HIDE = "dev.holoaa.app.action.HIDE_FLOATING"

        const val EXTRA_SONG = "extra_song"
        const val EXTRA_DIFFICULTY = "extra_difficulty"
        const val EXTRA_OFFSET_MS = "extra_offset_ms"
        const val EXTRA_NOTE_SPEED = "extra_note_speed"
        const val EXTRA_LOOP_MODE = "extra_loop_mode"
        const val EXTRA_AUTO_DETECT = "extra_auto_detect"
        const val EXTRA_TASK_MODE = "extra_task_mode"
        const val EXTRA_TASK_PAYLOAD_JSON = "extra_task_payload_json"
    }

    private lateinit var windowManager: WindowManager
    private lateinit var bridge: AndroidHostBridge
    private val mainHandler = Handler(Looper.getMainLooper())

    private var rootView: View? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var expandedPanel: LinearLayout? = null
    private var collapsedBall: TextView? = null
    private var btnTogglePlay: Button? = null
    private var txtStatusLine: TextView? = null
    private var txtOffsetBadge: TextView? = null

    private var songQuery: String = ""
    private var difficulty: String = "expert"
    private var offsetMs: Double = -20.0
    private var noteSpeed: Double = 10.0
    private var loopMode: Boolean = true
    private var autoDetect: Boolean = true
    private var taskMode: String = "standalone"
    private var taskPayloadJson: String = "{}"
    private var isPlaying: Boolean = false
    private var isCollapsed: Boolean = false

    private val logListener = object : AndroidHostBridge.LogListener {
        override fun onLog(level: String, message: String) {
            mainHandler.post {
                txtStatusLine?.text = message
                if (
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

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        bridge = AndroidHostBridge.getOrCreate(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_HIDE -> {
                stopPlayingAndRelease()
                stopSelf()
                return START_NOT_STICKY
            }

            ACTION_SHOW, null -> {
                if (intent != null) {
                    songQuery = intent.getStringExtra(EXTRA_SONG)?.trim() ?: songQuery
                    difficulty = intent.getStringExtra(EXTRA_DIFFICULTY)?.trim() ?: difficulty
                    offsetMs = intent.getDoubleExtra(EXTRA_OFFSET_MS, offsetMs)
                    noteSpeed = intent.getDoubleExtra(EXTRA_NOTE_SPEED, noteSpeed)
                    loopMode = intent.getBooleanExtra(EXTRA_LOOP_MODE, loopMode)
                    autoDetect = intent.getBooleanExtra(EXTRA_AUTO_DETECT, autoDetect)
                    taskMode = intent.getStringExtra(EXTRA_TASK_MODE)?.trim()?.ifBlank { "standalone" } ?: taskMode
                    taskPayloadJson = intent.getStringExtra(EXTRA_TASK_PAYLOAD_JSON)?.trim()?.ifBlank { "{}" } ?: taskPayloadJson
                }
                ensureOverlayAttached()
                updateUiTexts()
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
            x = 40
            y = 120
        }

        expandedPanel = view.findViewById(R.id.layout_expanded)
        collapsedBall = view.findViewById(R.id.btn_collapsed_ball)
        btnTogglePlay = view.findViewById(R.id.btn_float_toggle)
        txtStatusLine = view.findViewById(R.id.txt_float_status)
        txtOffsetBadge = view.findViewById(R.id.txt_float_offset)

        val btnMinus = view.findViewById<Button>(R.id.btn_float_offset_minus)
        val btnPlus = view.findViewById<Button>(R.id.btn_float_offset_plus)
        val btnCollapse = view.findViewById<Button>(R.id.btn_float_collapse)
        val dragHandle = view.findViewById<View>(R.id.txt_float_handle)

        btnTogglePlay?.setOnClickListener {
            if (isPlaying) {
                stopPlayingAndRelease()
            } else {
                startPlayingAsync()
            }
        }

        btnMinus.setOnClickListener { adjustOffset(-2.0) }
        btnPlus.setOnClickListener { adjustOffset(+2.0) }
        btnCollapse.setOnClickListener { setCollapsed(true) }

        attachDragListener(dragHandle, onClick = null)
        collapsedBall?.let { ball ->
            attachDragListener(ball, onClick = { setCollapsed(false) })
        }

        windowManager.addView(view, params)
        rootView = view
        layoutParams = params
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
        offsetMs += deltaMs
        updateUiTexts()
        Thread {
            try {
                bridge.updateOffset(offsetMs)
                mainHandler.post {
                    txtStatusLine?.text = String.format(Locale.US, "偏移已调整为 %+.1f ms（下局生效）", offsetMs)
                }
            } catch (t: Throwable) {
                mainHandler.post {
                    txtStatusLine?.text = "保存偏移失败: ${t.message}"
                }
            }
        }.start()
    }

    private fun startPlayingAsync() {
        when (taskMode) {
            "standalone" -> {
                if (!autoDetect && songQuery.isBlank()) {
                    txtStatusLine?.text = "请先在主界面选择曲目（或开启自动识曲）"
                    return
                }
                isPlaying = true
                updateUiTexts()
                txtStatusLine?.text = if (autoDetect && songQuery.isBlank()) {
                    "自动识曲中…"
                } else {
                    "启动中：$songQuery [$difficulty]..."
                }
                Thread {
                    try {
                        val res = bridge.startStandalonePlay(
                            songQuery = songQuery,
                            difficulty = difficulty,
                            offsetMs = offsetMs,
                            noteSpeed = noteSpeed,
                            loopMode = loopMode,
                            listener = logListener,
                            autoDetect = autoDetect,
                        )
                        handleStartResponse(res)
                    } catch (t: Throwable) {
                        handleStartException(t)
                    }
                }.start()
            }

            "target_score", "clear_boost", "ap_s", "daily", "multi_grade", "multi_party" -> {
                isPlaying = true
                updateUiTexts()
                txtStatusLine?.text = when (taskMode) {
                    "target_score" -> "启动目标刷分中…"
                    "clear_boost" -> "启动自动清体力中…"
                    "daily" -> "启动一键日常（0 钻石保护）…"
                    "multi_grade" -> "启动共同演出·公开匹配中…"
                    "multi_party" -> "启动共同演出·派对房中…"
                    else -> "启动自动补 AP/S 中…"
                }
                Thread {
                    try {
                        val obj = try {
                            JSONObject(taskPayloadJson)
                        } catch (_: Throwable) {
                            JSONObject()
                        }
                        obj.put("mode", taskMode)
                        obj.put("offset_ms", offsetMs)
                        obj.put("note_speed", noteSpeed)
                        val res = bridge.startAutoTask(obj.toString(), logListener)
                        handleStartResponse(res, autoCollapse = true)
                    } catch (t: Throwable) {
                        handleStartException(t)
                    }
                }.start()
            }

            "board" -> {
                isPlaying = true
                updateUiTexts()
                txtStatusLine?.text = "启动自动点面板（0 钻石保护）…"
                Thread {
                    try {
                        val res = bridge.startBoardOptimize(taskPayloadJson, logListener)
                        handleStartResponse(res, autoCollapse = true)
                    } catch (t: Throwable) {
                        handleStartException(t)
                    }
                }.start()
            }

            else -> {
                txtStatusLine?.text = "未知任务模式：$taskMode"
            }
        }
    }

    private fun handleStartResponse(res: String, autoCollapse: Boolean = false) {
        val obj = JSONObject(res)
        if (!obj.optBoolean("ok", false)) {
            val err = obj.optString("error", "启动失败")
            mainHandler.post {
                isPlaying = false
                updateUiTexts()
                txtStatusLine?.text = err
            }
        } else if (autoCollapse) {
            mainHandler.post {
                setCollapsed(true)
            }
        }
    }

    private fun handleStartException(t: Throwable) {
        mainHandler.post {
            isPlaying = false
            updateUiTexts()
            txtStatusLine?.text = "启动异常: ${t.message}"
        }
    }

    private fun stopPlayingAndRelease() {
        isPlaying = false
        updateUiTexts()
        txtStatusLine?.text = "正在停止并释放触点..."
        Thread {
            bridge.stopPlay()
            mainHandler.post {
                isPlaying = false
                updateUiTexts()
                txtStatusLine?.text = "已停止"
            }
        }.start()
    }

    private fun refreshPlayStateFromPython() {
        Thread {
            try {
                val st = JSONObject(bridge.getStatus())
                val running = st.optBoolean("running", false)
                mainHandler.post {
                    isPlaying = running
                    updateUiTexts()
                }
            } catch (_: Throwable) {
            }
        }.start()
    }

    private fun updateUiTexts() {
        btnTogglePlay?.text = if (isPlaying) "⏹ 停止" else "▶ 开始"
        txtOffsetBadge?.text = String.format(Locale.US, "%+.0fms", offsetMs)
        collapsedBall?.text = if (isPlaying) "▶" else "AA"
    }

    override fun onDestroy() {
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
