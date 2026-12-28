package dev.holoaa.app.shizuku

import android.hardware.input.InputManager
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.InputDevice
import android.view.InputEvent
import android.view.MotionEvent
import dev.holoaa.app.ITouchInjectorService
import org.lsposed.hiddenapibypass.HiddenApiBypass
import java.lang.reflect.Method
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.system.exitProcess

/**
 * 运行于 Shizuku shell (UID 2000) 进程的高速真 10 指触控注入服务。
 *
 * 与 Python 侧 `holodreams_auto/device/android_local.py` 严格对齐 6 字节小端协议：
 * `struct.pack("<BBhh", op, finger, x, y)`
 * - op: 0 = DOWN, 1 = MOVE, 2 = UP
 * - finger: 0..9
 * - x, y: int16 截帧坐标，按 captureWidth/Height -> displayWidth/Height 映射至物理横屏坐标
 */
class TouchInjectorService : ITouchInjectorService.Stub() {

    companion object {
        private const val TAG = "HoloAATouchInjector"
        private const val OP_DOWN = 0
        private const val OP_MOVE = 1
        private const val OP_UP = 2
        private const val EVENT_BYTES = 6
        private const val MAX_FINGERS = 10
        private const val INJECT_INPUT_EVENT_MODE_ASYNC = 0
    }

    private val lock = Any()
    private val activePointers = LinkedHashMap<Int, Pair<Float, Float>>(MAX_FINGERS)
    private var downTime: Long = 0L

    private var inputManagerInstance: Any? = null
    private var injectMethod: Method? = null

    init {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            try {
                HiddenApiBypass.addHiddenApiExemptions("")
            } catch (t: Throwable) {
                Log.w(TAG, "HiddenApiBypass 跳过（兼容兜底）: ${t.message}")
            }
        }
        initInputManagerReflection()
    }

    private fun initInputManagerReflection() {
        // 1. 优先尝试 Android 14/15 的 android.hardware.input.InputManagerGlobal.getInstance()
        try {
            val globalCls = Class.forName("android.hardware.input.InputManagerGlobal")
            val inst = globalCls.getMethod("getInstance").invoke(null)
            val method = globalCls.getMethod(
                "injectInputEvent",
                InputEvent::class.java,
                Int::class.javaPrimitiveType,
            )
            if (inst != null) {
                inputManagerInstance = inst
                injectMethod = method
                Log.i(TAG, "已绑定 InputManagerGlobal.injectInputEvent (Android 14/15 路径)")
                return
            }
        } catch (t: Throwable) {
            Log.d(TAG, "InputManagerGlobal 不可用，尝试回退 InputManager: ${t.message}")
        }

        // 2. 回退 Android 11-13 的 android.hardware.input.InputManager.getInstance()
        try {
            val imCls = InputManager::class.java
            val inst = imCls.getMethod("getInstance").invoke(null)
            val method = imCls.getMethod(
                "injectInputEvent",
                InputEvent::class.java,
                Int::class.javaPrimitiveType,
            )
            if (inst != null) {
                inputManagerInstance = inst
                injectMethod = method
                Log.i(TAG, "已绑定 InputManager.injectInputEvent (Android 11-13 路径)")
                return
            }
        } catch (t: Throwable) {
            Log.e(TAG, "反射绑定 InputManager 失败: ${t.message}", t)
        }
    }

    override fun isAlive(): Boolean = inputManagerInstance != null && injectMethod != null

    override fun dispatchBatch(
        packedOps: ByteArray?,
        captureWidth: Int,
        captureHeight: Int,
        displayWidth: Int,
        displayHeight: Int,
    ): Boolean {
        if (packedOps == null || packedOps.isEmpty()) return true
        if (packedOps.size % EVENT_BYTES != 0) {
            Log.w(TAG, "非法批触控载荷长度: ${packedOps.size}")
            return false
        }
        if (captureWidth <= 0 || captureHeight <= 0 || displayWidth <= 0 || displayHeight <= 0) {
            Log.w(TAG, "非法尺寸映射: ${captureWidth}x${captureHeight} -> ${displayWidth}x${displayHeight}")
            return false
        }
        if (inputManagerInstance == null || injectMethod == null) {
            initInputManagerReflection()
            if (inputManagerInstance == null || injectMethod == null) {
                return false
            }
        }

        val scaleX = displayWidth.toFloat() / captureWidth.toFloat()
        val scaleY = displayHeight.toFloat() / captureHeight.toFloat()
        val maxX = (displayWidth - 1).coerceAtLeast(0).toFloat()
        val maxY = (displayHeight - 1).coerceAtLeast(0).toFloat()

        val bb = ByteBuffer.wrap(packedOps).order(ByteOrder.LITTLE_ENDIAN)
        val count = packedOps.size / EVENT_BYTES

        synchronized(lock) {
            var pendingMove = false
            var allOk = true

            fun flushMovesIfNeeded() {
                if (pendingMove && activePointers.isNotEmpty()) {
                    if (!emitMotionEventLocked(MotionEvent.ACTION_MOVE, -1, SystemClock.uptimeMillis())) {
                        allOk = false
                    }
                    pendingMove = false
                }
            }

            for (i in 0 until count) {
                val op = bb.get().toInt() and 0xFF
                val finger = bb.get().toInt() and 0xFF
                val rawX = bb.short.toInt()
                val rawY = bb.short.toInt()
                if (finger !in 0 until MAX_FINGERS) {
                    continue
                }
                val fx = (rawX.toFloat() * scaleX).coerceIn(0f, maxX)
                val fy = (rawY.toFloat() * scaleY).coerceIn(0f, maxY)

                when (op) {
                    OP_DOWN -> {
                        flushMovesIfNeeded()
                        // 若该指仍在活跃表内，先防御性干净抬起旧指
                        if (activePointers.containsKey(finger)) {
                            if (!emitUpLocked(finger, SystemClock.uptimeMillis())) {
                                allOk = false
                            }
                        }
                        val now = SystemClock.uptimeMillis()
                        val wasEmpty = activePointers.isEmpty()
                        activePointers[finger] = Pair(fx, fy)
                        if (wasEmpty) {
                            downTime = now
                            if (!emitMotionEventLocked(MotionEvent.ACTION_DOWN, finger, now)) {
                                allOk = false
                            }
                        } else {
                            if (!emitMotionEventLocked(MotionEvent.ACTION_POINTER_DOWN, finger, now)) {
                                allOk = false
                            }
                        }
                    }

                    OP_MOVE -> {
                        if (activePointers.containsKey(finger)) {
                            activePointers[finger] = Pair(fx, fy)
                            pendingMove = true
                        }
                    }

                    OP_UP -> {
                        flushMovesIfNeeded()
                        if (activePointers.containsKey(finger)) {
                            activePointers[finger] = Pair(fx, fy)
                            if (!emitUpLocked(finger, SystemClock.uptimeMillis())) {
                                allOk = false
                            }
                        }
                    }
                }
            }

            flushMovesIfNeeded()
            return allOk
        }
    }

    private fun emitUpLocked(finger: Int, eventTime: Long): Boolean {
        if (!activePointers.containsKey(finger)) return true
        val ok = if (activePointers.size <= 1) {
            emitMotionEventLocked(MotionEvent.ACTION_UP, finger, eventTime)
        } else {
            emitMotionEventLocked(MotionEvent.ACTION_POINTER_UP, finger, eventTime)
        }
        activePointers.remove(finger)
        if (activePointers.isEmpty()) {
            downTime = 0L
        }
        return ok
    }

    private fun emitMotionEventLocked(baseAction: Int, targetFinger: Int, eventTime: Long): Boolean {
        val n = activePointers.size
        if (n <= 0) return true
        val inst = inputManagerInstance ?: return false
        val method = injectMethod ?: return false

        val props = arrayOfNulls<MotionEvent.PointerProperties>(n)
        val coords = arrayOfNulls<MotionEvent.PointerCoords>(n)
        val isUpAction = baseAction == MotionEvent.ACTION_UP || baseAction == MotionEvent.ACTION_POINTER_UP
        var targetIndex = 0
        var idx = 0
        for ((fid, pos) in activePointers) {
            val p = MotionEvent.PointerProperties()
            p.id = fid
            p.toolType = MotionEvent.TOOL_TYPE_FINGER
            props[idx] = p

            val c = MotionEvent.PointerCoords()
            c.x = pos.first
            c.y = pos.second
            c.pressure = if (isUpAction && fid == targetFinger) 0.0f else 1.0f
            c.size = 1.0f
            coords[idx] = c

            if (fid == targetFinger) {
                targetIndex = idx
            }
            idx++
        }

        val action = when (baseAction) {
            MotionEvent.ACTION_POINTER_DOWN,
            MotionEvent.ACTION_POINTER_UP,
            -> baseAction or (targetIndex shl MotionEvent.ACTION_POINTER_INDEX_SHIFT)
            else -> baseAction
        }

        val effectiveDownTime = if (downTime > 0L) downTime else eventTime
        val event = MotionEvent.obtain(
            effectiveDownTime,
            eventTime,
            action,
            n,
            props,
            coords,
            0,
            0,
            1.0f,
            1.0f,
            0,
            0,
            InputDevice.SOURCE_TOUCHSCREEN,
            0,
        )
        return try {
            val res = method.invoke(inst, event, INJECT_INPUT_EVENT_MODE_ASYNC)
            (res as? Boolean) ?: true
        } catch (t: Throwable) {
            Log.e(TAG, "injectInputEvent 异常 (action=$action, n=$n): ${t.message}")
            false
        } finally {
            event.recycle()
        }
    }

    override fun releaseAll() {
        synchronized(lock) {
            if (activePointers.isEmpty()) return
            val remaining = activePointers.keys.toList()
            val now = SystemClock.uptimeMillis()
            for (fid in remaining) {
                emitUpLocked(fid, now)
            }
            activePointers.clear()
            downTime = 0L
        }
    }

    override fun destroy() {
        try {
            releaseAll()
        } catch (_: Throwable) {
        }
        exitProcess(0)
    }
}
