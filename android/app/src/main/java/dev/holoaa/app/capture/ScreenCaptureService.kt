package dev.holoaa.app.capture

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Process
import android.util.Log
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import dev.holoaa.app.R
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 基于 MediaProjection + ImageReader 的硬件低延迟截帧前台服务（H=720 等高偶数分辨率）。
 *
 * - 完整兼容 Android 14/15：先 `startForeground(..., FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)`，
 *   并在 `createVirtualDisplay` 前注册 `MediaProjection.Callback`；
 * - 独立 HandlerThread 监听最新帧、正确剥离 `rowStride` 尾部填充、仅保留最新帧 + 单调时间戳。
 */
class ScreenCaptureService : Service() {

    data class FramePacket(
        val rgba: ByteArray,
        val width: Int,
        val height: Int,
        val timestampSec: Double,
        val frameSeq: Long = 0L,
    )

    companion object {
        private const val TAG = "HoloAACapture"
        private const val CHANNEL_ID = "holoaa_capture"
        private const val NOTIF_ID = 2001
        private const val TARGET_HEIGHT = 720

        const val ACTION_START = "dev.holoaa.app.action.START_CAPTURE"
        const val ACTION_STOP = "dev.holoaa.app.action.STOP_CAPTURE"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"

        @Volatile
        private var instance: ScreenCaptureService? = null

        @Volatile
        var onProjectionStoppedListener: (() -> Unit)? = null

        private val frameLock = Any()
        private var frontBuffer: ByteArray? = null
        private var backBuffer: ByteArray? = null
        private var latestTimestampSec: Double = 0.0
        private var frameSeq: Long = 0L
        private var fpsWindowStartNs: Long = 0L
        private var fpsWindowFrames: Int = 0
        private var currentCaptureFps: Double = 0.0
        private var captureWidth: Int = 1280
        private var captureHeight: Int = TARGET_HEIGHT
        private var displayWidth: Int = 1280
        private var displayHeight: Int = TARGET_HEIGHT

        fun isRunning(): Boolean = instance != null

        fun getCaptureFps(): Double {
            synchronized(frameLock) {
                return currentCaptureFps
            }
        }

        fun getFrameSize(): Pair<Int, Int> {
            synchronized(frameLock) {
                return Pair(captureWidth, captureHeight)
            }
        }

        fun getDisplaySize(): Pair<Int, Int> {
            synchronized(frameLock) {
                return Pair(displayWidth, displayHeight)
            }
        }

        fun grabLatestFrame(): FramePacket? {
            synchronized(frameLock) {
                val buf = frontBuffer ?: return null
                return FramePacket(
                    rgba = buf.copyOf(),
                    width = captureWidth,
                    height = captureHeight,
                    timestampSec = latestTimestampSec,
                    frameSeq = frameSeq,
                )
            }
        }

        @Suppress("PLATFORM_CLASS_MAPPED_TO_KOTLIN")
        fun grabRegion(y0: Int, y1: Int, afterSeq: Long = -1L, waitMs: Long = 8L): FramePacket? {
            synchronized(frameLock) {
                if (afterSeq >= 0L && frameSeq == afterSeq && frontBuffer != null && waitMs > 0L) {
                    val deadlineNs = System.nanoTime() + waitMs * 1_000_000L
                    while (frameSeq == afterSeq && instance != null) {
                        val remNs = deadlineNs - System.nanoTime()
                        if (remNs <= 0L) break
                        val ms = remNs / 1_000_000L
                        val ns = (remNs % 1_000_000L).toInt()
                        try {
                            (frameLock as Object).wait(ms, ns)
                        } catch (_: InterruptedException) {
                            Thread.currentThread().interrupt()
                            break
                        }
                    }
                }
                val buf = frontBuffer ?: return null
                val w = captureWidth
                val h = captureHeight
                if (w <= 0 || h <= 0 || buf.size < w * h * 4) return null
                val yc0 = y0.coerceIn(0, h - 1)
                val yc1 = y1.coerceIn(yc0 + 1, h)
                val outH = yc1 - yc0
                val rowBytes = w * 4
                val out = ByteArray(outH * rowBytes)
                System.arraycopy(buf, yc0 * rowBytes, out, 0, out.size)
                return FramePacket(
                    rgba = out,
                    width = w,
                    height = outH,
                    timestampSec = latestTimestampSec,
                    frameSeq = frameSeq,
                )
            }
        }

        fun grabRect(x: Int, y: Int, w: Int, h: Int): FramePacket? {
            synchronized(frameLock) {
                val buf = frontBuffer ?: return null
                val cw = captureWidth
                val ch = captureHeight
                if (cw <= 0 || ch <= 0 || buf.size < cw * ch * 4) return null
                val x0 = x.coerceIn(0, cw - 1)
                val y0 = y.coerceIn(0, ch - 1)
                val x1 = (x0 + w.coerceAtLeast(1)).coerceIn(x0 + 1, cw)
                val y1 = (y0 + h.coerceAtLeast(1)).coerceIn(y0 + 1, ch)
                val outW = x1 - x0
                val outH = y1 - y0
                val srcRowBytes = cw * 4
                val dstRowBytes = outW * 4
                val out = ByteArray(outH * dstRowBytes)
                val xByteOff = x0 * 4
                for (row in 0 until outH) {
                    System.arraycopy(buf, (y0 + row) * srcRowBytes + xByteOff, out, row * dstRowBytes, dstRowBytes)
                }
                return FramePacket(
                    rgba = out,
                    width = outW,
                    height = outH,
                    timestampSec = latestTimestampSec,
                    frameSeq = frameSeq,
                )
            }
        }

        fun startCapture(context: Context, resultCode: Int, data: Intent) {
            val intent = Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_RESULT_CODE, resultCode)
                putExtra(EXTRA_RESULT_DATA, data)
            }
            context.startForegroundService(intent)
        }

        fun stopCapture(context: Context) {
            val intent = Intent(context, ScreenCaptureService::class.java).apply {
                action = ACTION_STOP
            }
            context.startService(intent)
        }
    }

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            Log.w(TAG, "收到系统 MediaProjection.Callback.onStop，安全停止截帧服务")
            teardownProjection()
            try {
                onProjectionStoppedListener?.invoke()
            } catch (_: Throwable) {
            }
            stopSelf()
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                teardownProjection()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }

            ACTION_START -> {
                startForegroundCompat()
                val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
                @Suppress("DEPRECATION")
                val data: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
                } else {
                    intent.getParcelableExtra(EXTRA_RESULT_DATA)
                }
                if (resultCode != Activity.RESULT_OK || data == null) {
                    Log.e(TAG, "MediaProjection 授权参数无效，退出截帧服务")
                    stopSelf()
                    return START_NOT_STICKY
                }
                startProjection(resultCode, data)
            }
        }
        return START_NOT_STICKY
    }

    private fun startForegroundCompat() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                getString(R.string.notif_channel_name),
                NotificationManager.IMPORTANCE_LOW,
            )
            nm.createNotificationChannel(ch)
        }
        val notif: Notification = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(getString(R.string.notif_capture_running))
            .setOngoing(true)
            .build()

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIF_ID, notif)
        }
    }

    private fun computeLandscapeSizes(): Pair<Pair<Int, Int>, Pair<Int, Int>> {
        val wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val bounds = wm.maximumWindowMetrics.bounds
        val dispW = max(bounds.width(), bounds.height()).coerceAtLeast(1280)
        val dispH = min(bounds.width(), bounds.height()).coerceAtLeast(720)
        val capH = TARGET_HEIGHT
        val rawCapW = (dispW.toDouble() * capH.toDouble() / dispH.toDouble()).roundToInt()
        // 强制偶数宽度，避免硬件编码器/渲染器对齐偏差
        val capW = ((rawCapW + 1) / 2) * 2
        return Pair(Pair(dispW, dispH), Pair(capW.coerceAtLeast(720), capH))
    }

    private fun startProjection(resultCode: Int, data: Intent) {
        teardownProjection()

        val (dispSize, capSize) = computeLandscapeSizes()
        val dispW = dispSize.first
        val dispH = dispSize.second
        val capW = capSize.first
        val capH = capSize.second
        val densityDpi = resources.displayMetrics.densityDpi

        val totalBytes = capW * capH * 4
        synchronized(frameLock) {
            displayWidth = dispW
            displayHeight = dispH
            captureWidth = capW
            captureHeight = capH
            frontBuffer = null
            backBuffer = ByteArray(totalBytes)
            latestTimestampSec = 0.0
            frameSeq = 0L
            fpsWindowStartNs = System.nanoTime()
            fpsWindowFrames = 0
            currentCaptureFps = 0.0
        }

        val thread = HandlerThread("HoloAACaptureThread", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        val handler = Handler(thread.looper)
        captureThread = thread
        captureHandler = handler

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val mp = mpm.getMediaProjection(resultCode, data)
        if (mp == null) {
            Log.e(TAG, "getMediaProjection 返回 null")
            teardownProjection()
            stopSelf()
            return
        }
        mediaProjection = mp
        mp.registerCallback(projectionCallback, handler)

        val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 3)
        @Suppress("PLATFORM_CLASS_MAPPED_TO_KOTLIN")
        reader.setOnImageAvailableListener({ r ->
            val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val plane = image.planes[0]
                val buffer = plane.buffer
                val pixelStride = plane.pixelStride
                val rowStride = plane.rowStride
                val rowBytes = capW * pixelStride
                val writeBuf = synchronized(frameLock) {
                    backBuffer?.takeIf { it.size == totalBytes }
                } ?: ByteArray(totalBytes)

                if (pixelStride == 4 && rowStride == rowBytes) {
                    buffer.rewind()
                    buffer.get(writeBuf, 0, totalBytes)
                } else {
                    for (row in 0 until capH) {
                        buffer.position(row * rowStride)
                        buffer.get(writeBuf, row * rowBytes, rowBytes)
                    }
                }
                val nowNs = System.nanoTime()
                val tsSec = nowNs / 1_000_000_000.0
                synchronized(frameLock) {
                    if (captureWidth == capW && captureHeight == capH) {
                        val prevFront = frontBuffer
                        frontBuffer = writeBuf
                        backBuffer = if (prevFront != null && prevFront.size == totalBytes) prevFront else null
                        latestTimestampSec = tsSec
                        frameSeq += 1L
                        if (fpsWindowStartNs == 0L) {
                            fpsWindowStartNs = nowNs
                            fpsWindowFrames = 0
                        }
                        fpsWindowFrames += 1
                        val elapsedNs = nowNs - fpsWindowStartNs
                        if (elapsedNs >= 1_000_000_000L) {
                            currentCaptureFps = fpsWindowFrames * 1_000_000_000.0 / elapsedNs.toDouble()
                            fpsWindowStartNs = nowNs
                            fpsWindowFrames = 0
                        } else if (currentCaptureFps <= 0.0 && elapsedNs >= 200_000_000L) {
                            currentCaptureFps = fpsWindowFrames * 1_000_000_000.0 / elapsedNs.toDouble()
                        }
                        (frameLock as Object).notifyAll()
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "读取 ImageReader 帧异常: ${t.message}")
            } finally {
                image.close()
            }
        }, handler)
        imageReader = reader

        virtualDisplay = mp.createVirtualDisplay(
            "HoloAACapture",
            capW,
            capH,
            densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader.surface,
            null,
            handler,
        )
        instance = this
        Log.i(TAG, "MediaProjection 截帧已启动: capture=${capW}x${capH}, display=${dispW}x${dispH}")
    }

    @Suppress("PLATFORM_CLASS_MAPPED_TO_KOTLIN")
    private fun teardownProjection() {
        instance = null
        synchronized(frameLock) {
            currentCaptureFps = 0.0
            fpsWindowFrames = 0
            fpsWindowStartNs = 0L
            (frameLock as Object).notifyAll()
        }
        try {
            virtualDisplay?.release()
        } catch (_: Throwable) {
        }
        virtualDisplay = null

        try {
            imageReader?.setOnImageAvailableListener(null, null)
            imageReader?.close()
        } catch (_: Throwable) {
        }
        imageReader = null

        try {
            mediaProjection?.unregisterCallback(projectionCallback)
            mediaProjection?.stop()
        } catch (_: Throwable) {
        }
        mediaProjection = null

        try {
            captureThread?.quitSafely()
        } catch (_: Throwable) {
        }
        captureThread = null
        captureHandler = null
    }

    override fun onDestroy() {
        teardownProjection()
        super.onDestroy()
    }
}
