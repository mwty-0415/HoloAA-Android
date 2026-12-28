package dev.holodreams.auto.capture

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
import android.util.Log
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import dev.holodreams.auto.R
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
    )

    companion object {
        private const val TAG = "ScreenCaptureService"
        private const val CHANNEL_ID = "holodreams_capture"
        private const val NOTIF_ID = 2001
        private const val TARGET_HEIGHT = 720

        const val ACTION_START = "dev.holodreams.auto.action.START_CAPTURE"
        const val ACTION_STOP = "dev.holodreams.auto.action.STOP_CAPTURE"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"

        @Volatile
        private var instance: ScreenCaptureService? = null

        private val frameLock = Any()
        private var latestBuffer: ByteArray? = null
        private var latestTimestampSec: Double = 0.0
        private var captureWidth: Int = 1280
        private var captureHeight: Int = TARGET_HEIGHT
        private var displayWidth: Int = 1280
        private var displayHeight: Int = TARGET_HEIGHT

        fun isRunning(): Boolean = instance != null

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
                val buf = latestBuffer ?: return null
                return FramePacket(
                    rgba = buf.copyOf(),
                    width = captureWidth,
                    height = captureHeight,
                    timestampSec = latestTimestampSec,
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
    private var scratchBuffer: ByteArray? = null

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            Log.i(TAG, "收到系统 MediaProjection.Callback.onStop，安全停止截帧服务")
            teardownProjection()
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

        synchronized(frameLock) {
            displayWidth = dispW
            displayHeight = dispH
            captureWidth = capW
            captureHeight = capH
            latestBuffer = null
            latestTimestampSec = 0.0
        }
        scratchBuffer = ByteArray(capW * capH * 4)

        val thread = HandlerThread("HoloCaptureThread").apply { start() }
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

        val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
        reader.setOnImageAvailableListener({ r ->
            val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val plane = image.planes[0]
                val buffer = plane.buffer
                val pixelStride = plane.pixelStride
                val rowStride = plane.rowStride
                val rowBytes = capW * pixelStride
                val totalBytes = capW * capH * 4
                val scratch = scratchBuffer?.takeIf { it.size == totalBytes } ?: ByteArray(totalBytes).also {
                    scratchBuffer = it
                }

                if (pixelStride == 4 && rowStride == rowBytes) {
                    buffer.rewind()
                    buffer.get(scratch, 0, totalBytes)
                } else {
                    for (row in 0 until capH) {
                        buffer.position(row * rowStride)
                        buffer.get(scratch, row * rowBytes, rowBytes)
                    }
                }
                val tsSec = System.nanoTime() / 1_000_000_000.0
                synchronized(frameLock) {
                    val dst = latestBuffer?.takeIf { it.size == totalBytes } ?: ByteArray(totalBytes).also {
                        latestBuffer = it
                    }
                    System.arraycopy(scratch, 0, dst, 0, totalBytes)
                    latestTimestampSec = tsSec
                }
            } catch (t: Throwable) {
                Log.w(TAG, "读取 ImageReader 帧异常: ${t.message}")
            } finally {
                image.close()
            }
        }, handler)
        imageReader = reader

        virtualDisplay = mp.createVirtualDisplay(
            "HoloDreamsCapture",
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

    private fun teardownProjection() {
        instance = null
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
