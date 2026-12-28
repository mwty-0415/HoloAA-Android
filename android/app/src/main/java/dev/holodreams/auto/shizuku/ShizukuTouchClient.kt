package dev.holodreams.auto.shizuku

import android.content.ComponentName
import android.content.Context
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.IBinder
import android.util.Log
import dev.holodreams.auto.ITouchInjectorService
import rikka.shizuku.Shizuku
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Shizuku 权限检测/申请、UserService 绑定与断线自动重连客户端。
 */
class ShizukuTouchClient(private val appContext: Context) {

    companion object {
        private const val TAG = "ShizukuTouchClient"
        const val REQUEST_CODE_SHIZUKU = 10042
    }

    @Volatile
    private var service: ITouchInjectorService? = null

    private val binding = AtomicBoolean(false)

    @Volatile
    private var bindLatch: CountDownLatch? = null

    private val userServiceArgs: Shizuku.UserServiceArgs by lazy {
        Shizuku.UserServiceArgs(
            ComponentName(appContext.packageName, TouchInjectorService::class.java.name),
        )
            .daemon(false)
            .processNameSuffix("touch_injector")
            .debuggable(false)
            .version(1)
    }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val svc = if (binder != null && binder.pingBinder()) {
                ITouchInjectorService.Stub.asInterface(binder)
            } else {
                null
            }
            service = svc
            binding.set(false)
            bindLatch?.countDown()
            Log.i(TAG, "Shizuku TouchInjectorService 已连接 (alive=${svc?.isAlive == true})")
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
            binding.set(false)
            Log.w(TAG, "Shizuku TouchInjectorService 连接断开")
        }
    }

    fun isShizukuAvailable(): Boolean {
        return try {
            Shizuku.pingBinder()
        } catch (_: Throwable) {
            false
        }
    }

    fun hasPermission(): Boolean {
        if (!isShizukuAvailable()) return false
        return try {
            !Shizuku.isPreV11() && Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED
        } catch (_: Throwable) {
            false
        }
    }

    fun requestPermission(): Boolean {
        if (!isShizukuAvailable()) return false
        if (hasPermission()) return true
        return try {
            if (!Shizuku.isPreV11()) {
                Shizuku.requestPermission(REQUEST_CODE_SHIZUKU)
                true
            } else {
                false
            }
        } catch (t: Throwable) {
            Log.w(TAG, "请求 Shizuku 权限失败: ${t.message}")
            false
        }
    }

    fun isConnected(): Boolean {
        val svc = service ?: return false
        return try {
            svc.asBinder().pingBinder() && svc.isAlive
        } catch (_: Throwable) {
            service = null
            false
        }
    }

    fun ensureBound(timeoutMs: Long = 3500L): Boolean {
        if (isConnected()) return true
        if (!hasPermission()) return false

        val latch = if (binding.compareAndSet(false, true)) {
            CountDownLatch(1).also {
                bindLatch = it
                try {
                    Shizuku.bindUserService(userServiceArgs, connection)
                } catch (t: Throwable) {
                    binding.set(false)
                    it.countDown()
                    Log.e(TAG, "绑定 Shizuku UserService 失败: ${t.message}", t)
                    return false
                }
            }
        } else {
            bindLatch
        }

        if (latch != null && timeoutMs > 0L) {
            try {
                latch.await(timeoutMs, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        return isConnected()
    }

    fun dispatchBatch(
        packedOps: ByteArray,
        captureWidth: Int,
        captureHeight: Int,
        displayWidth: Int,
        displayHeight: Int,
    ): Boolean {
        var svc = service
        if (svc == null || !isConnected()) {
            if (!ensureBound(1500L)) {
                return false
            }
            svc = service ?: return false
        }
        return try {
            svc.dispatchBatch(packedOps, captureWidth, captureHeight, displayWidth, displayHeight)
        } catch (t: Throwable) {
            Log.w(TAG, "dispatchBatch IPC 失败，尝试重连一次: ${t.message}")
            service = null
            if (ensureBound(1500L)) {
                try {
                    service?.dispatchBatch(packedOps, captureWidth, captureHeight, displayWidth, displayHeight) ?: false
                } catch (_: Throwable) {
                    false
                }
            } else {
                false
            }
        }
    }

    fun releaseAll() {
        val svc = service ?: return
        try {
            svc.releaseAll()
        } catch (t: Throwable) {
            Log.w(TAG, "releaseAll 异常: ${t.message}")
        }
    }

    fun unbind() {
        releaseAll()
        service = null
        binding.set(false)
        try {
            if (isShizukuAvailable()) {
                Shizuku.unbindUserService(userServiceArgs, connection, true)
            }
        } catch (t: Throwable) {
            Log.d(TAG, "unbindUserService 忽略异常: ${t.message}")
        }
    }
}
