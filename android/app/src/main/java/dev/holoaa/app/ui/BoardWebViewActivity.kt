package dev.holoaa.app.ui

import android.annotation.SuppressLint
import android.app.Activity
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.webkit.JavascriptInterface
import android.webkit.JsResult
import android.webkit.WebChromeClient
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import dev.holoaa.app.bridge.AndroidHostBridge
import dev.holoaa.app.databinding.ActivityBoardWebviewBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 内置一键抓面板浏览器：
 * - 加载 `https://holodori.best/tools/optimizer`，免手机端 F12 控制台；
 * - 提取前严格校验域名仅限 `holodori.best` / `www.holodori.best`；
 * - 注入 `HOLODORI_BROWSER_EXTRACTOR_JS` 并通过受控 `@JavascriptInterface`（`HoloBoardBridge`）
 *   + 轮询 `window.__HOLO_BOARD_JSON`（150ms 间隔，最长 18s）安全回传 JSON 并原子落盘。
 */
class BoardWebViewActivity : AppCompatActivity() {

    companion object {
        const val TARGET_URL = "https://holodori.best/tools/optimizer"
        private const val POLL_INTERVAL_MS = 150L
        private const val MAX_POLL_ATTEMPTS = 120 // 120 * 150ms = 18s
        private const val JS_BRIDGE_NAME = "HoloBoardBridge"
    }

    private lateinit var binding: ActivityBoardWebviewBinding
    private lateinit var bridge: AndroidHostBridge
    private val mainHandler = Handler(Looper.getMainLooper())
    private val extractPending = AtomicBoolean(false)
    private var pollAttempts = 0

    private inner class HoloBoardBridge {
        @JavascriptInterface
        fun onExtracted(json: String) {
            if (!extractPending.compareAndSet(true, false)) return
            mainHandler.removeCallbacks(pollRunnable)
            handleExtractedJson(json)
        }

        @JavascriptInterface
        fun onError(msg: String) {
            if (!extractPending.compareAndSet(true, false)) return
            mainHandler.removeCallbacks(pollRunnable)
            runOnUiThread {
                binding.btnBoardExtract.isEnabled = true
                binding.txtBoardWebStatus.text = "提取失败：$msg"
                Toast.makeText(this@BoardWebViewActivity, msg, Toast.LENGTH_LONG).show()
                bridge.recordLog("WARNING", "网页提取面板方案失败：$msg")
            }
        }
    }

    private val pollRunnable = object : Runnable {
        override fun run() {
            if (!extractPending.get()) return
            pollAttempts += 1
            if (pollAttempts > MAX_POLL_ATTEMPTS) {
                if (extractPending.compareAndSet(true, false)) {
                    binding.btnBoardExtract.isEnabled = true
                    val timeoutMsg = "超时未读取到面板方案，请先在网页计算并展开「面板规划 / Board plan」后重试"
                    binding.txtBoardWebStatus.text = timeoutMsg
                    Toast.makeText(this@BoardWebViewActivity, timeoutMsg, Toast.LENGTH_LONG).show()
                }
                return
            }
            binding.webBoard.evaluateJavascript(
                "(function(){try{var v=window.__HOLO_BOARD_JSON;if(typeof v==='string'&&v.length>2){window.$JS_BRIDGE_NAME.onExtracted(v);return 'OK';}}catch(e){try{window.$JS_BRIDGE_NAME.onError(String(e));}catch(_){}}return '';})();",
                null,
            )
            if (extractPending.get()) {
                mainHandler.postDelayed(this, POLL_INTERVAL_MS)
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityBoardWebviewBinding.inflate(layoutInflater)
        setContentView(binding.root)

        bridge = AndroidHostBridge.getOrCreate(this)

        binding.webBoard.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            useWideViewPort = true
            loadWithOverviewMode = true
            setSupportZoom(true)
            builtInZoomControls = true
            displayZoomControls = false
        }
        binding.webBoard.addJavascriptInterface(HoloBoardBridge(), JS_BRIDGE_NAME)
        binding.webBoard.webViewClient = object : WebViewClient() {
            override fun onPageFinished(view: WebView?, url: String?) {
                super.onPageFinished(view, url)
                binding.txtBoardWebStatus.text = "已加载：${url.orEmpty()}"
            }
        }
        binding.webBoard.webChromeClient = object : WebChromeClient() {
            override fun onJsAlert(view: WebView?, url: String?, message: String?, result: JsResult?): Boolean {
                val msg = message.orEmpty()
                if (msg.isNotBlank()) {
                    Toast.makeText(this@BoardWebViewActivity, msg, Toast.LENGTH_LONG).show()
                    binding.txtBoardWebStatus.text = msg
                    if (msg.contains("未找到面板规划") && extractPending.compareAndSet(true, false)) {
                        mainHandler.removeCallbacks(pollRunnable)
                        binding.btnBoardExtract.isEnabled = true
                    }
                }
                result?.confirm()
                return true
            }
        }

        binding.btnBoardBack.setOnClickListener {
            if (binding.webBoard.canGoBack()) {
                binding.webBoard.goBack()
            } else {
                finish()
            }
        }

        binding.btnBoardRefresh.setOnClickListener {
            binding.webBoard.reload()
        }

        binding.btnBoardExtract.setOnClickListener {
            triggerBoardExtraction()
        }

        binding.webBoard.loadUrl(TARGET_URL)
    }

    private fun isAllowedHolodoriHost(url: String?): Boolean {
        if (url.isNullOrBlank()) return false
        val parsed = try {
            Uri.parse(url)
        } catch (_: Throwable) {
            return false
        }
        val scheme = parsed.scheme?.lowercase(Locale.US) ?: return false
        val host = parsed.host?.lowercase(Locale.US) ?: return false
        return (scheme == "https" || scheme == "http") && (host == "holodori.best" || host == "www.holodori.best")
    }

    private fun triggerBoardExtraction() {
        val currentUrl = binding.webBoard.url
        if (!isAllowedHolodoriHost(currentUrl)) {
            Toast.makeText(this, "仅允许在 holodori.best 页面提取面板方案", Toast.LENGTH_LONG).show()
            binding.txtBoardWebStatus.text = "当前域名不在允许范围：${currentUrl.orEmpty()}"
            return
        }
        if (!extractPending.compareAndSet(false, true)) {
            return
        }
        binding.btnBoardExtract.isEnabled = false
        binding.txtBoardWebStatus.text = "正在自动展开并提取面板方案，请稍候…"
        pollAttempts = 0

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val extractorJs = bridge.getBoardExtractorJs()
                withContext(Dispatchers.Main) {
                    if (isFinishing || isDestroyed) return@withContext
                    binding.webBoard.evaluateJavascript("window.__HOLO_BOARD_JSON = null;", null)
                    binding.webBoard.evaluateJavascript(extractorJs, null)
                    mainHandler.removeCallbacks(pollRunnable)
                    mainHandler.postDelayed(pollRunnable, POLL_INTERVAL_MS)
                }
            } catch (t: Throwable) {
                extractPending.set(false)
                withContext(Dispatchers.Main) {
                    binding.btnBoardExtract.isEnabled = true
                    val err = "读取提取脚本失败：${t.message}"
                    binding.txtBoardWebStatus.text = err
                    Toast.makeText(this@BoardWebViewActivity, err, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun handleExtractedJson(rawJson: String) {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val resStr = bridge.saveBoardPlanJson(rawJson)
                val obj = JSONObject(resStr)
                withContext(Dispatchers.Main) {
                    if (obj.optBoolean("ok", false)) {
                        val mc = obj.optInt("member_count", 0)
                        val resets = obj.optInt("total_resets", 0)
                        val unlocks = obj.optInt("total_unlocks", 0)
                        val cards = obj.optInt("total_connect_cards", 0)
                        val okMsg = "已提取并保存面板方案：$mc 名成员（重置 $resets / 解锁 $unlocks / 连结卡 $cards）"
                        bridge.recordLog("INFO", okMsg)
                        Toast.makeText(this@BoardWebViewActivity, okMsg, Toast.LENGTH_LONG).show()
                        setResult(Activity.RESULT_OK)
                        finish()
                    } else {
                        binding.btnBoardExtract.isEnabled = true
                        val err = obj.optString("error", "保存面板方案失败")
                        binding.txtBoardWebStatus.text = "保存失败：$err"
                        bridge.recordLog("WARNING", "保存面板方案失败：$err")
                        Toast.makeText(this@BoardWebViewActivity, err, Toast.LENGTH_LONG).show()
                    }
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    binding.btnBoardExtract.isEnabled = true
                    val err = "解析保存异常：${t.message}"
                    binding.txtBoardWebStatus.text = err
                    Toast.makeText(this@BoardWebViewActivity, err, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    override fun onDestroy() {
        extractPending.set(false)
        mainHandler.removeCallbacks(pollRunnable)
        try {
            binding.webBoard.removeJavascriptInterface(JS_BRIDGE_NAME)
            binding.webBoard.destroy()
        } catch (_: Throwable) {
        }
        super.onDestroy()
    }
}
