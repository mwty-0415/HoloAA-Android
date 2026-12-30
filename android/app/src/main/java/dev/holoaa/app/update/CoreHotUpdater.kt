package dev.holoaa.app.update

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.zip.ZipInputStream

/**
 * 独立 Android APK 核心热更新器（M2-C）：
 * - 仅允许官方白名单 URL 下载（<= 2MB、15s 超时、重定向终点校验 HTTPS + github.com / *.githubusercontent.com）；
 * - 下载后校验整包 SHA-256、解压路径防穿越、manifest.json 全量 files_sha256 后原子替换 core_override/；
 * - 启动前写入 `.booting` 哨兵并在 init_runtime() 成功后清除；若上次热更核心启动崩溃，下次自动回滚内置核心。
 */
object CoreHotUpdater {
    private const val TAG = "HoloAACoreHotUpdater"

    const val APK_API_VERSION = 1
    const val MAX_BUNDLE_BYTES = 2 * 1024 * 1024
    private const val MAX_META_BYTES = 256 * 1024
    private const val MAX_UNZIPPED_BYTES = 16 * 1024 * 1024
    private const val CONNECT_TIMEOUT_MS = 15_000
    private const val READ_TIMEOUT_MS = 15_000
    private const val MAX_REDIRECTS = 5

    const val ALLOWED_URL_PREFIX =
        "https://github.com/mwty-0415/HoloAA-Android/releases/download/core-latest/"
    const val CORE_LATEST_JSON_URL = "${ALLOWED_URL_PREFIX}core-latest.json"

    const val OVERRIDE_DIR_NAME = "core_override"
    private const val STAGING_DIR_NAME = "core_override_staging"
    private const val BACKUP_DIR_NAME = "core_override_backup"
    private const val DOWNLOAD_TMP_NAME = "core_override_download.tmp"
    const val LOCAL_META_NAME = "local_meta.json"
    const val BOOTING_SENTINEL = ".booting"

    private val HEX_SHA256_REGEX = Regex("^[0-9a-f]{64}$")

    data class RemoteCoreMeta(
        val version: String,
        val minApkApiVersion: Int,
        val fileCount: Int,
        val sizeBytes: Long,
        val bundleName: String,
        val bundleSha256: String,
        val gitCommit: String,
        val builtAtUtc: String,
        val downloadUrl: String,
    )

    data class LocalCoreInfo(
        val isOverrideActive: Boolean,
        val version: String,
        val gitCommit: String,
        val bundleSha256: String,
    )

    data class UpdateCheckResult(
        val hasUpdate: Boolean,
        val compatible: Boolean,
        val remote: RemoteCoreMeta?,
        val local: LocalCoreInfo,
        val message: String,
    )

    fun getCurrentApkVersionCode(context: Context): Long {
        return try {
            @Suppress("DEPRECATION")
            context.packageManager.getPackageInfo(context.packageName, 0).longVersionCode
        } catch (_: Throwable) {
            0L
        }
    }

    fun isAllowedInitialUrl(url: String): Boolean = url.startsWith(ALLOWED_URL_PREFIX)

    fun isAllowedRedirectUrl(url: String): Boolean {
        val uri = try {
            URI(url)
        } catch (_: Throwable) {
            return false
        }
        val scheme = uri.scheme?.lowercase(Locale.US) ?: return false
        val host = uri.host?.lowercase(Locale.US) ?: return false
        if (scheme != "https") return false
        return host == "github.com" || host.endsWith(".githubusercontent.com")
    }

    fun getLocalCoreInfo(context: Context): LocalCoreInfo {
        val overrideDir = File(context.filesDir, OVERRIDE_DIR_NAME)
        val manifestFile = File(overrideDir, "manifest.json")
        if (!overrideDir.isDirectory || !manifestFile.isFile) {
            return LocalCoreInfo(false, "", "", "")
        }
        val metaFile = File(overrideDir, LOCAL_META_NAME)
        if (metaFile.isFile) {
            try {
                val obj = JSONObject(metaFile.readText(Charsets.UTF_8))
                return LocalCoreInfo(
                    isOverrideActive = true,
                    version = obj.optString("version", ""),
                    gitCommit = obj.optString("git_commit", ""),
                    bundleSha256 = obj.optString("bundle_sha256", "").lowercase(Locale.US),
                )
            } catch (_: Throwable) {
            }
        }
        val ver = try {
            JSONObject(manifestFile.readText(Charsets.UTF_8)).optString("version", "")
        } catch (_: Throwable) {
            ""
        }
        return LocalCoreInfo(true, ver, "", "")
    }

    fun checkUpdate(context: Context): UpdateCheckResult {
        val local = getLocalCoreInfo(context)
        val rawBytes = downloadBytesStrict(CORE_LATEST_JSON_URL, MAX_META_BYTES)
        val obj = JSONObject(String(rawBytes, Charsets.UTF_8))
        val meta = RemoteCoreMeta(
            version = obj.optString("version", "").trim(),
            minApkApiVersion = obj.optInt("min_apk_api_version", 1),
            fileCount = obj.optInt("file_count", 0),
            sizeBytes = obj.optLong("size_bytes", 0L),
            bundleName = obj.optString("bundle_name", "holoaa-core-bundle.zip").trim(),
            bundleSha256 = obj.optString("bundle_sha256", "").trim().lowercase(Locale.US),
            gitCommit = obj.optString("git_commit", "").trim(),
            builtAtUtc = obj.optString("built_at_utc", "").trim(),
            downloadUrl = obj.optString("download_url", "").trim(),
        )
        if (!HEX_SHA256_REGEX.matches(meta.bundleSha256)) {
            throw IllegalStateException("远端 core-latest.json 缺少有效的 bundle_sha256")
        }
        if (!isAllowedInitialUrl(meta.downloadUrl)) {
            throw SecurityException("拒绝非官方白名单热更下载地址：${meta.downloadUrl}")
        }
        if (meta.sizeBytes > MAX_BUNDLE_BYTES.toLong()) {
            throw IllegalStateException("远端热更包体积超过 2MB 上限：${meta.sizeBytes} bytes")
        }
        if (meta.minApkApiVersion > APK_API_VERSION) {
            return UpdateCheckResult(
                hasUpdate = false,
                compatible = false,
                remote = meta,
                local = local,
                message = "新核心需要 APK API v${meta.minApkApiVersion}（当前 v$APK_API_VERSION），请升级完整 APK",
            )
        }
        val sameSha = local.isOverrideActive &&
            local.bundleSha256.isNotBlank() &&
            local.bundleSha256.equals(meta.bundleSha256, ignoreCase = true)
        return if (sameSha) {
            UpdateCheckResult(
                hasUpdate = false,
                compatible = true,
                remote = meta,
                local = local,
                message = "当前已是最新热更核心 (${meta.gitCommit.ifBlank { meta.version }})",
            )
        } else {
            val sizeKb = String.format(Locale.US, "%.1f KiB", meta.sizeBytes / 1024.0)
            UpdateCheckResult(
                hasUpdate = true,
                compatible = true,
                remote = meta,
                local = local,
                message = "发现新核心 ${meta.gitCommit.ifBlank { meta.version }} ($sizeKb)",
            )
        }
    }

    fun downloadAndInstall(
        context: Context,
        meta: RemoteCoreMeta,
        onProgress: ((Int) -> Unit)? = null,
    ): LocalCoreInfo {
        if (meta.minApkApiVersion > APK_API_VERSION) {
            throw IllegalStateException("热更包要求 APK API v${meta.minApkApiVersion}，当前仅支持 v$APK_API_VERSION")
        }
        if (!HEX_SHA256_REGEX.matches(meta.bundleSha256.lowercase(Locale.US))) {
            throw IllegalArgumentException("无效的 bundle_sha256")
        }
        if (!isAllowedInitialUrl(meta.downloadUrl)) {
            throw SecurityException("拒绝非白名单热更地址：${meta.downloadUrl}")
        }

        val filesDir = context.filesDir
        val tmpZip = File(filesDir, DOWNLOAD_TMP_NAME)
        val stagingDir = File(filesDir, STAGING_DIR_NAME)
        val overrideDir = File(filesDir, OVERRIDE_DIR_NAME)
        val backupDir = File(filesDir, BACKUP_DIR_NAME)

        deleteRecursivelySafe(tmpZip)
        deleteRecursivelySafe(stagingDir)

        try {
            // 1. 下载到临时文件并流式校验体积上限与整包 SHA-256
            val actualSha = downloadFileStrict(meta.downloadUrl, tmpZip, meta.sizeBytes, onProgress)
            if (!actualSha.equals(meta.bundleSha256, ignoreCase = true)) {
                throw SecurityException("热更包 SHA-256 校验失败（期望 ${meta.bundleSha256}，实得 $actualSha）")
            }

            // 2. 安全解压到 staging（严格防路径穿越 + 防 zip bomb）
            if (!stagingDir.mkdirs()) {
                throw IllegalStateException("无法创建热更暂存目录：${stagingDir.absolutePath}")
            }
            extractZipSafely(tmpZip, stagingDir)

            // 3. 校验 staging 内 manifest.json 与全量 files_sha256
            validateOverrideDir(stagingDir)

            // 4. 写入 local_meta.json（记录当前 APK versionCode，覆盖安装新版 APK 时自动失效旧热更）
            val localMetaObj = JSONObject().apply {
                put("version", meta.version)
                put("min_apk_api_version", meta.minApkApiVersion)
                put("bundle_sha256", actualSha.lowercase(Locale.US))
                put("git_commit", meta.gitCommit)
                put("built_at_utc", meta.builtAtUtc)
                put("installed_at_ms", System.currentTimeMillis())
                put("apk_version_code", getCurrentApkVersionCode(context))
            }
            File(stagingDir, LOCAL_META_NAME).writeText(localMetaObj.toString(2), Charsets.UTF_8)

            // 5. 原子切换 core_override（保留备份，失败自动回滚旧目录）
            deleteRecursivelySafe(backupDir)
            var movedOldToBackup = false
            if (overrideDir.exists()) {
                if (!overrideDir.renameTo(backupDir)) {
                    throw IllegalStateException("无法备份旧热更目录")
                }
                movedOldToBackup = true
            }
            if (!stagingDir.renameTo(overrideDir)) {
                if (movedOldToBackup && backupDir.exists()) {
                    backupDir.renameTo(overrideDir)
                }
                throw IllegalStateException("原子替换 core_override 失败")
            }
            deleteRecursivelySafe(backupDir)

            onProgress?.invoke(100)
            return LocalCoreInfo(
                isOverrideActive = true,
                version = meta.version,
                gitCommit = meta.gitCommit,
                bundleSha256 = actualSha.lowercase(Locale.US),
            )
        } finally {
            deleteRecursivelySafe(tmpZip)
            deleteRecursivelySafe(stagingDir)
        }
    }

    fun rollbackToBuiltin(context: Context): Boolean {
        val filesDir = context.filesDir
        val overrideDir = File(filesDir, OVERRIDE_DIR_NAME)
        val stagingDir = File(filesDir, STAGING_DIR_NAME)
        val backupDir = File(filesDir, BACKUP_DIR_NAME)
        val tmpZip = File(filesDir, DOWNLOAD_TMP_NAME)
        val hadOverride = overrideDir.exists()
        deleteRecursivelySafe(File(overrideDir, BOOTING_SENTINEL))
        deleteRecursivelySafe(overrideDir)
        deleteRecursivelySafe(stagingDir)
        deleteRecursivelySafe(backupDir)
        deleteRecursivelySafe(tmpZip)
        return hadOverride
    }

    /**
     * 在 Chaquopy 首次 `import holodreams_auto` 前调用：
     * 1) 若存在遗留 `.booting` 哨兵（上次启动热更核心崩溃），自动删除 `core_override/` 回退内置核心；
     * 2) 校验 `manifest.json`（API 版本、路径防穿越、全量 `files_sha256`）；
     * 3) 校验通过后写入 `.booting` 哨兵并返回 `core_override` 绝对路径。
     */
    fun prepareOverrideForPythonBoot(
        context: Context,
        onWarn: ((String) -> Unit)? = null,
    ): String? {
        val overrideDir = File(context.filesDir, OVERRIDE_DIR_NAME)
        if (!overrideDir.isDirectory) return null

        val sentinel = File(overrideDir, BOOTING_SENTINEL)
        if (sentinel.exists()) {
            Log.w(TAG, "检测到遗留热更启动哨兵 .booting，自动回滚至内置核心")
            rollbackToBuiltin(context)
            onWarn?.invoke("检测到上次热更核心启动崩溃，已自动回滚至内置核心")
            return null
        }

        val currentApkVersionCode = getCurrentApkVersionCode(context)
        val savedApkVersionCode = try {
            val metaFile = File(overrideDir, LOCAL_META_NAME)
            if (metaFile.isFile) {
                JSONObject(metaFile.readText(Charsets.UTF_8)).optLong("apk_version_code", 0L)
            } else {
                0L
            }
        } catch (_: Throwable) {
            0L
        }
        if (currentApkVersionCode > 0L && currentApkVersionCode > savedApkVersionCode) {
            Log.i(
                TAG,
                "检测到 APK 已升级（versionCode=$currentApkVersionCode > saved=$savedApkVersionCode），清除旧版热更覆盖层",
            )
            rollbackToBuiltin(context)
            onWarn?.invoke("检测到 APK 已升级（versionCode=$currentApkVersionCode），已自动清除旧版热更覆盖层并启用新版内置核心")
            return null
        }

        return try {
            validateOverrideDir(overrideDir)
            sentinel.writeText(System.currentTimeMillis().toString(), Charsets.UTF_8)
            overrideDir.absolutePath
        } catch (t: Throwable) {
            Log.w(TAG, "热更核心完整性校验失败，已自动回滚：${t.message}")
            rollbackToBuiltin(context)
            onWarn?.invoke("热更核心校验失败已回滚内置核心：${t.message}")
            null
        }
    }

    fun markPythonBootSucceeded(context: Context) {
        val sentinel = File(File(context.filesDir, OVERRIDE_DIR_NAME), BOOTING_SENTINEL)
        if (sentinel.exists()) {
            sentinel.delete()
        }
    }

    private fun openAllowedConnection(initialUrl: String): HttpURLConnection {
        if (!isAllowedInitialUrl(initialUrl)) {
            throw SecurityException("URL 不在官方热更白名单内：$initialUrl")
        }
        var currentUrl = initialUrl
        for (hop in 0..MAX_REDIRECTS) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                requestMethod = "GET"
                setRequestProperty("User-Agent", "HoloAA-Android-HotUpdater/1.0")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IllegalStateException("重定向缺少 Location 头（HTTP $code）")
                }
                val resolved = URI(currentUrl).resolve(loc).toString()
                if (!isAllowedRedirectUrl(resolved)) {
                    throw SecurityException("拒绝非白名单重定向终点：$resolved")
                }
                currentUrl = resolved
                continue
            }
            if (code != HttpURLConnection.HTTP_OK) {
                conn.disconnect()
                throw IllegalStateException("热更服务返回异常状态码：HTTP $code")
            }
            return conn
        }
        throw IllegalStateException("热更下载重定向次数超过上限 ($MAX_REDIRECTS)")
    }

    private fun downloadBytesStrict(url: String, maxBytes: Int): ByteArray {
        val conn = openAllowedConnection(url)
        return try {
            val out = ByteArrayOutputStream()
            val buf = ByteArray(8192)
            var total = 0
            conn.inputStream.use { input ->
                while (true) {
                    val n = input.read(buf)
                    if (n < 0) break
                    total += n
                    if (total > maxBytes) {
                        throw IllegalStateException("响应体超过允许大小上限 ($maxBytes bytes)")
                    }
                    out.write(buf, 0, n)
                }
            }
            out.toByteArray()
        } finally {
            conn.disconnect()
        }
    }

    private fun downloadFileStrict(
        url: String,
        target: File,
        expectedSize: Long,
        onProgress: ((Int) -> Unit)?,
    ): String {
        val conn = openAllowedConnection(url)
        return try {
            val contentLen = conn.contentLengthLong.takeIf { it > 0L } ?: expectedSize
            if (contentLen > MAX_BUNDLE_BYTES.toLong()) {
                throw IllegalStateException("热更包体积超过 2MB 上限 ($contentLen bytes)")
            }
            val digest = MessageDigest.getInstance("SHA-256")
            val buf = ByteArray(16384)
            var total = 0L
            var lastPct = -1
            conn.inputStream.use { input ->
                FileOutputStream(target).use { out ->
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        total += n
                        if (total > MAX_BUNDLE_BYTES.toLong()) {
                            throw IllegalStateException("热更包下载超过 2MB 上限")
                        }
                        out.write(buf, 0, n)
                        digest.update(buf, 0, n)
                        if (onProgress != null && contentLen > 0L) {
                            val pct = ((total * 95L) / contentLen).toInt().coerceIn(0, 95)
                            if (pct != lastPct) {
                                lastPct = pct
                                onProgress(pct)
                            }
                        }
                    }
                    out.flush()
                    out.fd.sync()
                }
            }
            digest.digest().joinToString("") { "%02x".format(it) }
        } finally {
            conn.disconnect()
        }
    }

    private fun extractZipSafely(zipFile: File, stagingDir: File) {
        val stagingCanonical = stagingDir.canonicalPath
        val prefix = stagingCanonical + File.separator
        var totalUnzipped = 0L
        val buf = ByteArray(16384)

        ZipInputStream(FileInputStream(zipFile)).use { zis ->
            while (true) {
                val entry = zis.nextEntry ?: break
                val name = entry.name
                if (name.isBlank() || name.startsWith("/") || name.startsWith("\\") || name.contains("..")) {
                    throw SecurityException("拒绝非法 Zip 路径：$name")
                }
                val dest = File(stagingDir, name).canonicalFile
                if (!dest.path.startsWith(prefix)) {
                    throw SecurityException("检测到 Zip 路径穿越：$name")
                }
                if (entry.isDirectory) {
                    dest.mkdirs()
                } else {
                    dest.parentFile?.mkdirs()
                    FileOutputStream(dest).use { out ->
                        while (true) {
                            val n = zis.read(buf)
                            if (n < 0) break
                            totalUnzipped += n
                            if (totalUnzipped > MAX_UNZIPPED_BYTES.toLong()) {
                                throw SecurityException("热更包解压体积超过安全上限")
                            }
                            out.write(buf, 0, n)
                        }
                        out.flush()
                    }
                }
                zis.closeEntry()
            }
        }
    }

    private fun validateOverrideDir(overrideDir: File) {
        val rootCanonical = overrideDir.canonicalPath
        val prefix = rootCanonical + File.separator
        val manifestFile = File(overrideDir, "manifest.json")
        if (!manifestFile.isFile) {
            throw IllegalStateException("缺少 manifest.json")
        }
        val pkgInit = File(overrideDir, "holodreams_auto/__init__.py")
        if (!pkgInit.isFile) {
            throw IllegalStateException("缺少 holodreams_auto/__init__.py")
        }
        val manifest = JSONObject(manifestFile.readText(Charsets.UTF_8))
        val minApi = manifest.optInt("min_apk_api_version", 1)
        if (minApi > APK_API_VERSION) {
            throw IllegalStateException("核心包要求 APK API v$minApi > 当前 v$APK_API_VERSION")
        }
        val filesSha = manifest.optJSONObject("files_sha256")
            ?: throw IllegalStateException("manifest.json 缺少 files_sha256")
        if (filesSha.length() == 0) {
            throw IllegalStateException("manifest.json 中 files_sha256 为空")
        }
        val keys = filesSha.keys()
        while (keys.hasNext()) {
            val relPath = keys.next()
            val expected = filesSha.optString(relPath, "").trim().lowercase(Locale.US)
            if (!HEX_SHA256_REGEX.matches(expected)) {
                throw SecurityException("manifest.json 中哈希格式非法：$relPath")
            }
            val candidate = File(overrideDir, relPath).canonicalFile
            if (!candidate.path.startsWith(prefix)) {
                throw SecurityException("manifest.json 路径穿越拦截：$relPath")
            }
            if (!candidate.isFile) {
                throw IllegalStateException("热更包缺少文件：$relPath")
            }
            val actual = sha256File(candidate)
            if (actual != expected) {
                throw SecurityException("热更文件哈希不匹配：$relPath")
            }
        }
    }

    private fun sha256File(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(16384)
        FileInputStream(file).use { input ->
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                digest.update(buf, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun deleteRecursivelySafe(target: File) {
        if (!target.exists()) return
        try {
            target.deleteRecursively()
        } catch (_: Throwable) {
        }
    }
}
