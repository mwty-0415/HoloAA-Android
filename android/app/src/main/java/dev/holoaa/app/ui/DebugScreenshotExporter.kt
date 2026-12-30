package dev.holoaa.app.ui

import android.content.ContentValues
import android.content.Context
import android.os.Environment
import android.provider.MediaStore
import java.io.File

/**
 * 调试截图相册导出工具（Android 11+ / minSdk 30 MediaStore API，无需额外存储权限）。
 *
 * 将外部调试目录中的 `.png` 截图批量导出至系统相册 `Pictures/HoloAA_Debug`，
 * 按文件名自动去重跳过已导出的截图。
 */
object DebugScreenshotExporter {

    private const val ALBUM_SUBDIR = "HoloAA_Debug"
    val ALBUM_DISPLAY_PATH: String = "${Environment.DIRECTORY_PICTURES}/$ALBUM_SUBDIR"

    data class ExportResult(
        val exported: Int,
        val skipped: Int,
        val failed: Int,
        val total: Int,
        val albumPath: String = ALBUM_DISPLAY_PATH,
    )

    fun exportDirectoryToGallery(context: Context, debugDir: File): ExportResult {
        if (!debugDir.isDirectory) {
            return ExportResult(exported = 0, skipped = 0, failed = 0, total = 0)
        }
        val pngFiles = debugDir.listFiles()
            ?.filter { it.isFile && it.name.lowercase().endsWith(".png") }
            ?.sortedBy { it.lastModified() }
            .orEmpty()
        if (pngFiles.isEmpty()) {
            return ExportResult(exported = 0, skipped = 0, failed = 0, total = 0)
        }

        val resolver = context.contentResolver
        val existingNames = queryExistingDisplayNames(context)
        val relativePath = "$ALBUM_DISPLAY_PATH/"

        var exported = 0
        var skipped = 0
        var failed = 0

        for (file in pngFiles) {
            val name = file.name
            if (name in existingNames) {
                skipped++
                continue
            }
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, relativePath)
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = try {
                resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            } catch (_: Throwable) {
                null
            }
            if (uri == null) {
                failed++
                continue
            }
            var writeOk = false
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    file.inputStream().use { inp ->
                        inp.copyTo(out)
                    }
                    out.flush()
                    writeOk = true
                }
            } catch (_: Throwable) {
                writeOk = false
            }

            if (writeOk) {
                try {
                    val done = ContentValues().apply {
                        put(MediaStore.Images.Media.IS_PENDING, 0)
                    }
                    resolver.update(uri, done, null, null)
                    existingNames.add(name)
                    exported++
                } catch (_: Throwable) {
                    failed++
                }
            } else {
                try {
                    resolver.delete(uri, null, null)
                } catch (_: Throwable) {
                }
                failed++
            }
        }

        return ExportResult(
            exported = exported,
            skipped = skipped,
            failed = failed,
            total = pngFiles.size,
        )
    }

    private fun queryExistingDisplayNames(context: Context): HashSet<String> {
        val names = HashSet<String>()
        val projection = arrayOf(MediaStore.Images.Media.DISPLAY_NAME)
        val selection = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ?"
        val selectionArgs = arrayOf("$ALBUM_DISPLAY_PATH%")
        try {
            context.contentResolver.query(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                projection,
                selection,
                selectionArgs,
                null,
            )?.use { cursor ->
                val idx = cursor.getColumnIndex(MediaStore.Images.Media.DISPLAY_NAME)
                if (idx >= 0) {
                    while (cursor.moveToNext()) {
                        val n = cursor.getString(idx)
                        if (!n.isNullOrBlank()) {
                            names.add(n)
                        }
                    }
                }
            }
        } catch (_: Throwable) {
        }
        return names
    }
}
