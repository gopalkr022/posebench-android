package com.posebench

import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class PoseModelSpec(
    val displayName: String,
    val fileName: String,
    val downloadUrl: String,
    val approxSizeMb: Int,
    val inputW: Int,
    val inputH: Int,
    val isLiteRt: Boolean,
    val defaultBackend: String
) {
    RTMW_M_GPU(
        displayName = "RTMW-m Whole-Body (LiteRT, 133 kpts)",
        fileName = "rtmw_fp16.tflite",
        downloadUrl = "https://huggingface.co/litert-community/RTMW-m-WholeBody-LiteRT/resolve/main/rtmw_fp16.tflite",
        approxSizeMb = 66,
        inputW = 192,
        inputH = 256,
        isLiteRt = true,
        defaultBackend = "GPU"
    ),
    INSTANTHMR_NANO(
        displayName = "InstantHMR Nano 3D (ONNX, 70 kpts + MHR)",
        fileName = "instanthmr-nano.onnx",
        downloadUrl = "https://huggingface.co/momolesang/InstantHMR/resolve/main/instanthmr-nano.onnx",
        approxSizeMb = 41,
        inputW = 288,
        inputH = 288,
        isLiteRt = false,
        defaultBackend = "CPU"
    )
}

object SampleMedia {
    const val VIDEO_FILENAME = "sample_person_motion.mp4"
    const val VIDEO_URL =
        "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/one-by-one-person-detection.mp4"

    fun downloadWithProgress(
        urlStr: String,
        dest: File,
        onProgress: (downloadedBytes: Long, totalBytes: Long) -> Unit
    ) {
        val tmp = File(dest.parentFile, "${dest.name}.part")
        var currentUrl = urlStr
        var redirects = 0
        var conn: HttpURLConnection
        while (true) {
            conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 60_000
                setRequestProperty("User-Agent", "PoseBenchMobile/1.0")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                    ?: error("Redirect $code without Location")
                conn.disconnect()
                currentUrl = URL(URL(currentUrl), loc).toString()
                if (++redirects > 10) error("Too many redirects")
            } else if (code in 200..299) {
                break
            } else {
                val msg = conn.responseMessage
                conn.disconnect()
                error("HTTP $code $msg")
            }
        }

        val total = conn.contentLengthLong
        var downloaded = 0L
        var lastEmit = 0L
        conn.inputStream.use { input ->
            FileOutputStream(tmp).use { out ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    out.write(buf, 0, n)
                    downloaded += n
                    val now = System.currentTimeMillis()
                    if (now - lastEmit > 120) {
                        lastEmit = now
                        onProgress(downloaded, total)
                    }
                }
            }
        }
        conn.disconnect()
        onProgress(downloaded, if (total > 0) total else downloaded)
        if (dest.exists()) dest.delete()
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true)
            tmp.delete()
        }
    }
}
