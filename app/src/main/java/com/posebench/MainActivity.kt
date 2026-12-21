package com.posebench

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {

    private val worker = Executors.newSingleThreadExecutor()
    private val dlWorker = Executors.newSingleThreadExecutor()
    private val videoRunning = AtomicBoolean(false)
    private val cameraActive = AtomicBoolean(false)

    private var currentSpec = PoseModelSpec.RTMPOSE_S_GPU
    private var liteRtBackend = LiteRtBackend.GPU_FP32
    private var useOrtNnapi = false
    private var useFrontCamera = true
    @Volatile
    private var engine: PoseEngine? = null
    private var cameraProvider: ProcessCameraProvider? = null

    private lateinit var statusText: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var btnDownload: Button
    private lateinit var btnAccel: Button
    private lateinit var btnCamera: Button
    private lateinit var btnFlip: Button
    private lateinit var btnSampleVideo: Button
    private lateinit var btnPickVideo: Button
    private lateinit var btnBench: Button
    private lateinit var overlayView: PoseOverlayView

    private var lastFrameTs = 0L
    private var smoothFps = 0f
    private var cachedVideoKey: String = ""
    private val cachedVideoFrames = ArrayList<Bitmap>(48)

    private val camPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else setStatus("Camera permission denied")
    }

    private val pickVideoLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        val uri = res.data?.data ?: return@registerForActivityResult
        startVideoBenchmark(uri = uri, file = null, label = "Gallery Video")
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(14, 16, 22))
            setPadding(24, 48, 24, 24)
        }

        val title = TextView(this).apply {
            text = "PoseBench Mobile"
            textSize = 20f
            setTextColor(Color.WHITE)
            setTypeface(null, android.graphics.Typeface.BOLD)
        }
        root.addView(title)

        // Model selector + Accelerator button row
        val row1 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 12, 0, 8)
        }
        val spinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                PoseModelSpec.entries.map { it.displayName }
            )
            setBackgroundColor(Color.rgb(30, 34, 46))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    val chosen = PoseModelSpec.entries[pos]
                    if (chosen != currentSpec) {
                        stopAllStreams()
                        currentSpec = chosen
                        refreshModelButtons()
                        tryAutoLoadIfCached()
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) {}
            }
        }
        row1.addView(spinner, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(row1)

        // Download + Backend row
        val row2 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 4, 0, 8)
        }
        btnDownload = makeButton("Download Model", Color.rgb(37, 99, 235)).apply {
            setOnClickListener { downloadAndLoadCurrentModel() }
        }
        btnAccel = makeButton("LiteRT: GPU FP32", Color.rgb(55, 65, 81)).apply {
            setOnClickListener {
                stopAllStreams()
                if (currentSpec.isLiteRt) {
                    val all = LiteRtBackend.entries
                    liteRtBackend = all[(liteRtBackend.ordinal + 1) % all.size]
                } else {
                    useOrtNnapi = !useOrtNnapi
                }
                refreshModelButtons()
                tryAutoLoadIfCached()
            }
        }
        row2.addView(btnDownload, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.3f).apply { rightMargin = 8 })
        row2.addView(btnAccel, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(row2)

        statusText = TextView(this).apply {
            text = "Tap Download Model (~66 MB) to begin."
            textSize = 13f
            setTextColor(Color.rgb(200, 214, 235))
            setPadding(4, 4, 4, 6)
        }
        root.addView(statusText)

        progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        root.addView(progressBar, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 18))

        // Main live canvas
        overlayView = PoseOverlayView(this)
        root.addView(overlayView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f).apply {
            topMargin = 8
            bottomMargin = 10
        })

        // Controls row 1: Live Camera + Flip
        val cRow1 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        btnCamera = makeButton("Live Camera", Color.rgb(16, 145, 95)).apply {
            setOnClickListener {
                if (cameraActive.get()) {
                    stopAllStreams()
                } else {
                    if (engine == null) {
                        setStatus("Download & load a model first.")
                        return@setOnClickListener
                    }
                    if (ContextCompat.checkSelfPermission(this@MainActivity, Manifest.permission.CAMERA)
                        == PackageManager.PERMISSION_GRANTED
                    ) startCamera()
                    else camPermLauncher.launch(Manifest.permission.CAMERA)
                }
            }
        }
        btnFlip = makeButton("Flip Cam", Color.rgb(55, 65, 81)).apply {
            setOnClickListener {
                useFrontCamera = !useFrontCamera
                if (cameraActive.get()) startCamera()
            }
        }
        cRow1.addView(btnCamera, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.5f).apply { rightMargin = 8 })
        cRow1.addView(btnFlip, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(cRow1)

        // Controls row 2: Sample Video + Pick Gallery Video + 50x Bench
        val cRow2 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 8, 0, 0)
        }
        btnSampleVideo = makeButton("Sample Video", Color.rgb(124, 58, 237)).apply {
            setOnClickListener { runBuiltInSampleVideo() }
        }
        btnPickVideo = makeButton("Pick Video", Color.rgb(180, 83, 9)).apply {
            setOnClickListener {
                if (engine == null) {
                    setStatus("Download & load a model first.")
                    return@setOnClickListener
                }
                val i = Intent(Intent.ACTION_GET_CONTENT).apply { type = "video/*" }
                pickVideoLauncher.launch(i)
            }
        }
        btnBench = makeButton("50x Bench", Color.rgb(220, 38, 38)).apply {
            setOnClickListener { runSyntheticBenchmark() }
        }
        cRow2.addView(btnSampleVideo, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { rightMargin = 6 })
        cRow2.addView(btnPickVideo, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { rightMargin = 6 })
        cRow2.addView(btnBench, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(cRow2)

        setContentView(root)
        refreshModelButtons()
        tryAutoLoadIfCached()
    }

    private fun makeButton(label: String, bgColor: Int): Button = Button(this).apply {
        text = label
        isAllCaps = false
        textSize = 13f
        setTextColor(Color.WHITE)
        setBackgroundColor(bgColor)
        setPadding(12, 18, 12, 18)
    }

    private fun modelFile(spec: PoseModelSpec): File = File(filesDir, spec.fileName)

    private fun refreshModelButtons() {
        val exists = modelFile(currentSpec).exists()
        btnDownload.text = if (exists) "Reload (${currentSpec.approxSizeMb} MB cached)"
        else "Download (${currentSpec.approxSizeMb} MB)"
        btnAccel.text = if (currentSpec.isLiteRt) {
            liteRtBackend.shortLabel
        } else {
            if (useOrtNnapi) "ORT: NNAPI" else "ORT: CPU 4T"
        }
    }

    private fun setStatus(msg: String) {
        runOnUiThread { statusText.text = msg }
    }

    private fun tryAutoLoadIfCached() {
        val f = modelFile(currentSpec)
        if (f.exists()) loadModelFromFile(f)
        else {
            worker.execute {
                engine?.close()
                engine = null
            }
            setStatus("Model not downloaded yet. Tap Download (${currentSpec.approxSizeMb} MB).")
        }
    }

    private fun downloadAndLoadCurrentModel() {
        stopAllStreams()
        val spec = currentSpec
        val dest = modelFile(spec)
        if (dest.exists() && dest.length() > 1_000_000L) {
            loadModelFromFile(dest)
            return
        }
        runOnUiThread {
            progressBar.visibility = View.VISIBLE
            progressBar.progress = 0
            btnDownload.isEnabled = false
        }
        setStatus("Downloading ${spec.fileName} from Hugging Face...")
        dlWorker.execute {
            try {
                SampleMedia.downloadWithProgress(spec.downloadUrl, dest) { dl, total ->
                    val pct = if (total > 0) ((dl * 100) / total).toInt().coerceIn(0, 100) else 0
                    val dlMb = dl / (1024f * 1024f)
                    val totMb = if (total > 0) total / (1024f * 1024f) else spec.approxSizeMb.toFloat()
                    runOnUiThread {
                        progressBar.progress = pct
                        statusText.text = String.format("Downloading %s: %.1f / %.1f MB (%d%%)", spec.fileName, dlMb, totMb, pct)
                    }
                }
                runOnUiThread {
                    progressBar.visibility = View.GONE
                    btnDownload.isEnabled = true
                    refreshModelButtons()
                }
                loadModelFromFile(dest)
            } catch (e: Throwable) {
                runOnUiThread {
                    progressBar.visibility = View.GONE
                    btnDownload.isEnabled = true
                    statusText.text = "Download failed: ${e.message}"
                }
            }
        }
    }

    private fun loadModelFromFile(file: File) {
        val spec = currentSpec
        val ltBackend = liteRtBackend
        val ortNnapi = useOrtNnapi
        val label = if (spec.isLiteRt) ltBackend.shortLabel else (if (ortNnapi) "ORT NNAPI" else "ORT CPU 4T")
        setStatus("Compiling ${spec.fileName} on $label...")
        worker.execute {
            try {
                engine?.close()
                engine = null
                val t0 = System.nanoTime()
                val created: PoseEngine = if (spec.isLiteRt) {
                    RtmwEngine(file, kpts = spec.numKeypoints, backend = ltBackend)
                } else {
                    InstantHmrEngine(file, useNnapi = ortNnapi)
                }
                val loadMs = (System.nanoTime() - t0) / 1_000_000
                engine = created
                setStatus("Ready ✓  Loaded in ${loadMs} ms  ·  ${created.backendLabel}")
            } catch (e: Throwable) {
                setStatus("Load failed (${e.javaClass.simpleName}): ${e.message}. Try switching Backend.")
            }
        }
    }

    private fun stopAllStreams() {
        videoRunning.set(false)
        cameraActive.set(false)
        runOnUiThread {
            cameraProvider?.unbindAll()
            btnCamera.text = "Live Camera"
            btnSampleVideo.text = "Sample Video"
        }
    }

    private fun startCamera() {
        stopAllStreams()
        cameraActive.set(true)
        lastFrameTs = 0L
        smoothFps = 0f
        runOnUiThread { btnCamera.text = "Stop Camera" }

        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider
            provider.unbindAll()

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(worker) { proxy ->
                processCameraFrame(proxy)
            }

            val selector = if (useFrontCamera) CameraSelector.DEFAULT_FRONT_CAMERA
            else CameraSelector.DEFAULT_BACK_CAMERA

            try {
                provider.bindToLifecycle(this, selector, analysis)
                setStatus("Live Camera running (${if (useFrontCamera) "Front Selfie" else "Rear"})")
            } catch (e: Throwable) {
                setStatus("Camera error: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processCameraFrame(proxy: ImageProxy) {
        try {
            val eng = engine ?: return
            if (!cameraActive.get()) return
            val raw = proxy.toBitmap()
            val rot = proxy.imageInfo.rotationDegrees.toFloat()
            val m = Matrix().apply {
                if (rot != 0f) postRotate(rot)
                if (useFrontCamera) postScale(-1f, 1f)
            }
            val upright = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, false)
            if (upright !== raw) raw.recycle()

            val crop = centerCrop(upright, eng.inputW, eng.inputH)
            if (crop !== upright) upright.recycle()

            val res = eng.infer(crop)
            val now = System.nanoTime()
            if (lastFrameTs > 0L) {
                val instFps = 1_000_000_000f / maxOf(now - lastFrameTs, 1L)
                smoothFps = if (smoothFps == 0f) instFps else (smoothFps * 0.8f + instFps * 0.2f)
            }
            lastFrameTs = now

            overlayView.update(crop, res, smoothFps, if (useFrontCamera) "Front Cam" else "Rear Cam")
        } catch (e: Throwable) {
            setStatus("Inference error: ${e.message}")
        } finally {
            proxy.close()
        }
    }

    private fun runBuiltInSampleVideo() {
        if (videoRunning.get()) {
            stopAllStreams()
            return
        }
        if (engine == null) {
            setStatus("Download & load a model first.")
            return
        }
        val videoFile = File(filesDir, SampleMedia.VIDEO_FILENAME)
        if (videoFile.exists() && videoFile.length() > 100_000L) {
            startVideoBenchmark(uri = null, file = videoFile, label = "Sample Video")
            return
        }
        runOnUiThread {
            progressBar.visibility = View.VISIBLE
            progressBar.progress = 0
        }
        setStatus("Downloading sample person video...")
        dlWorker.execute {
            try {
                SampleMedia.downloadWithProgress(SampleMedia.VIDEO_URL, videoFile) { dl, total ->
                    val pct = if (total > 0) ((dl * 100) / total).toInt().coerceIn(0, 100) else 0
                    runOnUiThread { progressBar.progress = pct }
                }
                runOnUiThread { progressBar.visibility = View.GONE }
                startVideoBenchmark(uri = null, file = videoFile, label = "Sample Video")
            } catch (e: Throwable) {
                runOnUiThread { progressBar.visibility = View.GONE }
                setStatus("Sample video download failed: ${e.message}")
            }
        }
    }

    private fun startVideoBenchmark(uri: Uri?, file: File?, label: String) {
        stopAllStreams()
        videoRunning.set(true)
        lastFrameTs = 0L
        smoothFps = 0f
        runOnUiThread { btnSampleVideo.text = "Stop Video" }

        worker.execute {
            val retriever = MediaMetadataRetriever()
            try {
                val engInit = engine ?: return@execute
                val srcId = file?.absolutePath ?: uri?.toString() ?: return@execute
                val cacheKey = "$srcId|${engInit.inputW}x${engInit.inputH}"

                if (cachedVideoKey != cacheKey || cachedVideoFrames.isEmpty()) {
                    cachedVideoFrames.forEach { if (!it.isRecycled) it.recycle() }
                    cachedVideoFrames.clear()
                    if (file != null) retriever.setDataSource(file.absolutePath)
                    else if (uri != null) retriever.setDataSource(this, uri)

                    val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                        ?.toLongOrNull() ?: 6_000L
                    val maxSampleMs = minOf(durMs, 6_000L)
                    val numFrames = 45
                    val stepUs = (maxSampleMs * 1000L) / numFrames
                    setStatus("Pre-decoding $numFrames frames from $label (cached for fast switching)...")

                    for (i in 0 until numFrames) {
                        if (!videoRunning.get()) break
                        val raw = retriever.getFrameAtTime(i * stepUs, MediaMetadataRetriever.OPTION_CLOSEST)
                        if (raw != null) {
                            val crop = centerCrop(raw, engInit.inputW, engInit.inputH)
                            if (crop !== raw) raw.recycle()
                            cachedVideoFrames.add(crop)
                        }
                    }
                    try { retriever.release() } catch (_: Throwable) {}
                    if (cachedVideoFrames.size == numFrames) cachedVideoKey = cacheKey
                }

                if (cachedVideoFrames.isEmpty()) {
                    setStatus("Could not decode frames from $label")
                    return@execute
                }

                setStatus("Looping ${cachedVideoFrames.size} cached frames at TRUE model FPS...")
                var idx = 0
                while (videoRunning.get()) {
                    val eng = engine ?: break
                    val crop = cachedVideoFrames[idx]
                    val res = eng.infer(crop)
                    val now = System.nanoTime()
                    if (lastFrameTs > 0L) {
                        val instFps = 1_000_000_000f / maxOf(now - lastFrameTs, 1L)
                        smoothFps = if (smoothFps == 0f) instFps else (smoothFps * 0.8f + instFps * 0.2f)
                    }
                    lastFrameTs = now
                    overlayView.update(crop, res, smoothFps, label)
                    idx = (idx + 1) % cachedVideoFrames.size
                }
            } catch (e: Throwable) {
                setStatus("Video test error: ${e.message}")
            } finally {
                try { retriever.release() } catch (_: Throwable) {}
                runOnUiThread { btnSampleVideo.text = "Sample Video" }
            }
        }
    }

    private fun runSyntheticBenchmark() {
        stopAllStreams()
        val eng = engine
        if (eng == null) {
            setStatus("Download & load a model first.")
            return
        }
        setStatus("Running 10 warmup + 50 timed inferences...")
        worker.execute {
            try {
                val dummy = Bitmap.createBitmap(eng.inputW, eng.inputH, Bitmap.Config.ARGB_8888)
                dummy.eraseColor(Color.rgb(120, 130, 140))
                repeat(10) { eng.infer(dummy) }
                val times = FloatArray(50)
                var lastRes: PoseResult? = null
                for (i in 0 until 50) {
                    val r = eng.infer(dummy)
                    times[i] = r.inferMs
                    lastRes = r
                }
                times.sort()
                val p50 = times[25]
                val mean = times.average().toFloat()
                val min = times.first()
                val max = times.last()
                val fps = 1000f / maxOf(p50, 0.01f)
                val summary = String.format(
                    "50-Run Bench (%s): p50=%.1fms | mean=%.1fms | min=%.1f | max=%.1f | ~%.1f FPS [%s]",
                    eng.backendLabel, p50, mean, min, max, fps, Build.MODEL
                )
                setStatus(summary)
                overlayView.update(dummy, lastRes, fps, "50x Bench")
            } catch (e: Throwable) {
                setStatus("Benchmark failed: ${e.message}")
            }
        }
    }

    private fun centerCrop(src: Bitmap, targetW: Int, targetH: Int): Bitmap {
        val targetAr = targetW.toFloat() / targetH
        val w = src.width
        val h = src.height
        val cropped = if (w.toFloat() / h > targetAr) {
            val nw = (h * targetAr).toInt().coerceAtLeast(1)
            Bitmap.createBitmap(src, (w - nw) / 2, 0, nw, h)
        } else {
            val nh = (w / targetAr).toInt().coerceAtLeast(1)
            Bitmap.createBitmap(src, 0, (h - nh) / 2, w, nh)
        }
        val scaled = Bitmap.createScaledBitmap(cropped, targetW, targetH, true)
        if (cropped !== src && cropped !== scaled) cropped.recycle()
        return scaled
    }

    override fun onDestroy() {
        stopAllStreams()
        worker.execute { engine?.close() }
        worker.shutdown()
        dlWorker.shutdown()
        super.onDestroy()
    }
}
