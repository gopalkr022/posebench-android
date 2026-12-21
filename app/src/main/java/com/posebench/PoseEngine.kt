package com.posebench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer

data class Keypoint(val x: Float, val y: Float, val score: Float)

data class PoseResult(
    val keypoints: List<Keypoint>,
    val isRtmw133: Boolean,
    val preprocessMs: Float,
    val inferMs: Float,
    val backendLabel: String,
    val extraInfo: String = ""
)

interface PoseEngine : Closeable {
    val inputW: Int
    val inputH: Int
    val backendLabel: String
    fun infer(crop: Bitmap): PoseResult
}

enum class LiteRtBackend(val shortLabel: String, val hudLabel: String) {
    GPU_FP32("LiteRT: GPU FP32", "LiteRT GPU (FP32)"),
    GPU_FP16_ACC32("LiteRT: GPU FP16+A32", "LiteRT GPU (FP16+A32)"),
    GPU_FP16("LiteRT: GPU FP16", "LiteRT GPU (FP16)"),
    CPU_4T("LiteRT: CPU 4T", "LiteRT CPU (4T)")
}

/**
 * RTMPose-s (17 COCO body keypoints) & RTMW-m Whole-Body (133 COCO-WholeBody keypoints)
 * on LiteRT CompiledModel GPU (FP32 / FP16+A32 / FP16) or CPU (4T).
 * Input: [1, 3, 256, 192] NCHW, ImageNet 0-255 normalized.
 * Output: simcc_x [1, K, 384], simcc_y [1, K, 512].
 */
class RtmwEngine(modelFile: File, private val kpts: Int, backend: LiteRtBackend) : PoseEngine {
    override val inputW = 192
    override val inputH = 256
    private val split = 2
    private val mean = floatArrayOf(123.675f, 116.28f, 103.53f)
    private val std = floatArrayOf(58.395f, 57.12f, 57.375f)

    override val backendLabel: String = backend.hudLabel
    private val model: CompiledModel

    init {
        val options = when (backend) {
            LiteRtBackend.GPU_FP32 -> CompiledModel.Options(Accelerator.GPU).apply {
                gpuOptions = CompiledModel.GpuOptions(
                    precision = CompiledModel.GpuOptions.Precision.FP32
                )
            }
            LiteRtBackend.GPU_FP16_ACC32 -> CompiledModel.Options(Accelerator.GPU).apply {
                gpuOptions = CompiledModel.GpuOptions(
                    precision = CompiledModel.GpuOptions.Precision.FP16_WITH_FP32_ACCUM
                )
            }
            LiteRtBackend.GPU_FP16 -> CompiledModel.Options(Accelerator.GPU).apply {
                gpuOptions = CompiledModel.GpuOptions(
                    precision = CompiledModel.GpuOptions.Precision.FP16
                )
            }
            LiteRtBackend.CPU_4T -> CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
            }
        }
        model = CompiledModel.create(modelFile.absolutePath, options, null)
    }

    private val inBuf = model.createInputBuffers()
    private val outBuf = model.createOutputBuffers()
    private val px = IntArray(inputW * inputH)
    private val chw = FloatArray(3 * inputW * inputH)

    override fun infer(crop: Bitmap): PoseResult {
        val t0 = System.nanoTime()
        val bm = if (crop.width == inputW && crop.height == inputH) crop
        else Bitmap.createScaledBitmap(crop, inputW, inputH, true)

        val hw = inputW * inputH
        bm.getPixels(px, 0, inputW, 0, 0, inputW, inputH)
        for (i in 0 until hw) {
            val p = px[i]
            val r = ((p shr 16) and 0xFF).toFloat()
            val g = ((p shr 8) and 0xFF).toFloat()
            val b = (p and 0xFF).toFloat()
            chw[i] = (r - mean[0]) / std[0]
            chw[hw + i] = (g - mean[1]) / std[1]
            chw[2 * hw + i] = (b - mean[2]) / std[2]
        }
        val t1 = System.nanoTime()

        inBuf[0].writeFloat(chw)
        model.run(inBuf, outBuf)
        val a = outBuf[0].readFloat()
        val b = outBuf[1].readFloat()
        val t2 = System.nanoTime()

        val xBins = inputW * split
        val yBins = inputH * split
        val sx: FloatArray
        val sy: FloatArray
        if (a.size == kpts * xBins) {
            sx = a; sy = b
        } else {
            sx = b; sy = a
        }

        val out = ArrayList<Keypoint>(kpts)
        for (k in 0 until kpts) {
            val (xi, xv) = argmax(sx, k * xBins, xBins)
            val (yi, yv) = argmax(sy, k * yBins, yBins)
            val nx = (xi / split.toFloat()) / inputW.toFloat()
            val ny = (yi / split.toFloat()) / inputH.toFloat()
            out.add(Keypoint(nx, ny, (xv + yv) * 0.5f))
        }

        if (bm !== crop) bm.recycle()
        return PoseResult(
            keypoints = out,
            isRtmw133 = (kpts == 133),
            preprocessMs = (t1 - t0) / 1_000_000f,
            inferMs = (t2 - t1) / 1_000_000f,
            backendLabel = backendLabel,
            extraInfo = if (kpts == 133) "133 Whole-Body" else "17 Body (Fast)"
        )
    }

    private fun argmax(a: FloatArray, off: Int, n: Int): Pair<Int, Float> {
        var bi = 0
        var bv = a[off]
        for (i in 1 until n) {
            val v = a[off + i]
            if (v > bv) {
                bv = v
                bi = i
            }
        }
        return bi to bv
    }

    override fun close() {
        inBuf.forEach { it.close() }
        outBuf.forEach { it.close() }
        model.close()
    }
}

/**
 * InstantHMR Nano 3D (SAM 3D Body distilled student, 20M params, MHR 204 pose params + 70 keypoints)
 * via ONNX Runtime Android (CPU 4-thread / NNAPI).
 */
class InstantHmrEngine(modelFile: File, useNnapi: Boolean) : PoseEngine {
    override val inputW = 288
    override val inputH = 288
    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std = floatArrayOf(0.229f, 0.224f, 0.225f)

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    override val backendLabel: String

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (useNnapi) {
                try {
                    addNnapi()
                } catch (_: Throwable) {
                }
            }
        }
        session = env.createSession(modelFile.absolutePath, opts)
        backendLabel = if (useNnapi) "ONNX Runtime (NNAPI)" else "ONNX Runtime (CPU 4T)"
    }

    private val px = IntArray(inputW * inputH)
    private val chw = FloatArray(3 * inputW * inputH)
    private val cliff = floatArrayOf(0f, 0f, 0.5f)

    override fun infer(crop: Bitmap): PoseResult {
        val t0 = System.nanoTime()
        val bm = if (crop.width == inputW && crop.height == inputH) crop
        else Bitmap.createScaledBitmap(crop, inputW, inputH, true)

        val hw = inputW * inputH
        bm.getPixels(px, 0, inputW, 0, 0, inputW, inputH)
        for (i in 0 until hw) {
            val p = px[i]
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            chw[i] = (r - mean[0]) / std[0]
            chw[hw + i] = (g - mean[1]) / std[1]
            chw[2 * hw + i] = (b - mean[2]) / std[2]
        }
        val t1 = System.nanoTime()

        val imgTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(chw),
            longArrayOf(1, 3, inputH.toLong(), inputW.toLong())
        )
        val cliffTensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(cliff),
            longArrayOf(1, 3)
        )

        val inputs = HashMap<String, OnnxTensor>()
        val inputNames = session.inputNames.toList()
        if (inputNames.contains("image")) inputs["image"] = imgTensor
        else if (inputNames.isNotEmpty()) inputs[inputNames[0]] = imgTensor
        if (inputNames.contains("cliff_cond")) inputs["cliff_cond"] = cliffTensor
        else if (inputNames.size > 1) inputs[inputNames[1]] = cliffTensor

        val res = session.run(inputs)
        val t2 = System.nanoTime()

        val outKpts = ArrayList<Keypoint>(70)
        var depthStr = "MHR 204p"

        try {
            val j2dOpt = res.get("joints_2d")
            if (j2dOpt.isPresent) {
                val raw = j2dOpt.get().value
                if (raw is Array<*>) {
                    @Suppress("UNCHECKED_CAST")
                    val batch0 = raw[0] as? Array<FloatArray>
                    if (batch0 != null) {
                        for (pt in batch0) {
                            if (pt.size >= 2) {
                                // InstantHMR outputs joints_2d in [-1, 1] over the crop
                                val nx = (pt[0] + 1f) * 0.5f
                                val ny = (pt[1] + 1f) * 0.5f
                                outKpts.add(Keypoint(nx, ny, 1.0f))
                            }
                        }
                    }
                }
            }
            val camOpt = res.get("cam_trans")
            if (camOpt.isPresent) {
                val rawCam = camOpt.get().value
                if (rawCam is Array<*>) {
                    val c0 = rawCam[0] as? FloatArray
                    if (c0 != null && c0.size >= 3) {
                        depthStr = String.format("3D Z=%.2fm · 204 MHR", c0[2])
                    }
                }
            }
        } finally {
            res.close()
            imgTensor.close()
            cliffTensor.close()
            if (bm !== crop) bm.recycle()
        }

        return PoseResult(
            keypoints = outKpts,
            isRtmw133 = false,
            preprocessMs = (t1 - t0) / 1_000_000f,
            inferMs = (t2 - t1) / 1_000_000f,
            backendLabel = backendLabel,
            extraInfo = depthStr
        )
    }

    override fun close() {
        session.close()
    }
}
