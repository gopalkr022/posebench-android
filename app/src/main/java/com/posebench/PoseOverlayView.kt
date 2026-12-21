package com.posebench

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Build
import android.view.View

class PoseOverlayView(ctx: Context) : View(ctx) {

    private var frame: Bitmap? = null
    private var result: PoseResult? = null
    private var liveFps: Float = 0f
    private var sourceLabel: String = "Idle"

    private val bgPaint = Paint().apply { color = Color.rgb(18, 20, 26) }
    private val hudBgPaint = Paint().apply { color = Color.argb(190, 12, 14, 20) }
    private val hudTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 32f
        isFakeBoldText = true
    }
    private val hudSubPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(160, 225, 255)
        textSize = 26f
    }

    private val bonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 229, 255)
        strokeWidth = 5f
    }
    private val leftHandPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(76, 255, 136)
        strokeWidth = 3f
    }
    private val rightHandPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 224, 71)
        strokeWidth = 3f
    }
    private val footPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 82, 200)
        strokeWidth = 4f
    }
    private val facePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(210, 240, 244, 255)
    }

    // COCO-WholeBody 17 body edges
    private val cocoBodyEdges = arrayOf(
        5 to 7, 7 to 9, 6 to 8, 8 to 10,
        11 to 13, 13 to 15, 12 to 14, 14 to 16,
        5 to 6, 11 to 12, 5 to 11, 6 to 12,
        0 to 5, 0 to 6
    )

    // 21-point hand edges (relative to hand start index 91 or 112)
    private val handEdges = arrayOf(
        0 to 1, 1 to 2, 2 to 3, 3 to 4,
        0 to 5, 5 to 6, 6 to 7, 7 to 8,
        0 to 9, 9 to 10, 10 to 11, 11 to 12,
        0 to 13, 13 to 14, 14 to 15, 15 to 16,
        0 to 17, 17 to 18, 18 to 19, 19 to 20
    )

    fun update(bm: Bitmap?, res: PoseResult?, fps: Float, source: String) {
        frame = bm
        result = res
        liveFps = fps
        sourceLabel = source
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), bgPaint)

        val bm = frame
        val res = result
        if (bm != null && !bm.isRecycled) {
            val scale = minOf(width.toFloat() / bm.width, height.toFloat() / bm.height)
            val dw = bm.width * scale
            val dh = bm.height * scale
            val left = (width - dw) * 0.5f
            val top = (height - dh) * 0.5f
            val dst = RectF(left, top, left + dw, top + dh)
            canvas.drawBitmap(bm, null, dst, null)

            if (res != null && res.keypoints.isNotEmpty()) {
                val kps = res.keypoints
                fun px(i: Int) = left + kps[i].x * dw
                fun py(i: Int) = top + kps[i].y * dh

                if (res.isRtmw133 && kps.size >= 133) {
                    val th = 0.35f
                    for ((a, b) in cocoBodyEdges) {
                        if (kps[a].score > th && kps[b].score > th) {
                            canvas.drawLine(px(a), py(a), px(b), py(b), bonePaint)
                        }
                    }
                    // Left hand: 91..111
                    for ((a, b) in handEdges) {
                        val ia = 91 + a; val ib = 91 + b
                        if (kps[ia].score > th && kps[ib].score > th) {
                            canvas.drawLine(px(ia), py(ia), px(ib), py(ib), leftHandPaint)
                        }
                    }
                    // Right hand: 112..132
                    for ((a, b) in handEdges) {
                        val ia = 112 + a; val ib = 112 + b
                        if (kps[ia].score > th && kps[ib].score > th) {
                            canvas.drawLine(px(ia), py(ia), px(ib), py(ib), rightHandPaint)
                        }
                    }
                    for (i in kps.indices) {
                        if (kps[i].score <= th) continue
                        val (p, r) = when {
                            i < 17 -> bonePaint to 6f
                            i < 23 -> footPaint to 6.5f
                            i < 91 -> facePaint to 2.5f
                            i < 112 -> leftHandPaint to 3.5f
                            else -> rightHandPaint to 3.5f
                        }
                        canvas.drawCircle(px(i), py(i), r, p)
                    }
                } else if (kps.size == 17) {
                    // RTMPose-s 17 COCO body keypoints
                    val th = 0.35f
                    for ((a, b) in cocoBodyEdges) {
                        if (kps[a].score > th && kps[b].score > th) {
                            canvas.drawLine(px(a), py(a), px(b), py(b), bonePaint)
                        }
                    }
                    for (i in kps.indices) {
                        if (kps[i].score <= th) continue
                        canvas.drawCircle(px(i), py(i), 7f, bonePaint)
                    }
                } else {
                    // InstantHMR 70 MHR keypoints
                    for (i in kps.indices) {
                        val p = when {
                            i < 17 -> bonePaint
                            i < 23 -> footPaint
                            i < 46 -> leftHandPaint
                            else -> rightHandPaint
                        }
                        canvas.drawCircle(px(i), py(i), 5f, p)
                    }
                }
            }
        } else {
            val hint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(140, 150, 170)
                textSize = 34f
                textAlign = Paint.Align.CENTER
            }
            canvas.drawText(
                "Download a model, then tap Camera / Video / Bench",
                width * 0.5f,
                height * 0.5f,
                hint
            )
        }

        // Top HUD card
        val hudRect = RectF(16f, 16f, width - 16f, 158f)
        canvas.drawRoundRect(hudRect, 18f, 18f, hudBgPaint)
        if (res != null) {
            val totalMs = res.preprocessMs + res.inferMs
            val line1 = String.format(
                "Infer: %.1f ms  |  Pre: %.1f ms  |  FPS: %.1f",
                res.inferMs, res.preprocessMs, if (liveFps > 0f) liveFps else (1000f / maxOf(totalMs, 0.1f))
            )
            val th = if (res.isRtmw133 || res.keypoints.size == 17) 0.35f else 0.28f
            val vis = res.keypoints.count { it.score > th }
            val maxSc = res.keypoints.maxOfOrNull { it.score } ?: 0f
            val line2 = String.format("%s · %d/%d kpts (max=%.2f)", res.backendLabel, vis, res.keypoints.size, maxSc)
            val line3 = "$sourceLabel  ·  ${Build.MODEL} (${Build.HARDWARE})"
            canvas.drawText(line1, 34f, 60f, hudTextPaint)
            canvas.drawText(line2, 34f, 102f, hudSubPaint)
            canvas.drawText(line3, 34f, 140f, hudSubPaint)
        } else {
            canvas.drawText("PoseBench Mobile  ·  ${Build.MODEL}", 34f, 64f, hudTextPaint)
            canvas.drawText("Source: $sourceLabel  ·  SoC: ${Build.HARDWARE}", 34f, 112f, hudSubPaint)
        }
    }
}
