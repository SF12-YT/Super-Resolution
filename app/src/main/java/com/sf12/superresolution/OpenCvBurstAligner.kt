package com.sf12.superresolution

import org.opencv.android.OpenCVLoader
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.DMatch
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.core.MatOfKeyPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.TermCriteria
import org.opencv.core.Size
import org.opencv.features2d.BFMatcher
import org.opencv.features2d.ORB
import org.opencv.video.DISOpticalFlow
import org.opencv.video.Video
import org.opencv.imgproc.Imgproc
import kotlin.math.*

/**
 * Burst registration in preview space:
 * ORB/RANSAC similarity initialisation -> coarse-to-fine ECC refinement ->
 * DIS residual flow with forward/backward and photometric confidence.
 *
 * The resulting field maps reference coordinates to coordinates in the
 * original source frame. Local flow is measured after global warping and
 * composed through the global transform at sampling time.
 */
internal object OpenCvBurstAligner {
    data class Result(
        val dx: Float,
        val dy: Float,
        val score: Float,
        val rotationDegrees: Float,
        val scale: Float,
        val inliers: Int,
        val field: SrMotionField
    )

    private data class FeatureSeed(val matrix: FloatArray, val inliers: Int)

    @Volatile private var initialized = false

    @Synchronized
    private fun ensureOpenCv() {
        if (!initialized) {
            check(OpenCVLoader.initLocal()) { "OpenCV could not be initialised on this device." }
            initialized = true
        }
    }

    fun estimate(
        reference: FloatArray,
        source: FloatArray,
        width: Int,
        height: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        denseFlow: Boolean = true
    ): Result {
        require(reference.size == width * height && source.size == width * height)
        ensureOpenCv()

        val referenceBytes = ByteArray(reference.size) {
            reference[it].roundToInt().coerceIn(0, 255).toByte()
        }
        val sourceBytes = ByteArray(source.size) {
            source[it].roundToInt().coerceIn(0, 255).toByte()
        }
        val referenceMat = Mat(height, width, CvType.CV_8UC1)
        val sourceMat = Mat(height, width, CvType.CV_8UC1)
        referenceMat.put(0, 0, referenceBytes)
        sourceMat.put(0, 0, sourceBytes)

        try {
            // The existing pyramid translation estimate is a safe initialiser
            // when ORB has too few reliable correspondences.
            val translationFallback = HierarchicalTileAligner.estimate(
                reference, source, width, height, sourceWidth, sourceHeight
            )
            val fallbackMatrix = floatArrayOf(
                1f, 0f, translationFallback.dx,
                0f, 1f, translationFallback.dy
            )

            val seed = estimateFeatureTransform(referenceMat, sourceMat)
            var matrix = seed?.matrix ?: fallbackMatrix
            var inliers = seed?.inliers ?: 0
            if (!isPlausible(matrix, width, height)) {
                matrix = fallbackMatrix
                inliers = 0
            }

            matrix = refineEccPyramid(referenceMat, sourceMat, matrix, width, height)
            if (!isPlausible(matrix, width, height)) matrix = fallbackMatrix

            val warp = Mat(2, 3, CvType.CV_32F)
            val aligned = Mat()
            val forward = Mat()
            val backward = Mat()
            val flowX: FloatArray
            val flowY: FloatArray
            val confidence: FloatArray
            var score = 0f

            try {
                warp.put(0, 0, matrix)
                // matrix maps reference -> source, so inverse-map sampling
                // creates a source image registered into reference coordinates.
                Imgproc.warpAffine(
                    sourceMat, aligned, warp, Size(width.toDouble(), height.toDouble()),
                    Imgproc.INTER_LINEAR or Imgproc.WARP_INVERSE_MAP,
                    Core.BORDER_CONSTANT, org.opencv.core.Scalar(0.0)
                )
                score = runCatching { Video.computeECC(referenceMat, aligned).toFloat() }
                    .getOrDefault(0f).takeIf { it.isFinite() } ?: 0f

                if (denseFlow) {
                    val flow = calculateDenseFlow(referenceMat, aligned, forward, backward)
                    val grid = buildResidualGrid(
                        referenceBytes, aligned, flow.first, flow.second,
                        matrix, width, height
                    )
                    flowX = grid.first
                    flowY = grid.second
                    confidence = grid.third
                } else {
                    val columns = max(2, min(FLOW_GRID_MAX_COLUMNS, (width - 1) / FLOW_GRID_STEP + 1))
                    val rows = max(2, min(FLOW_GRID_MAX_ROWS, (height - 1) / FLOW_GRID_STEP + 1))
                    flowX = FloatArray(columns * rows)
                    flowY = FloatArray(columns * rows)
                    confidence = FloatArray(columns * rows) { 1f }
                }
            } finally {
                warp.release()
                aligned.release()
                forward.release()
                backward.release()
            }

            val columns = max(2, min(FLOW_GRID_MAX_COLUMNS, (width - 1) / FLOW_GRID_STEP + 1))
            val rows = max(2, min(FLOW_GRID_MAX_ROWS, (height - 1) / FLOW_GRID_STEP + 1))
            val spacingX = (width - 1f) / (columns - 1)
            val spacingY = (height - 1f) / (rows - 1)
            val field = SrMotionField(
                sourceWidth = sourceWidth,
                sourceHeight = sourceHeight,
                previewWidth = width,
                previewHeight = height,
                originX = 0f,
                originY = 0f,
                spacingX = spacingX,
                spacingY = spacingY,
                columns = columns,
                rows = rows,
                dxPreview = flowX,
                dyPreview = flowY,
                confidenceValues = confidence,
                m00 = matrix[0],
                m01 = matrix[1],
                m02 = matrix[2],
                m10 = matrix[3],
                m11 = matrix[4],
                m12 = matrix[5]
            )

            val a = matrix[0]
            val b = matrix[3]
            val scale = sqrt(a * a + b * b)
            val rotation = atan2(b, a) * (180f / Math.PI.toFloat())
            val centerX = (width - 1f) * 0.5f
            val centerY = (height - 1f) * 0.5f
            val centerSourceX = matrix[0] * centerX + matrix[1] * centerY + matrix[2]
            val centerSourceY = matrix[3] * centerX + matrix[4] * centerY + matrix[5]
            val dx = (centerSourceX - centerX) * sourceWidth / width.toFloat()
            val dy = (centerSourceY - centerY) * sourceHeight / height.toFloat()

            return Result(dx, dy, score.coerceIn(-1f, 1f), rotation, scale, inliers, field)
        } finally {
            referenceMat.release()
            sourceMat.release()
        }
    }

    private fun estimateFeatureTransform(reference: Mat, source: Mat): FeatureSeed? {
        val orb = ORB.create(1800)
        val keypointsReference = MatOfKeyPoint()
        val keypointsSource = MatOfKeyPoint()
        val descriptorsReference = Mat()
        val descriptorsSource = Mat()
        val emptyMask = Mat()
        val matcher = BFMatcher.create(Core.NORM_HAMMING, false)
        val rows = ArrayList<MatOfDMatch>()
        val from = MatOfPoint2f()
        val to = MatOfPoint2f()
        val inlierMask = Mat()
        var estimated = Mat()

        try {
            orb.detectAndCompute(reference, emptyMask, keypointsReference, descriptorsReference)
            orb.detectAndCompute(source, emptyMask, keypointsSource, descriptorsSource)
            if (descriptorsReference.empty() || descriptorsSource.empty()) return null

            matcher.knnMatch(descriptorsReference, descriptorsSource, rows, 2)
            val good = ArrayList<DMatch>()
            for (row in rows) {
                val pair = row.toArray()
                if (pair.size >= 2 && pair[0].distance < pair[1].distance * 0.78f) {
                    good += pair[0]
                }
            }
            if (good.size < 8) return null

            val referencePoints = keypointsReference.toArray()
            val sourcePoints = keypointsSource.toArray()
            val fromPoints = ArrayList<Point>(good.size)
            val toPoints = ArrayList<Point>(good.size)
            for (match in good) {
                fromPoints += referencePoints[match.queryIdx].pt
                toPoints += sourcePoints[match.trainIdx].pt
            }
            from.fromList(fromPoints)
            to.fromList(toPoints)

            estimated = Calib3d.estimateAffinePartial2D(
                from, to, inlierMask, Calib3d.RANSAC, 1.75, 2000, 0.995, 12
            )
            if (estimated.empty()) return null

            val values = DoubleArray(6)
            estimated.get(0, 0, values)
            val matrix = FloatArray(6) { values[it].toFloat() }
            val count = if (inlierMask.empty()) 0 else Core.countNonZero(inlierMask)
            if (count < 6 || !isPlausible(matrix, reference.cols(), reference.rows())) return null
            return FeatureSeed(projectSimilarity(matrix), count)
        } catch (_: Throwable) {
            return null
        } finally {
            orb.clear()
            matcher.clear()
            keypointsReference.release()
            keypointsSource.release()
            descriptorsReference.release()
            descriptorsSource.release()
            emptyMask.release()
            rows.forEach { it.release() }
            from.release()
            to.release()
            inlierMask.release()
            estimated.release()
        }
    }

    private fun refineEccPyramid(
        reference: Mat,
        source: Mat,
        initial: FloatArray,
        width: Int,
        height: Int
    ): FloatArray {
        val referencePyramid = ArrayList<Mat>()
        val sourcePyramid = ArrayList<Mat>()
        referencePyramid += reference
        sourcePyramid += source
        try {
            repeat(2) {
                val previousReference = referencePyramid.last()
                val previousSource = sourcePyramid.last()
                if (min(previousReference.cols(), previousReference.rows()) <= 80) return@repeat
                val nextReference = Mat()
                val nextSource = Mat()
                Imgproc.pyrDown(previousReference, nextReference)
                Imgproc.pyrDown(previousSource, nextSource)
                referencePyramid += nextReference
                sourcePyramid += nextSource
            }

            var matrix = initial.copyOf()
            // The coarsest pyramid image is downscaled relative to the
            // original preview, so scale translation before the first ECC step.
            repeat(referencePyramid.lastIndex) {
                matrix[2] *= 0.5f
                matrix[5] *= 0.5f
            }
            for (level in referencePyramid.lastIndex downTo 0) {
                if (level != referencePyramid.lastIndex) {
                    matrix[2] *= 2f
                    matrix[5] *= 2f
                }
                val warp = Mat(2, 3, CvType.CV_32F)
                val mask = Mat()
                try {
                    warp.put(0, 0, matrix)
                    Video.findTransformECC(
                        referencePyramid[level],
                        sourcePyramid[level],
                        warp,
                        Video.MOTION_AFFINE,
                        TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 60, 1e-5),
                        mask,
                        5
                    )
                    val candidate = FloatArray(6)
                    warp.get(0, 0, candidate)
                    val projected = projectSimilarity(candidate)
                    if (isPlausible(projected, width, height)) matrix = projected
                } catch (_: Throwable) {
                    // Keep the last valid transform; ECC can fail on low-texture
                    // or nearly uniform previews.
                } finally {
                    warp.release()
                    mask.release()
                }
            }
            return matrix
        } finally {
            for (index in 1 until referencePyramid.size) referencePyramid[index].release()
            for (index in 1 until sourcePyramid.size) sourcePyramid[index].release()
        }
    }

    private fun calculateDenseFlow(
        reference: Mat,
        alignedSource: Mat,
        forward: Mat,
        backward: Mat
    ): Pair<FloatArray, FloatArray> {
        val width = reference.cols()
        val height = reference.rows()
        val zero = FloatArray(width * height * 2)
        val engine = DISOpticalFlow.create(DISOpticalFlow.PRESET_MEDIUM)
        return try {
            engine.setUseMeanNormalization(true)
            engine.setUseSpatialPropagation(true)
            engine.setFinestScale(0)
            engine.calc(reference, alignedSource, forward)
            engine.calc(alignedSource, reference, backward)
            val forwardValues = FloatArray(width * height * 2)
            val backwardValues = FloatArray(width * height * 2)
            forward.get(0, 0, forwardValues)
            backward.get(0, 0, backwardValues)
            Pair(forwardValues, backwardValues)
        } catch (_: Throwable) {
            Pair(zero, zero.copyOf())
        } finally {
            engine.clear()
        }
    }

    private fun buildResidualGrid(
        referenceBytes: ByteArray,
        alignedSource: Mat,
        forward: FloatArray,
        backward: FloatArray,
        matrix: FloatArray,
        width: Int,
        height: Int
    ): Triple<FloatArray, FloatArray, FloatArray> {
        val columns = max(2, min(FLOW_GRID_MAX_COLUMNS, (width - 1) / FLOW_GRID_STEP + 1))
        val rows = max(2, min(FLOW_GRID_MAX_ROWS, (height - 1) / FLOW_GRID_STEP + 1))
        val dx = FloatArray(columns * rows)
        val dy = FloatArray(columns * rows)
        val confidence = FloatArray(columns * rows)
        val alignedBytes = ByteArray(width * height)
        alignedSource.get(0, 0, alignedBytes)
        for (gy in 0 until rows) {
            val y = gy * (height - 1f) / (rows - 1)
            for (gx in 0 until columns) {
                val x = gx * (width - 1f) / (columns - 1)
                val index = gy * columns + gx
                // Sample the dense flow continuously at each motion-grid node.
                // Rounding here quantised sub-pixel motion before it reached the
                // full-resolution sampler and could leave visible double edges.
                val sampledForward = sampleFlow(forward, width, height, x, y)
                val fx = sampledForward.first
                val fy = sampledForward.second
                dx[index] = fx
                dy[index] = fy

                val qx = x + fx
                val qy = y + fy
                val sourceX = matrix[0] * qx + matrix[1] * qy + matrix[2]
                val sourceY = matrix[3] * qx + matrix[4] * qy + matrix[5]
                if (qx !in 1f..(width - 2f) || qy !in 1f..(height - 2f) ||
                    sourceX !in 1f..(width - 2f) || sourceY !in 1f..(height - 2f)) {
                    confidence[index] = 0f
                    continue
                }

                val reverse = sampleFlow(backward, width, height, qx, qy)
                val fbError = hypot(fx + reverse.first, fy + reverse.second)
                val warpedLuma = sampleByte(alignedBytes, width, height, qx, qy)
                val referenceLuma = sampleByte(referenceBytes, width, height, x, y)
                val photometricError = abs(warpedLuma - referenceLuma)
                val fbConfidence = exp(-0.5f * (fbError / 1.5f) * (fbError / 1.5f))
                val photoConfidence = exp(-0.5f * (photometricError / 26f) * (photometricError / 26f))
                var value = fbConfidence * photoConfidence
                if (hypot(fx, fy) > 10f) value *= 0.25f
                confidence[index] = value.coerceIn(0f, 1f)
            }
        }
        return Triple(dx, dy, confidence)
    }

    private fun sampleFlow(values: FloatArray, width: Int, height: Int, x: Float, y: Float): Pair<Float, Float> {
        val sx = x.coerceIn(0f, (width - 1).toFloat())
        val sy = y.coerceIn(0f, (height - 1).toFloat())
        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val fx = sx - x0
        val fy = sy - y0
        fun channel(c: Int): Float {
            val a = values[(y0 * width + x0) * 2 + c] * (1f - fx) +
                values[(y0 * width + x1) * 2 + c] * fx
            val b = values[(y1 * width + x0) * 2 + c] * (1f - fx) +
                values[(y1 * width + x1) * 2 + c] * fx
            return a * (1f - fy) + b * fy
        }
        return Pair(channel(0), channel(1))
    }

    private fun sampleByte(values: ByteArray, width: Int, height: Int, x: Float, y: Float): Float {
        val sx = x.coerceIn(0f, (width - 1).toFloat())
        val sy = y.coerceIn(0f, (height - 1).toFloat())
        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val fx = sx - x0
        val fy = sy - y0
        fun value(px: Int, py: Int) = values[py * width + px].toInt() and 255
        val top = value(x0, y0) * (1f - fx) + value(x1, y0) * fx
        val bottom = value(x0, y1) * (1f - fx) + value(x1, y1) * fx
        return top * (1f - fy) + bottom * fy
    }

    private fun projectSimilarity(values: FloatArray): FloatArray {
        val a = (values[0] + values[4]) * 0.5f
        val b = (values[3] - values[1]) * 0.5f
        return floatArrayOf(a, -b, values[2], b, a, values[5])
    }

    private fun isPlausible(matrix: FloatArray, width: Int, height: Int): Boolean {
        if (matrix.size < 6 || matrix.any { !it.isFinite() }) return false
        val scale = hypot(matrix[0], matrix[3])
        val rotation = abs(atan2(matrix[3], matrix[0]))
        return scale in 0.82f..1.18f &&
            rotation <= Math.toRadians(25.0).toFloat() &&
            abs(matrix[2]) <= width * 0.35f &&
            abs(matrix[5]) <= height * 0.35f
    }

    private const val FLOW_GRID_STEP = 4
    // The 2× alignment-preview experiment needs twice the local sampling density.
    // At the original 512 px preview size these limits retain the existing 128 × 96 grid.
    private const val FLOW_GRID_MAX_COLUMNS = 256
    private const val FLOW_GRID_MAX_ROWS = 192
}
