package com.sf12.superresolution

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal data class SrMotionSample(val dx: Float, val dy: Float, val confidence: Float)

internal class SrMotionField(
    internal val sourceWidth: Int,
    internal val sourceHeight: Int,
    private val previewWidth: Int,
    private val previewHeight: Int,
    private val originX: Float,
    private val originY: Float,
    private val spacingX: Float,
    private val spacingY: Float,
    private val columns: Int,
    private val rows: Int,
    dxPreview: FloatArray,
    dyPreview: FloatArray,
    confidenceValues: FloatArray,
    private val m00: Float = 1f,
    private val m01: Float = 0f,
    private val m02: Float = 0f,
    private val m10: Float = 0f,
    private val m11: Float = 1f,
    private val m12: Float = 0f
) {
    // Local residual flow is measured in the globally aligned preview image.
    private val residualX = dxPreview.copyOf()
    private val residualY = dyPreview.copyOf()
    private val confidence = confidenceValues.copyOf()

    val minDx: Float
    val maxDx: Float
    val minDy: Float
    val maxDy: Float
    val averageConfidence = if (confidence.isNotEmpty()) confidence.average().toFloat() else 0f

    init {
        require(columns > 0 && rows > 0)
        require(residualX.size == columns * rows && residualY.size == columns * rows)
        require(confidence.size == columns * rows)
        var lowX = Float.POSITIVE_INFINITY
        var highX = Float.NEGATIVE_INFINITY
        var lowY = Float.POSITIVE_INFINITY
        var highY = Float.NEGATIVE_INFINITY

        fun include(px: Float, py: Float) {
            val rx = localSample(residualX, px, py)
            val ry = localSample(residualY, px, py)
            val mappedX = m00 * (px + rx) + m01 * (py + ry) + m02
            val mappedY = m10 * (px + rx) + m11 * (py + ry) + m12
            val dx = (mappedX - px) * sourceWidth / previewWidth.toFloat()
            val dy = (mappedY - py) * sourceHeight / previewHeight.toFloat()
            lowX = min(lowX, dx)
            highX = max(highX, dx)
            lowY = min(lowY, dy)
            highY = max(highY, dy)
        }

        for (gy in 0 until rows) {
            for (gx in 0 until columns) {
                include(originX + gx * spacingX, originY + gy * spacingY)
            }
        }
        // Include image corners as affine displacement extrema can occur there.
        include(0f, 0f)
        include((previewWidth - 1f).coerceAtLeast(0f), 0f)
        include(0f, (previewHeight - 1f).coerceAtLeast(0f))
        include((previewWidth - 1f).coerceAtLeast(0f), (previewHeight - 1f).coerceAtLeast(0f))
        minDx = if (lowX.isFinite()) lowX else 0f
        maxDx = if (highX.isFinite()) highX else 0f
        minDy = if (lowY.isFinite()) lowY else 0f
        maxDy = if (highY.isFinite()) highY else 0f
    }

    fun sampleInto(referenceX: Float, referenceY: Float, destination: FloatArray) {
        require(destination.size >= 3)
        // Preview decoding uses BitmapFactory inSampleSize. Keep coordinate and
        // displacement conversion on the same width/height scale instead of
        // mixing endpoint ratios with pixel-count ratios.
        val previewX = referenceX * previewWidth / max(1f, sourceWidth.toFloat())
        val previewY = referenceY * previewHeight / max(1f, sourceHeight.toFloat())
        val localX = localSample(residualX, previewX, previewY)
        val localY = localSample(residualY, previewX, previewY)
        val alignedX = previewX + localX
        val alignedY = previewY + localY

        // Compose reference -> aligned preview flow -> original source frame.
        val mappedX = m00 * alignedX + m01 * alignedY + m02
        val mappedY = m10 * alignedX + m11 * alignedY + m12
        destination[0] = (mappedX - previewX) * sourceWidth / previewWidth.toFloat()
        destination[1] = (mappedY - previewY) * sourceHeight / previewHeight.toFloat()
        destination[2] = localSample(confidence, previewX, previewY).coerceIn(0f, 1f)
    }

    /**
     * Double-precision counterpart used by the reconstruction geometry path.
     *
     * Motion nodes remain stored as Float (the registration estimator's native
     * precision), but interpolation, affine composition and displacement-unit
     * conversion are evaluated in Double. The affine displacement is expanded
     * directly, avoiding Float mapped-coordinate minus reference-coordinate
     * cancellation.
     */
    fun sampleIntoDouble(referenceX: Double, referenceY: Double, destination: DoubleArray) {
        require(destination.size >= 3)
        val previewX = referenceX * previewWidth.toDouble() / max(1.0, sourceWidth.toDouble())
        val previewY = referenceY * previewHeight.toDouble() / max(1.0, sourceHeight.toDouble())
        val localX = localSampleDouble(residualX, previewX, previewY)
        val localY = localSampleDouble(residualY, previewX, previewY)

        val a00 = m00.toDouble()
        val a01 = m01.toDouble()
        val a02 = m02.toDouble()
        val a10 = m10.toDouble()
        val a11 = m11.toDouble()
        val a12 = m12.toDouble()

        // (M * (p + local) + t) - p, expanded in Double to avoid
        // subtracting two nearly equal Float coordinates.
        val displacementPreviewX =
            (a00 - 1.0) * previewX + a01 * previewY + a02 +
                a00 * localX + a01 * localY
        val displacementPreviewY =
            a10 * previewX + (a11 - 1.0) * previewY + a12 +
                a10 * localX + a11 * localY

        destination[0] = displacementPreviewX * sourceWidth.toDouble() / previewWidth.toDouble()
        destination[1] = displacementPreviewY * sourceHeight.toDouble() / previewHeight.toDouble()
        destination[2] = localSampleDouble(confidence, previewX, previewY).coerceIn(0.0, 1.0)
    }

    fun sample(referenceX: Float, referenceY: Float): SrMotionSample {
        val values = FloatArray(3)
        sampleInto(referenceX, referenceY, values)
        return SrMotionSample(values[0], values[1], values[2])
    }

    /**
     * Pack the fully composed reference-to-source displacement field for GPU
     * sampling. Each RGBA node stores source-pixel dx, dy and confidence.
     */
    fun toGpuGrid(): FloatArray {
        val packed = FloatArray(columns * rows * 4)
        val sample = FloatArray(3)
        for (gy in 0 until rows) {
            val previewY = if (rows > 1) gy * (previewHeight - 1f) / (rows - 1) else (previewHeight - 1f) * 0.5f
            val referenceY = previewY * sourceHeight / max(1f, previewHeight.toFloat())
            for (gx in 0 until columns) {
                val previewX = if (columns > 1) gx * (previewWidth - 1f) / (columns - 1) else (previewWidth - 1f) * 0.5f
                val referenceX = previewX * sourceWidth / max(1f, previewWidth.toFloat())
                sampleInto(referenceX, referenceY, sample)
                val index = (gy * columns + gx) * 4
                packed[index] = sample[0]
                packed[index + 1] = sample[1]
                packed[index + 2] = sample[2]
                packed[index + 3] = 0f
            }
        }
        return packed
    }

    internal val gpuGridColumns: Int get() = columns
    internal val gpuGridRows: Int get() = rows
    internal val gpuPreviewWidth: Int get() = previewWidth
    internal val gpuPreviewHeight: Int get() = previewHeight

    private fun localSampleDouble(values: FloatArray, previewX: Double, previewY: Double): Double {
        val gridX = if (columns > 1) {
            ((previewX - originX.toDouble()) / spacingX.toDouble()).coerceIn(0.0, (columns - 1).toDouble())
        } else 0.0
        val gridY = if (rows > 1) {
            ((previewY - originY.toDouble()) / spacingY.toDouble()).coerceIn(0.0, (rows - 1).toDouble())
        } else 0.0
        val x0 = floor(gridX).toInt()
        val y0 = floor(gridY).toInt()
        val x1 = min(x0 + 1, columns - 1)
        val y1 = min(y0 + 1, rows - 1)
        val fx = gridX - x0.toDouble()
        val fy = gridY - y0.toDouble()
        val top = values[y0 * columns + x0].toDouble() * (1.0 - fx) +
            values[y0 * columns + x1].toDouble() * fx
        val bottom = values[y1 * columns + x0].toDouble() * (1.0 - fx) +
            values[y1 * columns + x1].toDouble() * fx
        return top * (1.0 - fy) + bottom * fy
    }

    private fun localSample(values: FloatArray, previewX: Float, previewY: Float): Float {
        val gridX = if (columns > 1) {
            ((previewX - originX) / spacingX).coerceIn(0f, (columns - 1).toFloat())
        } else 0f
        val gridY = if (rows > 1) {
            ((previewY - originY) / spacingY).coerceIn(0f, (rows - 1).toFloat())
        } else 0f
        val x0 = floor(gridX).toInt()
        val y0 = floor(gridY).toInt()
        val x1 = min(x0 + 1, columns - 1)
        val y1 = min(y0 + 1, rows - 1)
        val fx = gridX - x0
        val fy = gridY - y0
        val top = values[y0 * columns + x0] * (1f - fx) + values[y0 * columns + x1] * fx
        val bottom = values[y1 * columns + x0] * (1f - fx) + values[y1 * columns + x1] * fx
        return top * (1f - fy) + bottom * fy
    }

    companion object {
        fun identity(sourceWidth: Int, sourceHeight: Int, previewWidth: Int, previewHeight: Int): SrMotionField =
            SrMotionField(
                sourceWidth, sourceHeight, previewWidth, previewHeight,
                0f, 0f, 1f, 1f, 1, 1,
                floatArrayOf(0f), floatArrayOf(0f), floatArrayOf(1f)
            )
    }
}
/**
 * Coarse-to-fine global registration followed by an overlapping grid of local
 * patch matches. Motion is stored as reference-to-source displacement.
 */
internal object HierarchicalTileAligner {
    data class Result(val dx: Float, val dy: Float, val score: Float, val field: SrMotionField)

    private data class Plane(val values: FloatArray, val width: Int, val height: Int)

    fun estimate(
        reference: FloatArray,
        source: FloatArray,
        width: Int,
        height: Int,
        sourceWidth: Int,
        sourceHeight: Int
    ): Result {
        val levels = ArrayList<Plane>()
        levels += Plane(reference, width, height)
        while (min(levels.last().width, levels.last().height) > 48) {
            levels += downsample(levels.last())
        }

        var dx = 0f
        var dy = 0f
        var best = -1f
        for (levelIndex in levels.lastIndex downTo 0) {
            val a = levels[levelIndex]
            val b = if (levelIndex == levels.lastIndex) {
                Plane(source, width, height).let {
                    var current = it
                    repeat(levels.lastIndex) { current = downsample(current) }
                    current
                }
            } else {
                var current = Plane(source, width, height)
                repeat(levelIndex) { current = downsample(current) }
                current
            }
            val centerX = if (levelIndex == levels.lastIndex) 0 else (dx * 2f).roundToInt()
            val centerY = if (levelIndex == levels.lastIndex) 0 else (dy * 2f).roundToInt()
            val radius = if (levelIndex == levels.lastIndex) 6 else 2
            var bestX = centerX
            var bestY = centerY
            best = -1f
            for (oy in -radius..radius) {
                for (ox in -radius..radius) {
                    val candidateX = centerX + ox
                    val candidateY = centerY + oy
                    val score = scoreGlobal(a.values, b.values, a.width, a.height, candidateX, candidateY)
                    if (score > best) {
                        best = score
                        bestX = candidateX
                        bestY = candidateY
                    }
                }
            }
            dx = bestX.toFloat()
            dy = bestY.toFloat()
            if (levelIndex == 0) {
                dx += parabolic(
                    scoreGlobal(a.values, b.values, a.width, a.height, bestX - 1, bestY),
                    best,
                    scoreGlobal(a.values, b.values, a.width, a.height, bestX + 1, bestY)
                )
                dy += parabolic(
                    scoreGlobal(a.values, b.values, a.width, a.height, bestX, bestY - 1),
                    best,
                    scoreGlobal(a.values, b.values, a.width, a.height, bestX, bestY + 1)
                )
            }
        }

        val field = buildLocalField(reference, source, width, height, sourceWidth, sourceHeight, dx, dy, best)
        return Result(dx, dy, best, field)
    }

    private fun downsample(input: Plane): Plane {
        val outWidth = max(1, input.width / 2)
        val outHeight = max(1, input.height / 2)
        val out = FloatArray(outWidth * outHeight)
        for (y in 0 until outHeight) {
            for (x in 0 until outWidth) {
                val sx = x * 2
                val sy = y * 2
                val a = input.values[sy * input.width + sx]
                val b = input.values[sy * input.width + min(sx + 1, input.width - 1)]
                val c = input.values[min(sy + 1, input.height - 1) * input.width + sx]
                val d = input.values[min(sy + 1, input.height - 1) * input.width + min(sx + 1, input.width - 1)]
                out[y * outWidth + x] = (a + b + c + d) * 0.25f
            }
        }
        return Plane(out, outWidth, outHeight)
    }

    private fun scoreGlobal(
        a: FloatArray,
        b: FloatArray,
        width: Int,
        height: Int,
        dx: Int,
        dy: Int
    ): Float {
        val marginX = max(3, abs(dx) + 2)
        val marginY = max(3, abs(dy) + 2)
        if (width <= marginX * 2 || height <= marginY * 2) return -1f
        var sumA = 0.0
        var sumB = 0.0
        var sumAA = 0.0
        var sumBB = 0.0
        var sumAB = 0.0
        var count = 0
        for (y in marginY until height - marginY step 2) {
            for (x in marginX until width - marginX step 2) {
                val av = a[y * width + x].toDouble()
                val bv = b[(y + dy) * width + x + dx].toDouble()
                sumA += av
                sumB += bv
                sumAA += av * av
                sumBB += bv * bv
                sumAB += av * bv
                count++
            }
        }
        return correlation(sumA, sumB, sumAA, sumBB, sumAB, count)
    }

    private fun buildLocalField(
        reference: FloatArray,
        source: FloatArray,
        width: Int,
        height: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        globalDx: Float,
        globalDy: Float,
        globalScore: Float
    ): SrMotionField {
        val margin = 40f
        val columns = if (width >= 112) max(2, ((width - 80) / 24) + 1) else 1
        val rows = if (height >= 112) max(2, ((height - 80) / 24) + 1) else 1
        val originX = if (columns > 1) margin else (width - 1f) * 0.5f
        val originY = if (rows > 1) margin else (height - 1f) * 0.5f
        val spacingX = if (columns > 1) (width - 80f) / (columns - 1) else 1f
        val spacingY = if (rows > 1) (height - 80f) / (rows - 1) else 1f
        val localDx = FloatArray(columns * rows)
        val localDy = FloatArray(columns * rows)
        val confidence = FloatArray(columns * rows)
        val fallbackDx = globalDx
        val fallbackDy = globalDy

        for (gy in 0 until rows) {
            for (gx in 0 until columns) {
                val centerX = originX + gx * spacingX
                val centerY = originY + gy * spacingY
                val index = gy * columns + gx
                if (columns == 1 && rows == 1) {
                    localDx[index] = fallbackDx
                    localDy[index] = fallbackDy
                    confidence[index] = 0.5f
                    continue
                }

                val baseX = globalDx.roundToInt()
                val baseY = globalDy.roundToInt()
                var best = -1f
                var bestX = baseX
                var bestY = baseY
                for (oy in -3..3) {
                    for (ox in -3..3) {
                        val score = scorePatch(
                            reference, source, width, height,
                            centerX.roundToInt(), centerY.roundToInt(),
                            baseX + ox, baseY + oy
                        )
                        if (score > best) {
                            best = score
                            bestX = baseX + ox
                            bestY = baseY + oy
                        }
                    }
                }

                if (best < 0.10f || best < globalScore - 0.18f) {
                    localDx[index] = fallbackDx
                    localDy[index] = fallbackDy
                    confidence[index] = 0.22f
                } else {
                    val left = scorePatch(reference, source, width, height, centerX.roundToInt(), centerY.roundToInt(), bestX - 1, bestY)
                    val right = scorePatch(reference, source, width, height, centerX.roundToInt(), centerY.roundToInt(), bestX + 1, bestY)
                    val up = scorePatch(reference, source, width, height, centerX.roundToInt(), centerY.roundToInt(), bestX, bestY - 1)
                    val down = scorePatch(reference, source, width, height, centerX.roundToInt(), centerY.roundToInt(), bestX, bestY + 1)
                    localDx[index] = bestX + parabolic(left, best, right)
                    localDy[index] = bestY + parabolic(up, best, down)
                    confidence[index] = ((best - 0.05f) / 0.75f).coerceIn(0.22f, 1f)
                }
            }
        }

        return SrMotionField(
            sourceWidth, sourceHeight, width, height,
            originX, originY, spacingX, spacingY, columns, rows,
            localDx, localDy, confidence
        )
    }

    private fun scorePatch(
        reference: FloatArray,
        source: FloatArray,
        width: Int,
        height: Int,
        centerX: Int,
        centerY: Int,
        dx: Int,
        dy: Int
    ): Float {
        var sumA = 0.0
        var sumB = 0.0
        var sumAA = 0.0
        var sumBB = 0.0
        var sumAB = 0.0
        var count = 0
        for (oy in -15..15 step 3) {
            for (ox in -15..15 step 3) {
                val ax = centerX + ox
                val ay = centerY + oy
                val bx = ax + dx
                val by = ay + dy
                if (ax !in 0 until width || ay !in 0 until height || bx !in 0 until width || by !in 0 until height) continue
                val av = reference[ay * width + ax].toDouble()
                val bv = source[by * width + bx].toDouble()
                sumA += av
                sumB += bv
                sumAA += av * av
                sumBB += bv * bv
                sumAB += av * bv
                count++
            }
        }
        return correlation(sumA, sumB, sumAA, sumBB, sumAB, count)
    }

    private fun correlation(
        sumA: Double,
        sumB: Double,
        sumAA: Double,
        sumBB: Double,
        sumAB: Double,
        count: Int
    ): Float {
        if (count < 25) return -1f
        val covariance = sumAB - sumA * sumB / count
        val varianceA = max(1e-9, sumAA - sumA * sumA / count)
        val varianceB = max(1e-9, sumBB - sumB * sumB / count)
        return (covariance / sqrt(varianceA * varianceB)).toFloat()
    }

    private fun parabolic(left: Float, center: Float, right: Float): Float {
        val denominator = left - 2f * center + right
        return if (abs(denominator) < 1e-6f) 0f
        else (0.5f * (left - right) / denominator).coerceIn(-0.5f, 0.5f)
    }
}
