package com.sf12.superresolution

import java.util.stream.IntStream
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

internal enum class ReconstructionMode(val label: String) {
    REFERENCE_ONLY("Reference-only bilinear"),
    GLOBAL_ONLY("Global alignment only"),
    ADAPTIVE_GATHER("Full alignment + adaptive gather"),
    UPSCALED_ALIGNMENT("2× alignment preview + adaptive gather"),
    EXTENDED_BACK_PROJECTION("HR initial estimate + 8-frame refinement"),
    UPSCALED_ALIGNMENT_BACK_PROJECTION("2× alignment + 8-frame refinement"),
    LANCZOS3_FUSION("Full alignment + Lanczos-3 RGB fusion"),
    SCATTER_BASELINE("Full alignment + scatter")
}

/**
 * Output-centric RGB burst fusion inspired by the kernel-regression gather stage
 * in Wronski et al., "Handheld Multi-Frame Super-Resolution" (2019).
 *
 * This is an RGB/JPEG adaptation, not a reproduction of Google's RAW/Bayer pipeline.
 */
internal object AdaptiveGatherReconstruction {
    private val srgbToLinear = FloatArray(256) { value ->
        val channel = value / 255f
        if (channel <= 0.04045f) channel / 12.92f
        else ((channel + 0.055f) / 1.055f).pow(2.4f)
    }

    fun buildReferenceStats(
        pixels: IntArray,
        width: Int,
        height: Int,
        regionY: Int,
        bandY: Int,
        bandHeight: Int,
        outputWidth: Int,
        scale: Int
    ): FloatArray {
        val stats = FloatArray(outputWidth * bandHeight * 4)
        IntStream.range(0, bandHeight).parallel().forEach { outputY ->
            val referenceY = SrPixelGeometry.outputToSourceCoordinate((bandY + outputY).toFloat(), scale)
            val localY = referenceY - regionY
            val centerY = referenceY.roundToInt() - regionY
            for (x in 0 until outputWidth) {
                val referenceX = SrPixelGeometry.outputToSourceCoordinate(x.toFloat(), scale)
                val color = sampleEncoded(pixels, width, height, referenceX, localY)
                val base = (outputY * outputWidth + x) * 4
                stats[base] = srgbToLinear[(color shr 16) and 255]
                stats[base + 1] = srgbToLinear[(color shr 8) and 255]
                stats[base + 2] = srgbToLinear[color and 255]

                val cx = referenceX.roundToInt().coerceIn(0, width - 1)
                val cy = centerY.coerceIn(0, height - 1)
                var mean = 0f
                var meanSquared = 0f
                var count = 0
                for (oy in -1..1) {
                    for (ox in -1..1) {
                        val sx = (cx + ox).coerceIn(0, width - 1)
                        val sy = (cy + oy).coerceIn(0, height - 1)
                        val luma = luma(pixels[sy * width + sx])
                        mean += luma
                        meanSquared += luma * luma
                        count++
                    }
                }
                mean /= count
                meanSquared /= count
                stats[base + 3] = sqrt(max(0f, meanSquared - mean * mean))
            }
        }
        return stats
    }

    fun accumulateFrame(
        pixels: IntArray,
        sourceWidth: Int,
        sourceHeight: Int,
        sourceRegionY: Int,
        bandY: Int,
        outputWidth: Int,
        bandHeight: Int,
        scale: Int,
        dx: Float,
        dy: Float,
        frameWeight: Float,
        isReference: Boolean,
        referenceStats: FloatArray,
        sums: FloatArray,
        motion: SrMotionField? = null
    ) {
        val plane = outputWidth * bandHeight
        IntStream.range(0, bandHeight).parallel().forEach { outputY ->
            val globalOutputY = bandY + outputY
            val referenceY = SrPixelGeometry.outputToSourceCoordinate(globalOutputY.toFloat(), scale)
            val sampleColors = IntArray(9)
            val sampleLumas = FloatArray(9)
            val motionValues = FloatArray(3)

            for (x in 0 until outputWidth) {
                val referenceX = SrPixelGeometry.outputToSourceCoordinate(x.toFloat(), scale)
                if (motion != null) {
                    motion.sampleInto(referenceX, referenceY, motionValues)
                } else {
                    motionValues[0] = dx
                    motionValues[1] = dy
                    motionValues[2] = 1f
                }
                val sourceX = referenceX + motionValues[0]
                val localSourceY = referenceY + motionValues[1] - sourceRegionY
                val centerX = sourceX.roundToInt()
                val localCenterY = localSourceY.roundToInt()

                // Load the 3x3 neighbourhood once. Clamped values are used only
                // for gradient estimation; out-of-image samples are not fused.
                for (ky in 0..2) {
                    for (kx in 0..2) {
                        val sampleX = (centerX + kx - 1).coerceIn(0, sourceWidth - 1)
                        val sampleY = (localCenterY + ky - 1).coerceIn(0, sourceHeight - 1)
                        val index = ky * 3 + kx
                        val color = pixels[sampleY * sourceWidth + sampleX]
                        sampleColors[index] = color
                        sampleLumas[index] = luma(color)
                    }
                }

                // Estimate a local structure tensor. Its dominant eigenvector
                // points across an edge; the kernel is narrower in that direction
                // and wider along the edge.
                val gx0 = (sampleLumas[2] - sampleLumas[0]) * 0.5f
                val gx1 = (sampleLumas[5] - sampleLumas[3]) * 0.5f
                val gx2 = (sampleLumas[8] - sampleLumas[6]) * 0.5f
                val gy0 = (sampleLumas[6] - sampleLumas[0]) * 0.5f
                val gy1 = (sampleLumas[7] - sampleLumas[1]) * 0.5f
                val gy2 = (sampleLumas[8] - sampleLumas[2]) * 0.5f
                val tensorXX = (gx0 * gx0 + gx1 * gx1 + gx2 * gx2) / 3f
                val tensorYY = (gy0 * gy0 + gy1 * gy1 + gy2 * gy2) / 3f
                val tensorXY = gx1 * gy1
                val trace = tensorXX + tensorYY
                val gap = sqrt(max(0f,
                    (tensorXX - tensorYY) * (tensorXX - tensorYY) + 4f * tensorXY * tensorXY
                ))
                val lambda1 = max(0f, 0.5f * (trace + gap))
                val lambda2 = max(0f, 0.5f * (trace - gap))
                val root1 = sqrt(lambda1)
                val root2 = sqrt(lambda2)
                val coherence = ((root1 - root2) / (root1 + root2 + 1e-5f)).coerceIn(0f, 1f)
                val edgeAmount = (coherence * (root1 / 0.12f).coerceIn(0f, 1f)).coerceIn(0f, 1f)
                val angle = (0.5 * atan2((2f * tensorXY).toDouble(), (tensorXX - tensorYY).toDouble())).toFloat()
                val normalX = cos(angle)
                val normalY = sin(angle)
                val tangentX = -normalY
                val tangentY = normalX
                val sigmaNormal = 0.50f - 0.20f * edgeAmount
                val sigmaTangent = 0.50f + 0.30f * coherence

                val statsIndex = (outputY * outputWidth + x) * 4
                val robustness = if (isReference) 1f else {
                    val movingColor = sampleEncoded(
                        pixels, sourceWidth, sourceHeight, sourceX, localSourceY
                    )
                    val dr = srgbToLinear[(movingColor shr 16) and 255] - referenceStats[statsIndex]
                    val dg = srgbToLinear[(movingColor shr 8) and 255] - referenceStats[statsIndex + 1]
                    val db = srgbToLinear[movingColor and 255] - referenceStats[statsIndex + 2]
                    val colorDistance = 0.2126f * dr * dr + 0.7152f * dg * dg + 0.0722f * db * db
                    val localStd = referenceStats[statsIndex + 3]
                    val sigma = (0.025f + 0.65f * localStd).coerceIn(0.025f, 0.20f)
                    max(0.02f, exp((-0.5f * colorDistance / (sigma * sigma)).toDouble()).toFloat())
                }
                val combinedWeight = frameWeight * robustness * motionValues[2]
                val outputPixel = outputY * outputWidth + x

                for (ky in 0..2) {
                    val sampleY = localCenterY + ky - 1
                    if (sampleY !in 0 until sourceHeight) continue
                    val offsetY = (sourceRegionY + sampleY).toFloat() - (referenceY + motionValues[1])
                    for (kx in 0..2) {
                        val sampleX = centerX + kx - 1
                        if (sampleX !in 0 until sourceWidth) continue
                        val offsetX = sampleX.toFloat() - sourceX
                        val normalDistance = offsetX * normalX + offsetY * normalY
                        val tangentDistance = offsetX * tangentX + offsetY * tangentY
                        val mahalanobis = (normalDistance / sigmaNormal) * (normalDistance / sigmaNormal) +
                            (tangentDistance / sigmaTangent) * (tangentDistance / sigmaTangent)
                        val kernelWeight = exp((-0.5f * mahalanobis).toDouble()).toFloat()
                        val weight = kernelWeight * combinedWeight
                        if (weight <= 1e-8f) continue

                        val color = sampleColors[ky * 3 + kx]
                        sums[outputPixel] += srgbToLinear[(color shr 16) and 255] * weight
                        sums[plane + outputPixel] += srgbToLinear[(color shr 8) and 255] * weight
                        sums[2 * plane + outputPixel] += srgbToLinear[color and 255] * weight
                        sums[3 * plane + outputPixel] += weight
                    }
                }
            }
        }
    }

    fun srgbToLinearByte(encoded: Int): Float = srgbToLinear[encoded.coerceIn(0, 255)]

    fun linearToSrgbByte(linear: Float): Int {
        val value = linear.coerceIn(0f, 1f)
        val encoded = if (value <= 0.0031308f) 12.92f * value
        else 1.055f * value.pow(1f / 2.4f) - 0.055f
        return (encoded * 255f + 0.5f).toInt().coerceIn(0, 255)
    }

    private fun luma(color: Int): Float {
        val red = srgbToLinear[(color shr 16) and 255]
        val green = srgbToLinear[(color shr 8) and 255]
        val blue = srgbToLinear[color and 255]
        return 0.2126f * red + 0.7152f * green + 0.0722f * blue
    }

    private fun sampleEncoded(pixels: IntArray, width: Int, height: Int, x: Float, y: Float): Int {
        val sampleX = x.coerceIn(0f, (width - 1).toFloat())
        val sampleY = y.coerceIn(0f, (height - 1).toFloat())
        val x0 = floor(sampleX).toInt()
        val y0 = floor(sampleY).toInt()
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val fx = sampleX - x0
        val fy = sampleY - y0
        val p00 = pixels[y0 * width + x0]
        val p10 = pixels[y0 * width + x1]
        val p01 = pixels[y1 * width + x0]
        val p11 = pixels[y1 * width + x1]
        fun channel(shift: Int): Int {
            val top = ((p00 shr shift) and 255) * (1f - fx) + ((p10 shr shift) and 255) * fx
            val bottom = ((p01 shr shift) and 255) * (1f - fx) + ((p11 shr shift) and 255) * fx
            return (top * (1f - fy) + bottom * fy + 0.5f).toInt().coerceIn(0, 255)
        }
        return (channel(16) shl 16) or (channel(8) shl 8) or channel(0)
    }
}
