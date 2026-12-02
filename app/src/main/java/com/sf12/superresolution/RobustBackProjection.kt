package com.sf12.superresolution

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal data class BackProjectionFrame(
    val pixels: IntArray,
    val width: Int,
    val height: Int,
    val sourceY: Int,
    val motion: SrMotionField,
    val frameWeight: Float
)

/**
 * Two robust residual back-projection passes over a bounded output band.
 * The high-resolution estimate is forward-sampled at each motion-compensated
 * source-pixel location; Huber-limited residuals are pushed back with the
 * adjoint bilinear weights. A light edge-aware correction prior suppresses
 * isolated ringing without blurring the reconstructed image itself.
 */
internal object RobustBackProjection {
    private val neighborOffsets = intArrayOf(-1, 1, -1000000, 1000000)
    private val srgbToLinear = FloatArray(256) { value ->
        val channel = value / 255f
        if (channel <= 0.04045f) channel / 12.92f
        else Math.pow(((channel + 0.055f) / 1.055f).toDouble(), 2.4).toFloat()
    }

    fun refineBand(
        image: FloatArray,
        outputWidth: Int,
        bandHeight: Int,
        bandY: Int,
        scale: Int,
        sourceFrames: List<BackProjectionFrame>,
        iterations: Int = 2
    ) {
        if (sourceFrames.size < 2 || bandHeight <= 0) return
        val plane = outputWidth * bandHeight
        require(image.size >= plane * 4)
        val corrections = FloatArray(plane * 4)
        val luma = FloatArray(plane)
        val firstReferenceY = bandY.toFloat() / scale - 1f
        val lastReferenceY = (bandY + bandHeight).toFloat() / scale + 1f

        repeat(iterations.coerceIn(1, 3)) { iteration ->
            corrections.fill(0f)
            for (p in 0 until plane) {
                luma[p] = 0.2126f * image[p] + 0.7152f * image[plane + p] + 0.0722f * image[2 * plane + p]
            }

            for (frame in sourceFrames) {
                val flowValues = FloatArray(3)
                for (localY in 0 until frame.height) {
                    val sourceY = frame.sourceY + localY
                    for (sourceX in 0 until frame.width) {
                        var referenceX = sourceX.toFloat()
                        var referenceY = sourceY.toFloat()
                        repeat(3) {
                            frame.motion.sampleInto(referenceX, referenceY, flowValues)
                            referenceX = sourceX - flowValues[0]
                            referenceY = sourceY - flowValues[1]
                        }
                        if (referenceX < 0f || referenceX > frame.motion.sourceWidth - 1f ||
                            referenceY < firstReferenceY || referenceY > lastReferenceY) continue

                        frame.motion.sampleInto(referenceX, referenceY, flowValues)
                        val highX = (referenceX + 0.5f) * scale - 0.5f
                        val highY = (referenceY + 0.5f) * scale - 0.5f - bandY
                        if (highX < 0f || highX > outputWidth - 1f || highY < 0f || highY > bandHeight - 1f) continue

                        val observed = frame.pixels[localY * frame.width + sourceX]
                        val observedR = srgbToLinear[(observed shr 16) and 255]
                        val observedG = srgbToLinear[(observed shr 8) and 255]
                        val observedB = srgbToLinear[observed and 255]
                        val predictedR = samplePlane(image, plane, outputWidth, bandHeight, highX, highY, 0)
                        val predictedG = samplePlane(image, plane, outputWidth, bandHeight, highX, highY, plane)
                        val predictedB = samplePlane(image, plane, outputWidth, bandHeight, highX, highY, plane * 2)
                        val residualR = observedR - predictedR
                        val residualG = observedG - predictedG
                        val residualB = observedB - predictedB
                        val magnitude = sqrt(
                            0.2126f * residualR * residualR +
                                0.7152f * residualG * residualG +
                                0.0722f * residualB * residualB
                        )
                        val huber = if (magnitude <= 0.08f) 1f else 0.08f / max(magnitude, 1e-6f)
                        val sampleWeight = frame.frameWeight * flowValues[2] * huber
                        if (sampleWeight <= 1e-4f) continue

                        val x0 = floor(highX).toInt()
                        val y0 = floor(highY).toInt()
                        val x1 = min(x0 + 1, outputWidth - 1)
                        val y1 = min(y0 + 1, bandHeight - 1)
                        val fx = highX - x0
                        val fy = highY - y0
                        addResidual(corrections, plane, y0 * outputWidth + x0, residualR, residualG, residualB, sampleWeight * (1f - fx) * (1f - fy))
                        addResidual(corrections, plane, y0 * outputWidth + x1, residualR, residualG, residualB, sampleWeight * fx * (1f - fy))
                        addResidual(corrections, plane, y1 * outputWidth + x0, residualR, residualG, residualB, sampleWeight * (1f - fx) * fy)
                        addResidual(corrections, plane, y1 * outputWidth + x1, residualR, residualG, residualB, sampleWeight * fx * fy)
                    }
                }
            }

            val step = if (iteration == 0) 0.42f else 0.24f
            for (y in 0 until bandHeight) {
                for (x in 0 until outputWidth) {
                    val p = y * outputWidth + x
                    val ownWeight = corrections[3 * plane + p]
                    if (ownWeight <= 1e-7f) continue
                    val ownR = corrections[p] / ownWeight
                    val ownG = corrections[plane + p] / ownWeight
                    val ownB = corrections[2 * plane + p] / ownWeight
                    var totalWeight = 1f
                    var smoothR = ownR
                    var smoothG = ownG
                    var smoothB = ownB
                    for (offset in neighborOffsets) {
                        val nx = when (offset) {
                            -1 -> x - 1
                            1 -> x + 1
                            -1000000 -> x
                            else -> x
                        }
                        val ny = when (offset) {
                            -1, 1 -> y
                            -1000000 -> y - 1
                            else -> y + 1
                        }
                        if (nx !in 0 until outputWidth || ny !in 0 until bandHeight) continue
                        val neighbor = ny * outputWidth + nx
                        val neighborWeight = corrections[3 * plane + neighbor]
                        if (neighborWeight <= 1e-7f) continue
                        val edgeWeight = 0.18f * exp(-abs(luma[p] - luma[neighbor]) * 18f)
                        if (edgeWeight <= 1e-4f) continue
                        smoothR += (corrections[neighbor] / neighborWeight) * edgeWeight
                        smoothG += (corrections[plane + neighbor] / neighborWeight) * edgeWeight
                        smoothB += (corrections[2 * plane + neighbor] / neighborWeight) * edgeWeight
                        totalWeight += edgeWeight
                    }
                    image[p] = (image[p] + step * smoothR / totalWeight).coerceIn(0f, 1f)
                    image[plane + p] = (image[plane + p] + step * smoothG / totalWeight).coerceIn(0f, 1f)
                    image[2 * plane + p] = (image[2 * plane + p] + step * smoothB / totalWeight).coerceIn(0f, 1f)
                }
            }
        }
    }

    private fun addResidual(
        corrections: FloatArray,
        plane: Int,
        pixel: Int,
        red: Float,
        green: Float,
        blue: Float,
        weight: Float
    ) {
        if (weight <= 1e-7f) return
        corrections[pixel] += red * weight
        corrections[plane + pixel] += green * weight
        corrections[2 * plane + pixel] += blue * weight
        corrections[3 * plane + pixel] += weight
    }

    private fun samplePlane(
        image: FloatArray,
        plane: Int,
        width: Int,
        height: Int,
        x: Float,
        y: Float,
        offset: Int
    ): Float {
        val x0 = floor(x).toInt().coerceIn(0, width - 1)
        val y0 = floor(y).toInt().coerceIn(0, height - 1)
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val fx = x - x0
        val fy = y - y0
        val top = image[offset + y0 * width + x0] * (1f - fx) + image[offset + y0 * width + x1] * fx
        val bottom = image[offset + y1 * width + x0] * (1f - fx) + image[offset + y1 * width + x1] * fx
        return top * (1f - fy) + bottom * fy
    }
}
