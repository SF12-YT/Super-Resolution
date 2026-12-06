package com.sf12.superresolution

import kotlin.math.floor
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Lanczos-3 resampling followed by confidence-weighted RGB burst fusion.
 *
 * Each registered source frame is independently reconstructed on the high-resolution
 * reference grid with a separable 6-tap Lanczos-3 kernel, then accumulated in linear
 * light. This is an RGB/JPEG fusion baseline; it does not model the sensor PSF or
 * invert pixel integration, and deliberately does not run robust back-projection.
 */
internal object Lanczos3Reconstruction {
    private const val TAPS = 6
    private const val PHASES = 256
    private const val EPSILON = 1e-8f

    private val srgbToLinear = FloatArray(256) { value ->
        val channel = value / 255f
        if (channel <= 0.04045f) channel / 12.92f
        else ((channel + 0.055f) / 1.055f).pow(2.4f)
    }

    private val phaseWeights: Array<FloatArray> = Array(PHASES + 1) { phase ->
        val fraction = phase.toFloat() / PHASES
        FloatArray(TAPS).also { weights ->
            var total = 0f
            for (tap in 0 until TAPS) {
                val weight = lanczos3(fraction + 2f - tap)
                weights[tap] = weight
                total += weight
            }
            if (kotlin.math.abs(total) > EPSILON) {
                for (tap in weights.indices) weights[tap] /= total
            }
        }
    }

    /**
     * Adds one registered frame to four planar sums: linear R, G, B and weight.
     * sourceRegionY is the first full-image row represented by pixels.
     */
    fun accumulateFrame(
        pixels: IntArray,
        sourceWidth: Int,
        sourceHeight: Int,
        sourceRegionY: Int,
        bandY: Int,
        outputWidth: Int,
        bandHeight: Int,
        scale: Int,
        frameWeight: Float,
        motion: SrMotionField,
        sums: FloatArray
    ) {
        require(sourceWidth > 0 && sourceHeight > 0)
        require(pixels.size % sourceWidth == 0)
        require(sourceRegionY >= 0 && sourceRegionY + pixels.size / sourceWidth <= sourceHeight)
        require(outputWidth > 0 && bandHeight > 0 && scale > 0)
        val plane = Math.multiplyExact(outputWidth, bandHeight)
        require(sums.size >= plane * 4) { "Lanczos accumulation buffer is too small." }
        val localHeight = pixels.size / sourceWidth
        val frameBaseWeight = frameWeight.coerceAtLeast(0f)
        if (frameBaseWeight <= EPSILON) return

        val motionValues = FloatArray(3)
        val xWeights = FloatArray(TAPS)
        val yWeights = FloatArray(TAPS)

        for (outputY in 0 until bandHeight) {
            val globalOutputY = bandY + outputY
            val referenceY = SrPixelGeometry.outputToSourceCoordinate(globalOutputY.toFloat(), scale)
            val outputRow = outputY * outputWidth

            for (outputX in 0 until outputWidth) {
                val referenceX = SrPixelGeometry.outputToSourceCoordinate(outputX.toFloat(), scale)
                motion.sampleInto(referenceX, referenceY, motionValues)

                val contribution = frameBaseWeight * motionValues[2].coerceIn(0f, 1f)
                if (contribution <= EPSILON) continue

                val sourceX = (referenceX + motionValues[0]).coerceIn(0f, (sourceWidth - 1).toFloat())
                val sourceY = (referenceY + motionValues[1]).coerceIn(0f, (sourceHeight - 1).toFloat())
                val floorX = floor(sourceX).toInt()
                val floorY = floor(sourceY).toInt()
                val startX = floorX - 2
                val startY = floorY - 2
                fillWeights(sourceX - floorX, xWeights)
                fillWeights(sourceY - floorY, yWeights)

                var red = 0f
                var green = 0f
                var blue = 0f
                for (ky in 0 until TAPS) {
                    val globalY = (startY + ky).coerceIn(0, sourceHeight - 1)
                    val localY = globalY - sourceRegionY
                    check(localY in 0 until localHeight) {
                        "Lanczos sampling escaped the decoded source band (row $globalY, band " +
                            "$sourceRegionY..${sourceRegionY + localHeight - 1})."
                    }
                    val row = localY * sourceWidth
                    val wy = yWeights[ky]
                    for (kx in 0 until TAPS) {
                        val sampleX = (startX + kx).coerceIn(0, sourceWidth - 1)
                        val weight = wy * xWeights[kx]
                        if (kotlin.math.abs(weight) <= EPSILON) continue
                        val color = pixels[row + sampleX]
                        red += srgbToLinear[(color ushr 16) and 255] * weight
                        green += srgbToLinear[(color ushr 8) and 255] * weight
                        blue += srgbToLinear[color and 255] * weight
                    }
                }

                val outputPixel = outputRow + outputX
                sums[outputPixel] += red * contribution
                sums[plane + outputPixel] += green * contribution
                sums[2 * plane + outputPixel] += blue * contribution
                sums[3 * plane + outputPixel] += contribution
            }
        }
    }

    /** Exposed internally so the kernel's normalisation and phase response can be tested. */
    internal fun weightsForFraction(fraction: Float, destination: FloatArray) {
        require(destination.size >= TAPS)
        val phase = (fraction.coerceIn(0f, 1f) * PHASES).roundToInt().coerceIn(0, PHASES)
        phaseWeights[phase].copyInto(destination, 0, 0, TAPS)
    }

    internal fun linearToSrgbByte(linear: Float): Int {
        val value = linear.coerceIn(0f, 1f)
        val encoded = if (value <= 0.0031308f) 12.92f * value
        else 1.055f * value.pow(1f / 2.4f) - 0.055f
        return (encoded * 255f + 0.5f).toInt().coerceIn(0, 255)
    }

    private fun fillWeights(fraction: Float, destination: FloatArray) {
        val phase = (fraction.coerceIn(0f, 1f) * PHASES).roundToInt().coerceIn(0, PHASES)
        phaseWeights[phase].copyInto(destination)
    }

    private fun lanczos3(distance: Float): Float {
        val absolute = kotlin.math.abs(distance)
        if (absolute < 1e-6f) return 1f
        if (absolute >= 3f) return 0f
        val piDistance = Math.PI.toFloat() * distance
        val piThird = piDistance / 3f
        return (3f * kotlin.math.sin(piDistance) * kotlin.math.sin(piThird)) /
            (piDistance * piDistance)
    }
}
