package com.sf12.superresolution

import kotlin.math.floor

/**
 * Fixed-coefficient bilinear backward warp and its exact discrete transpose.
 *
 * Each output pixel stores one source-space (y, x) coordinate, expressed in
 * source pixel-index coordinates (integer values denote pixel centres).
 * Coordinates are never clamped. Out-of-bounds stencil taps contribute zero;
 * surviving weights are not renormalised.
 *
 * The mapping is fixed at construction, so apply() is linear and adjoint()
 * is its exact scatter-add transpose for the same indices and coefficients.
 */
internal class BilinearWarp2D(
    val sourceHeight: Int,
    val sourceWidth: Int,
    val outputHeight: Int,
    val outputWidth: Int,
    sourceY: DoubleArray,
    sourceX: DoubleArray
) {
    private val sourceSize: Int
    private val outputSize: Int
    private val mappedY: DoubleArray
    private val mappedX: DoubleArray

    init {
        require(sourceHeight > 0 && sourceWidth > 0) {
            "Source dimensions must be positive (got ${sourceHeight}x${sourceWidth})."
        }
        require(outputHeight > 0 && outputWidth > 0) {
            "Output dimensions must be positive (got ${outputHeight}x${outputWidth})."
        }
        sourceSize = Math.multiplyExact(sourceHeight, sourceWidth)
        outputSize = Math.multiplyExact(outputHeight, outputWidth)
        require(sourceY.size == outputSize && sourceX.size == outputSize) {
            "Coordinate arrays must each contain exactly $outputSize entries."
        }
        require(sourceY.all { it.isFinite() } && sourceX.all { it.isFinite() }) {
            "Warp coordinates must all be finite."
        }
        mappedY = sourceY.copyOf()
        mappedX = sourceX.copyOf()
    }

    /** Applies the fixed backward-mapped bilinear warp with zero-outside taps. */
    fun apply(input: DoubleArray): DoubleArray {
        require(input.size == sourceSize) {
            "Input size ${input.size} does not match expected $sourceSize."
        }
        val output = DoubleArray(outputSize)
        for (p in 0 until outputSize) {
            val y = mappedY[p]
            val x = mappedX[p]
            val y0 = floor(y)
            val x0 = floor(x)
            val fy = y - y0
            val fx = x - x0
            val wy0 = 1.0 - fy
            val wx0 = 1.0 - fx
            var value = 0.0

            value += tap(input, y0, x0, wy0 * wx0)
            value += tap(input, y0, x0 + 1.0, wy0 * fx)
            value += tap(input, y0 + 1.0, x0, fy * wx0)
            value += tap(input, y0 + 1.0, x0 + 1.0, fy * fx)
            output[p] = value
        }
        return output
    }

    /**
     * Exact transpose of apply(): scatter each output value to the same four
     * source indices with the same fixed bilinear coefficients.
     */
    fun adjoint(values: DoubleArray): DoubleArray {
        require(values.size == outputSize) {
            "Adjoint input size ${values.size} does not match expected $outputSize."
        }
        val output = DoubleArray(sourceSize)
        for (p in 0 until outputSize) {
            val value = values[p]
            val y = mappedY[p]
            val x = mappedX[p]
            val y0 = floor(y)
            val x0 = floor(x)
            val fy = y - y0
            val fx = x - x0
            val wy0 = 1.0 - fy
            val wx0 = 1.0 - fx

            scatter(output, y0, x0, value * wy0 * wx0)
            scatter(output, y0, x0 + 1.0, value * wy0 * fx)
            scatter(output, y0 + 1.0, x0, value * fy * wx0)
            scatter(output, y0 + 1.0, x0 + 1.0, value * fy * fx)
        }
        return output
    }

    /**
     * Returns the in-bounds interpolation-weight sum for each output pixel.
     * This diagnostic coverage is separate from apply() and never changes its
     * coefficients or normalises the forward result.
     */
    fun supportCoverage(): DoubleArray {
        val coverage = DoubleArray(outputSize)
        for (p in 0 until outputSize) {
            val y0 = floor(mappedY[p])
            val x0 = floor(mappedX[p])
            val fy = mappedY[p] - y0
            val fx = mappedX[p] - x0
            val wy0 = 1.0 - fy
            val wx0 = 1.0 - fx
            var sum = 0.0
            if (isInBounds(y0, x0)) sum += wy0 * wx0
            if (isInBounds(y0, x0 + 1.0)) sum += wy0 * fx
            if (isInBounds(y0 + 1.0, x0)) sum += fy * wx0
            if (isInBounds(y0 + 1.0, x0 + 1.0)) sum += fy * fx
            coverage[p] = sum
        }
        return coverage
    }

    /** True where at least one bilinear stencil tap overlaps the source. */
    fun supportMask(): BooleanArray = supportCoverage().map { it > 0.0 }.toBooleanArray()

    private fun tap(input: DoubleArray, y: Double, x: Double, weight: Double): Double {
        if (weight == 0.0 || !isInBounds(y, x)) return 0.0
        return input[y.toInt() * sourceWidth + x.toInt()] * weight
    }

    private fun scatter(output: DoubleArray, y: Double, x: Double, value: Double) {
        if (value == 0.0 || !isInBounds(y, x)) return
        output[y.toInt() * sourceWidth + x.toInt()] += value
    }

    private fun isInBounds(y: Double, x: Double): Boolean =
        y >= 0.0 && y < sourceHeight.toDouble() &&
            x >= 0.0 && x < sourceWidth.toDouble()
}
