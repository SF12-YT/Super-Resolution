package com.sf12.superresolution

/**
 * Standalone 2D area-averaging forward operator and exact discrete adjoint.
 *
 * Maps an HR image of shape (height, width) to an LR image of shape
 * (height / scale, width / scale) using uniform s x s block averaging.
 * The adjoint distributes each LR value equally over its s x s HR block
 * and divides by s^2 so <apply(x), y> == <x, adjoint(y)>.
 */
internal class AreaDownsample2D(
    val height: Int,
    val width: Int,
    val scale: Int
) {
    init {
        require(height > 0 && width > 0) {
            "Input dimensions must be positive (got ${height}x${width})."
        }
        require(scale > 0) {
            "Downsample scale must be positive (got $scale)."
        }
        require(height.toLong() * width.toLong() <= Int.MAX_VALUE.toLong()) {
            "Input dimensions (${height}x${width}) exceed maximum supported array size."
        }
        require(height % scale == 0 && width % scale == 0) {
            "Input dimensions (${height}x${width}) must be divisible by scale ($scale)."
        }
    }

    val outputHeight: Int = height / scale
    val outputWidth: Int = width / scale

    fun apply(input: DoubleArray): DoubleArray {
        require(input.size == height * width) {
            "Input size ${input.size} does not match expected ${height * width}."
        }
        if (scale == 1) {
            return input.copyOf()
        }
        val out = DoubleArray(outputHeight * outputWidth)
        val invArea = 1.0 / (scale.toDouble() * scale.toDouble())
        for (oy in 0 until outputHeight) {
            val baseY = oy * scale
            val outRow = oy * outputWidth
            for (ox in 0 until outputWidth) {
                val baseX = ox * scale
                var sum = 0.0
                for (dy in 0 until scale) {
                    val inRow = (baseY + dy) * width + baseX
                    for (dx in 0 until scale) {
                        sum += input[inRow + dx]
                    }
                }
                out[outRow + ox] = sum * invArea
            }
        }
        return out
    }

    fun adjoint(values: DoubleArray): DoubleArray {
        require(values.size == outputHeight * outputWidth) {
            "Adjoint input size ${values.size} does not match expected ${outputHeight * outputWidth}."
        }
        if (scale == 1) {
            return values.copyOf()
        }
        val out = DoubleArray(height * width)
        val invArea = 1.0 / (scale.toDouble() * scale.toDouble())
        for (oy in 0 until outputHeight) {
            val baseY = oy * scale
            val inRow = oy * outputWidth
            for (ox in 0 until outputWidth) {
                val baseX = ox * scale
                val scaled = values[inRow + ox] * invArea
                for (dy in 0 until scale) {
                    val outRow = (baseY + dy) * width + baseX
                    for (dx in 0 until scale) {
                        out[outRow + dx] = scaled
                    }
                }
            }
        }
        return out
    }
}
