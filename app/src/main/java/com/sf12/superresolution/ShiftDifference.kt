package com.sf12.superresolution

/**
 * Standalone 2D shifted-difference forward operator and exact scatter-add adjoint.
 *
 * For an image of shape (height, width) and signed offsets (shiftY, shiftX),
 * the forward operator sets out[i, j] = input[i, j] - input[i + shiftY, j + shiftX]
 * when (i + shiftY, j + shiftX) is in bounds, and 0.0 otherwise.
 *
 * The adjoint scatters +values[i, j] to (i, j) and -values[i, j] to (i + shiftY, j + shiftX)
 * for every valid pair so <apply(x), y> == <x, adjoint(y)>.
 */
internal class ShiftDifference(
    val height: Int,
    val width: Int,
    val shiftY: Int,
    val shiftX: Int
) {
    init {
        require(height > 0 && width > 0) {
            "Input dimensions must be positive (got ${height}x${width})."
        }
        require(height.toLong() * width.toLong() <= Int.MAX_VALUE.toLong()) {
            "Input dimensions (${height}x${width}) exceed maximum supported array size."
        }
    }

    private val pixelCount: Int = height * width
    private val shiftYLong: Long = shiftY.toLong()
    private val shiftXLong: Long = shiftX.toLong()
    private val heightLong: Long = height.toLong()
    private val widthLong: Long = width.toLong()

    fun apply(input: DoubleArray): DoubleArray {
        require(input.size == pixelCount) {
            "Input size ${input.size} does not match expected $pixelCount."
        }
        val out = DoubleArray(pixelCount)
        for (i in 0 until height) {
            val ny = i.toLong() + shiftYLong
            if (ny < 0L || ny >= heightLong) continue
            val rowOffset = i * width
            val shiftedRowOffset = ny.toInt() * width
            for (j in 0 until width) {
                val nx = j.toLong() + shiftXLong
                if (nx < 0L || nx >= widthLong) continue
                val p = rowOffset + j
                val q = shiftedRowOffset + nx.toInt()
                out[p] = input[p] - input[q]
            }
        }
        return out
    }

    fun adjoint(values: DoubleArray): DoubleArray {
        require(values.size == pixelCount) {
            "Adjoint input size ${values.size} does not match expected $pixelCount."
        }
        val out = DoubleArray(pixelCount)
        for (i in 0 until height) {
            val ny = i.toLong() + shiftYLong
            if (ny < 0L || ny >= heightLong) continue
            val rowOffset = i * width
            val shiftedRowOffset = ny.toInt() * width
            for (j in 0 until width) {
                val nx = j.toLong() + shiftXLong
                if (nx < 0L || nx >= widthLong) continue
                val p = rowOffset + j
                val q = shiftedRowOffset + nx.toInt()
                val v = values[p]
                out[p] += v
                out[q] -= v
            }
        }
        return out
    }
}
