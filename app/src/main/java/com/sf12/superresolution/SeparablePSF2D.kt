package com.sf12.superresolution

/**
 * Standalone 2D separable PSF blur operator H(Z) = K_y * Z * K_x^T and exact
 * discrete adjoint H^T(V) = K_y^T * V * K_x using half-sample symmetric
 * reflection with edge duplication, implemented via tap-based gather and
 * scatter accumulation without dense axis matrices.
 */
internal class SeparablePSF2D(
    val height: Int,
    val width: Int,
    kernelY: DoubleArray,
    kernelX: DoubleArray
) {
    init {
        require(height > 0 && width > 0) {
            "Image dimensions must be positive (got ${height}x$width)."
        }
        require(height.toLong() * width.toLong() <= Int.MAX_VALUE.toLong()) {
            "Image dimensions (${height}x$width) exceed maximum supported array size."
        }
        require(kernelY.isNotEmpty() && kernelY.size % 2 == 1) {
            "Vertical kernel must be nonempty and odd-length (got size ${kernelY.size})."
        }
        require(kernelX.isNotEmpty() && kernelX.size % 2 == 1) {
            "Horizontal kernel must be nonempty and odd-length (got size ${kernelX.size})."
        }
        require(kernelY.all { it.isFinite() }) {
            "Vertical kernel must contain only finite values."
        }
        require(kernelX.all { it.isFinite() }) {
            "Horizontal kernel must contain only finite values."
        }
    }

    private val ky: DoubleArray = kernelY.copyOf()
    private val kx: DoubleArray = kernelX.copyOf()
    private val pixelCount: Int = height * width
    private val radiusY: Int = ky.size / 2
    private val radiusX: Int = kx.size / 2

    fun copyKernelY(): DoubleArray = ky.copyOf()

    fun copyKernelX(): DoubleArray = kx.copyOf()

    fun apply(input: DoubleArray): DoubleArray {
        require(input.size == pixelCount) {
            "Input size ${input.size} does not match expected $pixelCount."
        }

        // 1. Vertical gather pass: temp[i, j] = sum_dy ky[dy + ry] * input[reflect(i + dy, H), j].
        val temp = DoubleArray(pixelCount)
        for (i in 0 until height) {
            val iLong = i.toLong()
            val outRow = i * width
            for (ty in ky.indices) {
                val weightY = ky[ty]
                if (weightY == 0.0) continue
                val offsetY = (ty - radiusY).toLong()
                val srcRow = reflectIndex(iLong + offsetY, height) * width
                for (j in 0 until width) {
                    temp[outRow + j] += weightY * input[srcRow + j]
                }
            }
        }

        // 2. Horizontal gather pass: out[i, j] = sum_dx kx[dx + rx] * temp[i, reflect(j + dx, W)].
        val out = DoubleArray(pixelCount)
        for (i in 0 until height) {
            val rowOffset = i * width
            for (j in 0 until width) {
                val jLong = j.toLong()
                var acc = 0.0
                for (tx in kx.indices) {
                    val weightX = kx[tx]
                    if (weightX == 0.0) continue
                    val offsetX = (tx - radiusX).toLong()
                    val srcCol = reflectIndex(jLong + offsetX, width)
                    acc += weightX * temp[rowOffset + srcCol]
                }
                out[rowOffset + j] = acc
            }
        }
        return out
    }

    fun adjoint(values: DoubleArray): DoubleArray {
        require(values.size == pixelCount) {
            "Adjoint input size ${values.size} does not match expected $pixelCount."
        }

        // 1. Horizontal scatter pass (transpose of horizontal gather).
        // Scatter kx[dx + rx] * values[i, j] to [i, reflect(j + dx, W)].
        val horizScatter = DoubleArray(pixelCount)
        for (i in 0 until height) {
            val rowOffset = i * width
            for (j in 0 until width) {
                val v = values[rowOffset + j]
                if (v == 0.0) continue
                val jLong = j.toLong()
                for (tx in kx.indices) {
                    val weightX = kx[tx]
                    if (weightX == 0.0) continue
                    val offsetX = (tx - radiusX).toLong()
                    val dstCol = reflectIndex(jLong + offsetX, width)
                    horizScatter[rowOffset + dstCol] += weightX * v
                }
            }
        }

        // 2. Vertical scatter pass (transpose of vertical gather).
        // Scatter ky[dy + ry] * horizScatter[i, j] to [reflect(i + dy, H), j].
        val out = DoubleArray(pixelCount)
        for (i in 0 until height) {
            val iLong = i.toLong()
            val inRow = i * width
            for (ty in ky.indices) {
                val weightY = ky[ty]
                if (weightY == 0.0) continue
                val offsetY = (ty - radiusY).toLong()
                val dstRow = reflectIndex(iLong + offsetY, height) * width
                for (j in 0 until width) {
                    out[dstRow + j] += weightY * horizScatter[inRow + j]
                }
            }
        }
        return out
    }

    companion object {
        internal fun reflectIndex(index: Long, length: Int): Int {
            require(length > 0) { "Axis length must be positive (got $length)." }
            val nLong = length.toLong()
            val period = 2L * nLong
            val mod = index % period
            val r = if (mod < 0L) mod + period else mod
            return if (r < nLong) r.toInt() else (period - 1L - r).toInt()
        }
    }
}
