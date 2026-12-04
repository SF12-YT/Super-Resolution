package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class FrameForwardOperatorTest {
    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }

    private fun makeOperator(height: Int, width: Int, shiftY: Double, shiftX: Double): FrameForwardOperator {
        require(height % 2 == 0 && width % 2 == 0)
        val mapY = DoubleArray(height * width) { index ->
            val y = index / width
            y.toDouble() + shiftY
        }
        val mapX = DoubleArray(height * width) { index ->
            val x = index % width
            x.toDouble() + shiftX
        }
        val warp = BilinearWarp2D(height, width, height, width, mapY, mapX)
        val psf = SeparablePSF2D(
            height,
            width,
            doubleArrayOf(0.25, 0.5, 0.25),
            doubleArrayOf(0.2, 0.6, 0.2)
        )
        val downsample = AreaDownsample2D(height, width, 2)
        return FrameForwardOperator(warp, psf, downsample)
    }

    @Test
    fun `forward and adjoint equal explicit operator composition in exact order`() {
        val height = 4
        val width = 6
        val warp = BilinearWarp2D(
            height, width, height, width,
            DoubleArray(height * width) { it / width + 0.25 },
            DoubleArray(height * width) { it % width + 0.4 }
        )
        val psf = SeparablePSF2D(height, width, doubleArrayOf(0.25, 0.5, 0.25), doubleArrayOf(0.2, 0.6, 0.2))
        val downsample = AreaDownsample2D(height, width, 2)
        val composed = FrameForwardOperator(warp, psf, downsample)
        val x = DoubleArray(height * width) { (it - 7).toDouble() / 9.0 }
        val y = DoubleArray(downsample.outputHeight * downsample.outputWidth) { (it + 1).toDouble() / 5.0 }

        assertArrayEquals(
            downsample.apply(psf.apply(warp.apply(x))),
            composed.apply(x),
            0.0
        )
        assertArrayEquals(
            warp.adjoint(psf.adjoint(downsample.adjoint(y))),
            composed.adjoint(y),
            0.0
        )
    }

    @Test
    fun `composed dot product identity holds across grids and fractional shifts`() {
        val rng = Random(20261204)
        val cases = listOf(
            Triple(2, 2, 0.0 to 0.0),
            Triple(4, 6, 0.25 to -0.4),
            Triple(6, 8, -0.35 to 0.6),
            Triple(8, 4, 0.7 to -0.2)
        )
        for ((height, width, shift) in cases) {
            val op = makeOperator(height, width, shift.first, shift.second)
            val x = DoubleArray(height * width) { rng.nextDouble(-2.0, 2.0) }
            val y = DoubleArray(op.outputHeight * op.outputWidth) { rng.nextDouble(-2.0, 2.0) }
            val lhs = dot(op.apply(x), y)
            val rhs = dot(x, op.adjoint(y))
            assertTrue(
                "Composed adjoint mismatch at ${height}x${width}: lhs=$lhs rhs=$rhs",
                abs(lhs - rhs) <= 5e-13 * maxOf(1.0, abs(lhs), abs(rhs))
            )
        }
    }

    @Test
    fun `adjoint is the finite difference gradient of quadratic data objective`() {
        val op = makeOperator(6, 8, 0.35, -0.45)
        val rng = Random(78123)
        val x = DoubleArray(op.sourceHeight * op.sourceWidth) { rng.nextDouble(-1.0, 1.0) }
        val b = DoubleArray(op.outputHeight * op.outputWidth) { rng.nextDouble(-1.0, 1.0) }
        val direction = DoubleArray(x.size) { rng.nextDouble(-1.0, 1.0) }
        val residual = DoubleArray(b.size) { i -> op.apply(x)[i] - b[i] }
        val gradient = op.adjoint(residual)
        val analytic = dot(gradient, direction)

        fun objective(candidate: DoubleArray): Double {
            val predicted = op.apply(candidate)
            var sum = 0.0
            for (i in predicted.indices) {
                val error = predicted[i] - b[i]
                sum += 0.5 * error * error
            }
            return sum
        }

        val epsilon = 1e-6
        val plus = DoubleArray(x.size) { x[it] + epsilon * direction[it] }
        val minus = DoubleArray(x.size) { x[it] - epsilon * direction[it] }
        val numeric = (objective(plus) - objective(minus)) / (2.0 * epsilon)
        assertEquals(analytic, numeric, 2e-8 * maxOf(1.0, abs(analytic), abs(numeric)))
    }

    @Test
    fun `zero extension at warp boundary is preserved through composition`() {
        val height = 4
        val width = 4
        val mapY = DoubleArray(height * width) { -0.25 }
        val mapX = DoubleArray(height * width) { -0.25 }
        val warp = BilinearWarp2D(height, width, height, width, mapY, mapX)
        val psf = SeparablePSF2D(height, width, doubleArrayOf(0.25, 0.5, 0.25), doubleArrayOf(0.25, 0.5, 0.25))
        val downsample = AreaDownsample2D(height, width, 2)
        val op = FrameForwardOperator(warp, psf, downsample)
        val allOnes = DoubleArray(height * width) { 1.0 }
        val warped = warp.apply(allOnes)
        assertArrayEquals(DoubleArray(height * width) { 0.5625 }, warped, 1e-14)
        assertArrayEquals(downsample.apply(psf.apply(warped)), op.apply(allOnes), 0.0)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `PSF grid mismatch is rejected`() {
        FrameForwardOperator(
            BilinearWarp2D(4, 4, 4, 4, DoubleArray(16), DoubleArray(16)),
            SeparablePSF2D(2, 4, doubleArrayOf(1.0), doubleArrayOf(1.0)),
            AreaDownsample2D(4, 4, 2)
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun `downsample grid mismatch is rejected`() {
        FrameForwardOperator(
            BilinearWarp2D(4, 4, 4, 4, DoubleArray(16), DoubleArray(16)),
            SeparablePSF2D(4, 4, doubleArrayOf(1.0), doubleArrayOf(1.0)),
            AreaDownsample2D(2, 4, 2)
        )
    }
}
