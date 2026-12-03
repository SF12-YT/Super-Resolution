package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class SeparablePSF2DTest {
    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var acc = 0.0
        for (i in a.indices) acc += a[i] * b[i]
        return acc
    }

    @Test
    fun `half-sample reflection matches expected sequence across boundaries`() {
        // Length 4 -> period 8: ..., 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, ...
        val expectedForLen4 = mapOf(
            -3L to 2,
            -2L to 1,
            -1L to 0,
            0L to 0,
            1L to 1,
            2L to 2,
            3L to 3,
            4L to 3,
            5L to 2,
            6L to 1,
            7L to 0,
            8L to 0,
            Long.MIN_VALUE to 0,
            Long.MAX_VALUE to 0
        )
        for ((idx, expected) in expectedForLen4) {
            assertArrayEquals(
                doubleArrayOf(expected.toDouble()),
                doubleArrayOf(SeparablePSF2D.reflectIndex(idx, 4).toDouble()),
                0.0
            )
        }
        // Int.MAX_VALUE (2147483647) mod 8 == 7 => 2*4 - 1 - 7 = 0.
        assertArrayEquals(
            doubleArrayOf(0.0),
            doubleArrayOf(SeparablePSF2D.reflectIndex(Int.MAX_VALUE.toLong(), 4).toDouble()),
            0.0
        )
        assertArrayEquals(
            doubleArrayOf(0.0),
            doubleArrayOf(SeparablePSF2D.reflectIndex(Int.MIN_VALUE.toLong(), 4).toDouble()),
            0.0
        )
    }

    @Test
    fun `asymmetric kernels on 2x3 grid match hand-calculated forward and adjoint`() {
        val op = SeparablePSF2D(
            height = 2,
            width = 3,
            kernelY = doubleArrayOf(0.25, 0.75, 0.0),
            kernelX = doubleArrayOf(0.0, 0.6, 0.4)
        )
        val z = doubleArrayOf(
            10.0, 20.0, 30.0,
            40.0, 50.0, 60.0
        )
        assertArrayEquals(
            doubleArrayOf(
                14.0, 24.0, 30.0,
                36.5, 46.5, 52.5
            ),
            op.apply(z),
            1e-12
        )

        val v = doubleArrayOf(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0
        )
        assertArrayEquals(
            doubleArrayOf(
                0.6, 0.55, 0.1,
                0.0, 0.45, 0.3
            ),
            op.adjoint(v),
            1e-12
        )
    }

    @Test
    fun `asymmetric kernels do not reuse forward blur as adjoint`() {
        val op = SeparablePSF2D(
            height = 2,
            width = 3,
            kernelY = doubleArrayOf(0.25, 0.75, 0.0),
            kernelX = doubleArrayOf(0.0, 0.6, 0.4)
        )
        val probe = doubleArrayOf(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0
        )
        val fwdOnProbe = op.apply(probe)
        val adjOnProbe = op.adjoint(probe)
        assertFalse(fwdOnProbe.contentEquals(adjOnProbe))
    }

    @Test
    fun `single-pixel axis and kernel radius larger than dimension fold onto same index`() {
        val op = SeparablePSF2D(
            height = 1,
            width = 2,
            kernelY = doubleArrayOf(0.1, 0.2, 0.3, 0.25, 0.15),
            kernelX = doubleArrayOf(0.2, 0.8, 0.0)
        )
        val z = doubleArrayOf(10.0, 20.0)
        assertArrayEquals(doubleArrayOf(10.0, 18.0), op.apply(z), 1e-12)

        val v = doubleArrayOf(3.0, 5.0)
        assertArrayEquals(doubleArrayOf(4.0, 4.0), op.adjoint(v), 1e-12)
        assertTrue(abs(dot(op.apply(z), v) - dot(z, op.adjoint(v))) <= 1e-12)
    }

    @Test
    fun `normalized kernels preserve constant images across non-square shapes`() {
        val op = SeparablePSF2D(
            height = 3,
            width = 5,
            kernelY = doubleArrayOf(0.1, 0.2, 0.3, 0.25, 0.15),
            kernelX = doubleArrayOf(0.35, 0.65, 0.0)
        )
        val constant = DoubleArray(15) { -4.5 }
        assertArrayEquals(constant, op.apply(constant), 1e-12)
    }

    @Test
    fun `dot product identity holds with negative and zero kernel weights`() {
        val rng = Random(99)
        val op = SeparablePSF2D(
            height = 4,
            width = 5,
            kernelY = doubleArrayOf(-0.5, 0.0, 1.25, 0.0, -0.25),
            kernelX = doubleArrayOf(0.0, -0.8, 1.5, -0.3, 0.0)
        )
        val u = DoubleArray(20) { rng.nextDouble(-5.0, 5.0) }
        val v = DoubleArray(20) { rng.nextDouble(-5.0, 5.0) }
        val lhs = dot(op.apply(u), v)
        val rhs = dot(u, op.adjoint(v))
        assertTrue(
            "Adjoint mismatch with signed/zero taps: lhs=$lhs rhs=$rhs",
            abs(lhs - rhs) <= 1e-11 * maxOf(1.0, abs(lhs), abs(rhs))
        )
    }

    @Test
    fun `dot product identity holds across asymmetric and non-square configurations`() {
        val rng = Random(2026)
        val cases = listOf(
            Triple(1, 1, Pair(doubleArrayOf(1.0), doubleArrayOf(1.0))),
            Triple(3, 4, Pair(doubleArrayOf(0.15, 0.55, 0.30), doubleArrayOf(-0.2, 0.7, 0.5))),
            Triple(5, 3, Pair(doubleArrayOf(0.4, 0.1, 0.2, 0.05, 0.25), doubleArrayOf(0.25, 0.5, 0.25)))
        )
        for ((h, w, kernels) in cases) {
            val op = SeparablePSF2D(h, w, kernels.first, kernels.second)
            val u = DoubleArray(h * w) { rng.nextDouble(-5.0, 5.0) }
            val v = DoubleArray(h * w) { rng.nextDouble(-5.0, 5.0) }
            val lhs = dot(op.apply(u), v)
            val rhs = dot(u, op.adjoint(v))
            assertTrue(
                "Adjoint mismatch for ${h}x$w: lhs=$lhs rhs=$rhs",
                abs(lhs - rhs) <= 1e-11 * maxOf(1.0, abs(lhs), abs(rhs))
            )
        }
    }

    @Test
    fun `mutating constructor or copied kernel arrays does not alter operator behaviour`() {
        val ky = doubleArrayOf(0.25, 0.75, 0.0)
        val kx = doubleArrayOf(0.0, 0.6, 0.4)
        val op = SeparablePSF2D(2, 3, ky, kx)
        val z = doubleArrayOf(10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        val v = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        val expectedFwd = op.apply(z)
        val expectedAdj = op.adjoint(v)

        ky[0] = 999.0
        kx[1] = -999.0
        assertArrayEquals(expectedFwd, op.apply(z), 0.0)
        assertArrayEquals(expectedAdj, op.adjoint(v), 0.0)

        val copiedY = op.copyKernelY()
        val copiedX = op.copyKernelX()
        copiedY[1] = -123.0
        copiedX[2] = 456.0
        assertArrayEquals(expectedFwd, op.apply(z), 0.0)
        assertArrayEquals(expectedAdj, op.adjoint(v), 0.0)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero height is rejected`() {
        SeparablePSF2D(0, 4, doubleArrayOf(1.0), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero width is rejected`() {
        SeparablePSF2D(4, 0, doubleArrayOf(1.0), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative height is rejected`() {
        SeparablePSF2D(-2, 4, doubleArrayOf(1.0), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative width is rejected`() {
        SeparablePSF2D(4, -3, doubleArrayOf(1.0), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `even kernel length is rejected`() {
        SeparablePSF2D(4, 4, doubleArrayOf(0.5, 0.5), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `empty kernel is rejected`() {
        SeparablePSF2D(4, 4, doubleArrayOf(), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non-finite kernel value is rejected`() {
        SeparablePSF2D(4, 4, doubleArrayOf(Double.NaN), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `oversized dimensions causing Int overflow are rejected`() {
        SeparablePSF2D(100_000, 100_000, doubleArrayOf(1.0), doubleArrayOf(1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched forward buffer size is rejected`() {
        val op = SeparablePSF2D(2, 3, doubleArrayOf(1.0), doubleArrayOf(1.0))
        op.apply(DoubleArray(5))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched adjoint buffer size is rejected`() {
        val op = SeparablePSF2D(2, 3, doubleArrayOf(1.0), doubleArrayOf(1.0))
        op.adjoint(DoubleArray(7))
    }
}
