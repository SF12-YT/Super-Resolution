package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class AreaDownsample2DTest {
    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var acc = 0.0
        for (i in a.indices) acc += a[i] * b[i]
        return acc
    }

    @Test
    fun `scale 1 acts as identity on forward and adjoint`() {
        val op = AreaDownsample2D(height = 3, width = 4, scale = 1)
        val x = doubleArrayOf(
            1.0, -2.5, 3.0, 4.25,
            0.5, 6.0, -1.5, 2.0,
            -3.0, 1.25, 0.0, 5.5
        )
        val y = x.map { it * 2.0 }.toDoubleArray()

        assertArrayEquals(x, op.apply(x), 0.0)
        assertArrayEquals(y, op.adjoint(y), 0.0)
    }

    @Test
    fun `scale 2 matches exact 4x4 block averages and quarter-weight adjoint`() {
        val op = AreaDownsample2D(height = 4, width = 4, scale = 2)
        val input = DoubleArray(16) { (it + 1).toDouble() }
        val expectedForward = doubleArrayOf(
            3.5, 5.5,
            11.5, 13.5
        )
        assertArrayEquals(expectedForward, op.apply(input), 1e-12)

        val onesLr = DoubleArray(4) { 1.0 }
        val expectedAdjoint = DoubleArray(16) { 0.25 }
        assertArrayEquals(expectedAdjoint, op.adjoint(onesLr), 1e-12)
    }

    @Test
    fun `scale 4 matches hand-calculated 4x4 block average and 1 over 16 adjoint`() {
        val op = AreaDownsample2D(height = 4, width = 4, scale = 4)
        val input = DoubleArray(16) { (it + 1).toDouble() }
        assertArrayEquals(doubleArrayOf(8.5), op.apply(input), 1e-12)

        val adj = op.adjoint(doubleArrayOf(16.0))
        assertArrayEquals(DoubleArray(16) { 1.0 }, adj, 1e-12)
    }

    @Test
    fun `adjoint distributes each LR value equally across its block divided by s squared`() {
        val op = AreaDownsample2D(height = 4, width = 6, scale = 2)
        val lr = doubleArrayOf(
            4.0, -8.0, 12.0,
            0.0, 16.0, -4.0
        )
        val adj = op.adjoint(lr)
        val expected = doubleArrayOf(
            1.0, 1.0, -2.0, -2.0, 3.0, 3.0,
            1.0, 1.0, -2.0, -2.0, 3.0, 3.0,
            0.0, 0.0, 4.0, 4.0, -1.0, -1.0,
            0.0, 0.0, 4.0, 4.0, -1.0, -1.0
        )
        assertArrayEquals(expected, adj, 1e-12)
    }

    @Test
    fun `dot product identity holds across deterministic and seeded inputs`() {
        val rng = Random(42)
        for (scale in listOf(1, 2, 4)) {
            val op = AreaDownsample2D(height = 8, width = 12, scale = scale)
            val u = DoubleArray(8 * 12) { rng.nextDouble(-5.0, 5.0) }
            val v = DoubleArray((8 / scale) * (12 / scale)) { rng.nextDouble(-5.0, 5.0) }
            val lhs = dot(op.apply(u), v)
            val rhs = dot(u, op.adjoint(v))
            assertTrue(
                "Adjoint mismatch for scale=$scale: lhs=$lhs rhs=$rhs",
                abs(lhs - rhs) <= 1e-11 * maxOf(1.0, abs(lhs), abs(rhs))
            )
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non-divisible height is rejected`() {
        AreaDownsample2D(height = 5, width = 4, scale = 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non-divisible width is rejected`() {
        AreaDownsample2D(height = 4, width = 6, scale = 4)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero height is rejected`() {
        AreaDownsample2D(height = 0, width = 4, scale = 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero width is rejected`() {
        AreaDownsample2D(height = 4, width = 0, scale = 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative height is rejected`() {
        AreaDownsample2D(height = -4, width = 4, scale = 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative width is rejected`() {
        AreaDownsample2D(height = 4, width = -4, scale = 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero scale is rejected`() {
        AreaDownsample2D(height = 4, width = 4, scale = 0)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative scale is rejected`() {
        AreaDownsample2D(height = 4, width = 4, scale = -2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `oversized dimensions causing Int overflow are rejected`() {
        AreaDownsample2D(height = 100_000, width = 100_000, scale = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched forward buffer size is rejected`() {
        val op = AreaDownsample2D(height = 4, width = 4, scale = 2)
        assertEquals(2, op.outputHeight)
        assertEquals(2, op.outputWidth)
        op.apply(DoubleArray(15))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched adjoint buffer size is rejected`() {
        val op = AreaDownsample2D(height = 4, width = 4, scale = 2)
        op.adjoint(DoubleArray(3))
    }
}
