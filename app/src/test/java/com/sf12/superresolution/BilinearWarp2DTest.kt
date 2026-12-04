package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class BilinearWarp2DTest {
    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }

    @Test
    fun `forward and transpose match an explicit sparse matrix at interior and boundaries`() {
        val op = BilinearWarp2D(
            sourceHeight = 2,
            sourceWidth = 2,
            outputHeight = 1,
            outputWidth = 4,
            sourceY = doubleArrayOf(0.5, -0.25, 1.25, -1.2),
            sourceX = doubleArrayOf(0.5, 0.25, 1.25, 3.4)
        )
        val input = doubleArrayOf(1.0, 2.0, 3.0, 4.0)

        // Rows of W:
        // [1/4, 1/4, 1/4, 1/4]
        // [9/16, 3/16, 0, 0]
        // [0, 0, 0, 9/16]
        // [0, 0, 0, 0]
        assertArrayEquals(
            doubleArrayOf(2.5, 0.9375, 2.25, 0.0),
            op.apply(input),
            1e-14
        )

        // W^T * [2, 4, 8, 16]
        assertArrayEquals(
            doubleArrayOf(2.75, 1.25, 0.5, 5.0),
            op.adjoint(doubleArrayOf(2.0, 4.0, 8.0, 16.0)),
            1e-14
        )
    }

    @Test
    fun `out of bounds taps are zero and surviving weights are not renormalised`() {
        val op = BilinearWarp2D(
            sourceHeight = 2,
            sourceWidth = 2,
            outputHeight = 1,
            outputWidth = 2,
            sourceY = doubleArrayOf(-0.25, -4.0),
            sourceX = doubleArrayOf(0.25, 0.5)
        )
        assertArrayEquals(doubleArrayOf(0.75, 0.0), op.apply(DoubleArray(4) { 1.0 }), 1e-14)
        assertArrayEquals(doubleArrayOf(0.75, 0.0), op.supportCoverage(), 1e-14)
        assertArrayEquals(booleanArrayOf(true, false), op.supportMask())
    }

    @Test
    fun `coordinates are copied and fixed for both forward and transpose`() {
        val y = doubleArrayOf(0.25)
        val x = doubleArrayOf(0.75)
        val op = BilinearWarp2D(2, 2, 1, 1, y, x)
        val before = op.apply(doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        y[0] = 100.0
        x[0] = 100.0
        assertArrayEquals(before, op.apply(doubleArrayOf(1.0, 2.0, 3.0, 4.0)), 0.0)
        assertArrayEquals(doubleArrayOf(1.0, 2.0, 3.0, 4.0).map { it * 0.1875 }.toDoubleArray(),
            op.adjoint(doubleArrayOf(1.0)), 1e-14)
    }

    @Test
    fun `dot product identity holds for seeded fractional and out of bounds mappings`() {
        val rng = Random(20261204)
        val configurations = listOf(
            Triple(1, 1, 1 to 1),
            Triple(2, 3, 3 to 4),
            Triple(5, 7, 4 to 6),
            Triple(8, 5, 7 to 3)
        )
        for ((sourceHeight, sourceWidth, outputShape) in configurations) {
            val (outputHeight, outputWidth) = outputShape
            val count = outputHeight * outputWidth
            val mapY = DoubleArray(count) { rng.nextDouble(-1.5, sourceHeight + 0.5) }
            val mapX = DoubleArray(count) { rng.nextDouble(-1.5, sourceWidth + 0.5) }
            val op = BilinearWarp2D(sourceHeight, sourceWidth, outputHeight, outputWidth, mapY, mapX)
            val source = DoubleArray(sourceHeight * sourceWidth) { rng.nextDouble(-5.0, 5.0) }
            val target = DoubleArray(count) { rng.nextDouble(-5.0, 5.0) }
            val lhs = dot(op.apply(source), target)
            val rhs = dot(source, op.adjoint(target))
            assertTrue(
                "Adjoint mismatch for source ${sourceHeight}x$sourceWidth and output ${outputHeight}x$outputWidth: lhs=$lhs rhs=$rhs",
                abs(lhs - rhs) <= 2e-13 * maxOf(1.0, abs(lhs), abs(rhs))
            )
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non positive source dimensions are rejected`() {
        BilinearWarp2D(0, 2, 1, 1, doubleArrayOf(0.0), doubleArrayOf(0.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non positive output dimensions are rejected`() {
        BilinearWarp2D(2, 2, 0, 1, doubleArrayOf(), doubleArrayOf())
    }

    @Test(expected = IllegalArgumentException::class)
    fun `coordinate array length mismatch is rejected`() {
        BilinearWarp2D(2, 2, 1, 2, doubleArrayOf(0.0), doubleArrayOf(0.0, 1.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non finite coordinates are rejected`() {
        BilinearWarp2D(2, 2, 1, 1, doubleArrayOf(Double.NaN), doubleArrayOf(0.0))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched forward buffer is rejected`() {
        BilinearWarp2D(2, 2, 1, 1, doubleArrayOf(0.0), doubleArrayOf(0.0)).apply(DoubleArray(3))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched adjoint buffer is rejected`() {
        BilinearWarp2D(2, 2, 1, 1, doubleArrayOf(0.0), doubleArrayOf(0.0)).adjoint(DoubleArray(2))
    }
}
