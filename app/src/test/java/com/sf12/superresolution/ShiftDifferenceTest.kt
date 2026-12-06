package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class ShiftDifferenceTest {
    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var acc = 0.0
        for (i in a.indices) acc += a[i] * b[i]
        return acc
    }

    @Test
    fun `positive horizontal shift matches expected forward and adjoint on 2x3 grid`() {
        val op = ShiftDifference(height = 2, width = 3, shiftY = 0, shiftX = 1)
        val x = doubleArrayOf(
            10.0, 20.0, 30.0,
            40.0, 50.0, 60.0
        )
        assertArrayEquals(
            doubleArrayOf(-10.0, -10.0, 0.0, -10.0, -10.0, 0.0),
            op.apply(x),
            1e-12
        )

        val v = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        assertArrayEquals(
            doubleArrayOf(1.0, 1.0, -2.0, 4.0, 1.0, -5.0),
            op.adjoint(v),
            1e-12
        )
    }

    @Test
    fun `negative horizontal shift matches expected forward and adjoint on 2x3 grid`() {
        val op = ShiftDifference(height = 2, width = 3, shiftY = 0, shiftX = -1)
        val x = doubleArrayOf(
            10.0, 20.0, 30.0,
            40.0, 50.0, 60.0
        )
        assertArrayEquals(
            doubleArrayOf(0.0, 10.0, 10.0, 0.0, 10.0, 10.0),
            op.apply(x),
            1e-12
        )

        val v = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        assertArrayEquals(
            doubleArrayOf(-2.0, -1.0, 3.0, -5.0, -1.0, 6.0),
            op.adjoint(v),
            1e-12
        )
    }

    @Test
    fun `vertical and negative vertical shifts match expected forward and adjoint`() {
        val down = ShiftDifference(height = 2, width = 3, shiftY = 1, shiftX = 0)
        val x = doubleArrayOf(
            10.0, 20.0, 30.0,
            40.0, 50.0, 60.0
        )
        assertArrayEquals(
            doubleArrayOf(-30.0, -30.0, -30.0, 0.0, 0.0, 0.0),
            down.apply(x),
            1e-12
        )
        val v = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        assertArrayEquals(
            doubleArrayOf(1.0, 2.0, 3.0, -1.0, -2.0, -3.0),
            down.adjoint(v),
            1e-12
        )

        val up = ShiftDifference(height = 2, width = 3, shiftY = -1, shiftX = 0)
        assertArrayEquals(
            doubleArrayOf(0.0, 0.0, 0.0, 30.0, 30.0, 30.0),
            up.apply(x),
            1e-12
        )
        assertArrayEquals(
            doubleArrayOf(-4.0, -5.0, -6.0, 4.0, 5.0, 6.0),
            up.adjoint(v),
            1e-12
        )
    }

    @Test
    fun `diagonal shifts match expected forward and adjoint`() {
        val diagDownRight = ShiftDifference(height = 2, width = 3, shiftY = 1, shiftX = 1)
        val x = doubleArrayOf(
            10.0, 20.0, 30.0,
            40.0, 50.0, 60.0
        )
        assertArrayEquals(
            doubleArrayOf(-40.0, -40.0, 0.0, 0.0, 0.0, 0.0),
            diagDownRight.apply(x),
            1e-12
        )
        val v = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        assertArrayEquals(
            doubleArrayOf(1.0, 2.0, 0.0, 0.0, -1.0, -2.0),
            diagDownRight.adjoint(v),
            1e-12
        )
    }

    @Test
    fun `zero image and constant image produce zeros on valid overlap`() {
        val op = ShiftDifference(height = 3, width = 4, shiftY = 1, shiftX = -1)
        assertArrayEquals(DoubleArray(12), op.apply(DoubleArray(12)), 1e-12)
        assertArrayEquals(DoubleArray(12), op.adjoint(DoubleArray(12)), 1e-12)

        val constant = DoubleArray(12) { 7.25 }
        assertArrayEquals(DoubleArray(12), op.apply(constant), 1e-12)
    }

    @Test
    fun `out-of-range and extreme offsets produce zero forward and adjoint arrays`() {
        val x = doubleArrayOf(10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
        val v = doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        val shifts = listOf(
            Pair(2, 0),
            Pair(0, -3),
            Pair(Int.MAX_VALUE, Int.MAX_VALUE),
            Pair(Int.MIN_VALUE, Int.MIN_VALUE)
        )
        for ((sy, sx) in shifts) {
            val op = ShiftDifference(height = 2, width = 3, shiftY = sy, shiftX = sx)
            assertArrayEquals("Failed forward for shift=($sy, $sx)", DoubleArray(6), op.apply(x), 1e-12)
            assertArrayEquals("Failed adjoint for shift=($sy, $sx)", DoubleArray(6), op.adjoint(v), 1e-12)
        }
    }

    @Test
    fun `dot product identity holds across positive, negative, and diagonal shifts`() {
        val rng = Random(123)
        val shifts = listOf(
            Pair(0, 0),
            Pair(0, 1),
            Pair(0, -1),
            Pair(1, 0),
            Pair(-1, 0),
            Pair(1, 1),
            Pair(-1, 2),
            Pair(2, -1)
        )
        for ((sy, sx) in shifts) {
            val op = ShiftDifference(height = 6, width = 8, shiftY = sy, shiftX = sx)
            val u = DoubleArray(48) { rng.nextDouble(-5.0, 5.0) }
            val v = DoubleArray(48) { rng.nextDouble(-5.0, 5.0) }
            val lhs = dot(op.apply(u), v)
            val rhs = dot(u, op.adjoint(v))
            assertTrue(
                "Adjoint mismatch for shift=($sy, $sx): lhs=$lhs rhs=$rhs",
                abs(lhs - rhs) <= 1e-11 * maxOf(1.0, abs(lhs), abs(rhs))
            )
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero height is rejected`() {
        ShiftDifference(height = 0, width = 4, shiftY = 0, shiftX = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `zero width is rejected`() {
        ShiftDifference(height = 4, width = 0, shiftY = 0, shiftX = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative height is rejected`() {
        ShiftDifference(height = -2, width = 4, shiftY = 0, shiftX = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `negative width is rejected`() {
        ShiftDifference(height = 4, width = -3, shiftY = 0, shiftX = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `oversized dimensions causing Int overflow are rejected`() {
        ShiftDifference(height = 100_000, width = 100_000, shiftY = 0, shiftX = 1)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched forward input size is rejected`() {
        val op = ShiftDifference(height = 2, width = 3, shiftY = 0, shiftX = 1)
        op.apply(DoubleArray(5))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched adjoint input size is rejected`() {
        val op = ShiftDifference(height = 2, width = 3, shiftY = 0, shiftX = 1)
        op.adjoint(DoubleArray(7))
    }
}
