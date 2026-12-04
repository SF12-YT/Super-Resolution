package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class ExperimentalMultiFrameConjugateGradientTest {
    private fun field(dx: Float, dy: Float): SrMotionField =
        SrMotionField(
            sourceWidth = 4, sourceHeight = 4, previewWidth = 4, previewHeight = 4,
            originX = 0f, originY = 0f, spacingX = 1f, spacingY = 1f,
            columns = 1, rows = 1,
            dxPreview = floatArrayOf(dx), dyPreview = floatArrayOf(dy),
            confidenceValues = floatArrayOf(1f)
        )

    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        var sum = 0.0
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }

    @Test
    fun `normal operator is symmetric and positive semidefinite`() {
        val fields = listOf(field(0f, 0f), field(0.25f, -0.125f), field(-0.2f, 0.15f))
        val harness = ExperimentalMultiFrameSolverHarness(
            fields, List(fields.size) { DoubleArray(16) }, 2
        )
        val random = Random(901)
        val u = DoubleArray(64) { random.nextDouble(-1.0, 1.0) }
        val v = DoubleArray(64) { random.nextDouble(-1.0, 1.0) }
        val hu = harness.applyNormalOperator(u)
        val hv = harness.applyNormalOperator(v)
        val lhs = dot(u, hv)
        val rhs = dot(hu, v)
        assertTrue(abs(lhs - rhs) < 1e-11 * maxOf(1.0, abs(lhs), abs(rhs)))
        assertTrue(dot(u, hu) >= -1e-12)
    }

    @Test
    fun `converges on an exactly representable single frame quadratic`() {
        val field = field(0f, 0f)
        val generator = ExperimentalMultiFrameSolverHarness(
            listOf(field), listOf(DoubleArray(16)), 2
        )
        val truth = DoubleArray(64) { (it % 13 - 6.0) / 5.0 }
        val observation = generator.predict(0, truth)
        val harness = ExperimentalMultiFrameSolverHarness(listOf(field), listOf(observation), 2)

        val result = ExperimentalMultiFrameConjugateGradient(harness).solve(
            DoubleArray(64), maxIterations = 10,
            relativeGradientTolerance = 1e-10, absoluteGradientTolerance = 1e-12
        )

        assertTrue("termination=${result.termination}", result.converged)
        assertTrue(result.iterations in 1..2)
        assertTrue(result.finalObjective < result.initialObjective)
        assertTrue(result.finalObjective < 1e-24)
        assertTrue(result.finalGradientNorm < result.initialGradientNorm)
        assertTrue(result.history.zipWithNext().all { (a, b) ->
            b.objective <= a.objective + 128.0 * Math.ulp(maxOf(1.0, abs(a.objective)))
        })
    }

    @Test
    fun `multi frame solve is deterministic and objective is nonincreasing`() {
        val fields = listOf(field(0f, 0f), field(0.25f, -0.125f), field(-0.2f, 0.15f))
        val generator = ExperimentalMultiFrameSolverHarness(
            fields, List(fields.size) { DoubleArray(16) }, 2
        )
        val random = Random(61204)
        val truth = DoubleArray(64) { random.nextDouble(-0.8, 0.8) }
        val observations = fields.indices.map { generator.predict(it, truth) }
        val harness = ExperimentalMultiFrameSolverHarness(fields, observations, 2)
        val initial = DoubleArray(64) { (it % 9 - 4.0) / 17.0 }
        val optimizer = ExperimentalMultiFrameConjugateGradient(harness)

        val first = optimizer.solve(initial, maxIterations = 100, relativeGradientTolerance = 1e-9)
        val second = optimizer.solve(initial, maxIterations = 100, relativeGradientTolerance = 1e-9)

        assertArrayEquals(first.solution, second.solution, 0.0)
        assertEquals(first.termination, second.termination)
        assertEquals(first.iterations, second.iterations)
        assertEquals(first.history.map { it.objective }, second.history.map { it.objective })
        assertTrue(first.finalObjective < first.initialObjective)
        assertTrue(first.finalGradientNorm < first.initialGradientNorm)
        assertTrue(first.history.zipWithNext().all { (a, b) ->
            b.objective <= a.objective + 128.0 * Math.ulp(maxOf(1.0, abs(a.objective)))
        })
        assertTrue(first.history.all { it.objective.isFinite() && it.gradientNorm.isFinite() &&
            it.stepSize.isFinite() })
    }

    @Test
    fun `already stationary initial estimate converges without iterations`() {
        val field = field(0f, 0f)
        val harness = ExperimentalMultiFrameSolverHarness(
            listOf(field), listOf(DoubleArray(16)), 2
        )
        val result = ExperimentalMultiFrameConjugateGradient(harness).solve(DoubleArray(64))
        assertTrue(result.converged)
        assertEquals(0, result.iterations)
        assertEquals(0.0, result.initialObjective, 0.0)
        assertEquals(0.0, result.finalGradientNorm, 0.0)
    }

    @Test
    fun `invalid inputs and tolerances are rejected`() {
        val harness = ExperimentalMultiFrameSolverHarness(
            listOf(field(0f, 0f)), listOf(DoubleArray(16)), 2
        )
        val optimizer = ExperimentalMultiFrameConjugateGradient(harness)
        try {
            optimizer.solve(DoubleArray(63))
            throw AssertionError("dimension mismatch accepted")
        } catch (_: IllegalArgumentException) { }
        try {
            optimizer.solve(DoubleArray(64), maxIterations = 0)
            throw AssertionError("zero iteration limit accepted")
        } catch (_: IllegalArgumentException) { }
        try {
            optimizer.solve(DoubleArray(64), relativeGradientTolerance = 0.0,
                absoluteGradientTolerance = 0.0)
            throw AssertionError("zero tolerances accepted")
        } catch (_: IllegalArgumentException) { }
        val nonfinite = DoubleArray(64)
        nonfinite[5] = Double.NaN
        try {
            optimizer.solve(nonfinite)
            throw AssertionError("nonfinite initial estimate accepted")
        } catch (_: IllegalArgumentException) { }
    }
}
