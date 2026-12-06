package com.sf12.superresolution

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class ExperimentalMultiFrameSolverHarnessTest {
    private fun field(dx: Float, dy: Float): SrMotionField =
        SrMotionField(
            sourceWidth = 4, sourceHeight = 4, previewWidth = 4, previewHeight = 4,
            originX = 0f, originY = 0f, spacingX = 1f, spacingY = 1f,
            columns = 1, rows = 1,
            dxPreview = floatArrayOf(dx), dyPreview = floatArrayOf(dy),
            confidenceValues = floatArrayOf(1f)
        )

    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        require(a.size == b.size)
        var result = 0.0
        for (i in a.indices) result += a[i] * b[i]
        return result
    }

    private fun assertClose(actual: Double, expected: Double, tolerance: Double, message: String) {
        assertTrue("$message: actual=$actual expected=$expected tolerance=$tolerance",
            abs(actual - expected) <= tolerance)
    }

    private fun makeHarness(): ExperimentalMultiFrameSolverHarness {
        val fields = listOf(field(0f, 0f), field(0.25f, -0.125f), field(-0.2f, 0.15f))
        val observations = listOf(
            DoubleArray(16) { (it - 7.0) / 11.0 },
            DoubleArray(16) { (it % 5 - 2.0) / 7.0 },
            DoubleArray(16) { (3.0 - it % 7) / 9.0 }
        )
        return ExperimentalMultiFrameSolverHarness(fields, observations, 2)
    }

    @Test
    fun `identity PSF predictions equal explicit warp then area downsample`() {
        val fields = listOf(field(0f, 0f), field(0.25f, -0.125f), field(-0.2f, 0.15f))
        val observations = List(fields.size) { DoubleArray(16) }
        val harness = ExperimentalMultiFrameSolverHarness(fields, observations, 2)
        val latent = DoubleArray(harness.latentHeight * harness.latentWidth) { (it - 20.0) / 31.0 }
        val downsample = AreaDownsample2D(harness.latentHeight, harness.latentWidth, 2)
        for (frame in fields.indices) {
            val warp = SrMotionWarpGrid.fromMotionField(fields[frame], 2).asBilinearWarp()
            val expected = downsample.apply(warp.apply(latent))
            assertArrayEquals(expected, harness.predict(frame, latent), 0.0)
            assertEquals(harness.observationHeight * harness.observationWidth, expected.size)
            assertTrue(expected.all { it.isFinite() })
        }
    }

    @Test
    fun `adjoint parity matrix covers frame counts scales and every motion class`() {
        val motion = listOf(0f to 0f, 1f to -1f, 0.25f to -0.375f)
        for (scale in listOf(2, 3)) {
            for (frameCount in listOf(1, 2, 3, 5)) {
                for ((motionIndex, displacement) in motion.withIndex()) {
                    val fields = List(frameCount) { field(displacement.first, displacement.second) }
                    val observations = List(frameCount) { frame ->
                        DoubleArray(16) { i -> ((i * 7 + frame * 3) % 19 - 9.0) / 13.0 }
                    }
                    val harness = ExperimentalMultiFrameSolverHarness(fields, observations, scale)
                    val random = Random(1000 + scale * 100 + frameCount * 10 + motionIndex)
                    val latent = DoubleArray(harness.latentHeight * harness.latentWidth) {
                        random.nextDouble(-1.0, 1.0)
                    }
                    var aggregateLhs = 0.0
                    val aggregateAdjoint = DoubleArray(latent.size)
                    for (frame in 0 until frameCount) {
                        val y = DoubleArray(16) { random.nextDouble(-1.0, 1.0) }
                        val forward = harness.predict(frame, latent)
                        val adjoint = harness.applyFrameAdjoint(frame, y)
                        val lhs = dot(forward, y)
                        val rhs = dot(latent, adjoint)
                        assertClose(lhs, rhs, 5e-12 * maxOf(1.0, abs(lhs), abs(rhs)),
                            "Per-frame parity scale=$scale frames=$frameCount motion=$motionIndex frame=$frame")
                        aggregateLhs += lhs
                        for (i in aggregateAdjoint.indices) aggregateAdjoint[i] += adjoint[i]
                    }
                    val aggregateRhs = dot(latent, aggregateAdjoint)
                    assertClose(aggregateLhs, aggregateRhs,
                        1e-11 * maxOf(1.0, abs(aggregateLhs), abs(aggregateRhs)),
                        "Multi-frame parity scale=$scale frames=$frameCount motion=$motionIndex")
                }
            }
        }
    }

    @Test
    fun `central difference epsilon sweep remains accurate across seeds and directions`() {
        val harness = makeHarness()
        // This objective is exactly quadratic because every A_k is linear.
        // Therefore the central-difference O(epsilon^2) truncation coefficient is
        // identically zero; the observable error is floating-point cancellation.
        // Sweep logarithmically and bound the stable region without demanding a
        // fictitious quadratic slope or monotonic improvement below the noise floor.
        val epsilons = listOf(1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6)
        for (seed in listOf(17, 78123, 20261204)) {
            val random = Random(seed)
            val latent = DoubleArray(64) { random.nextDouble(-1.0, 1.0) }
            val direction = DoubleArray(64) { random.nextDouble(-1.0, 1.0) }
            val evaluation = harness.evaluate(latent)
            val analytic = dot(evaluation.gradient, direction)
            val errors = epsilons.map { epsilon ->
                val plus = DoubleArray(latent.size) { latent[it] + epsilon * direction[it] }
                val minus = DoubleArray(latent.size) { latent[it] - epsilon * direction[it] }
                val numeric = (harness.evaluate(plus).objective - harness.evaluate(minus).objective) /
                    (2.0 * epsilon)
                abs(numeric - analytic)
            }
            assertTrue("Seed $seed epsilon sweep errors=$errors", errors.all { it < 2e-7 })
            assertTrue("Seed $seed must retain at least one accurate mid-range epsilon",
                errors.subList(1, 8).minOrNull()!! < 2e-10)
        }
    }

    @Test
    fun `boundary zero extension is preserved through composed forward and adjoint`() {
        // A +0.5 LR-pixel horizontal displacement is +1 HR pixel at 2x.
        // The final LR column therefore has exactly half of its area supported.
        val harness = ExperimentalMultiFrameSolverHarness(
            listOf(field(0.5f, 0f)), listOf(DoubleArray(16)), 2
        )
        val constant = DoubleArray(64) { 1.0 }
        val predicted = harness.predict(0, constant)
        for (y in 0 until 4) {
            for (x in 0 until 4) {
                val expected = if (x == 3) 0.5 else 1.0
                assertClose(predicted[y * 4 + x], expected, 1e-14,
                    "Zero-extension boundary output ($x,$y)")
            }
        }
        val y = DoubleArray(16) { (it - 5.0) / 8.0 }
        val adjoint = harness.applyFrameAdjoint(0, y)
        val lhs = dot(predicted, y)
        val rhs = dot(constant, adjoint)
        assertClose(lhs, rhs, 5e-12 * maxOf(1.0, abs(lhs), abs(rhs)),
            "Boundary-composed forward/adjoint parity")

        val observations = List(1) { DoubleArray(16) { (it % 5 - 2.0) / 6.0 } }
        val objectiveHarness = ExperimentalMultiFrameSolverHarness(listOf(field(0.5f, 0f)), observations, 2)
        val latent = DoubleArray(64) { (it % 11 - 5.0) / 7.0 }
        val direction = DoubleArray(64) { (it % 7 - 3.0) / 9.0 }
        val analytic = dot(objectiveHarness.evaluate(latent).gradient, direction)
        val epsilon = 1e-5
        val plus = DoubleArray(64) { latent[it] + epsilon * direction[it] }
        val minus = DoubleArray(64) { latent[it] - epsilon * direction[it] }
        val numeric = (objectiveHarness.evaluate(plus).objective -
            objectiveHarness.evaluate(minus).objective) / (2.0 * epsilon)
        assertClose(numeric, analytic, 2e-9, "Boundary objective gradient")
    }

    @Test
    fun `zero constant and nonzero observation baselines are consistent`() {
        val zeroObservations = List(2) { DoubleArray(16) }
        val zeroHarness = ExperimentalMultiFrameSolverHarness(
            listOf(field(0f, 0f), field(0f, 0f)), zeroObservations, 2
        )
        val zero = DoubleArray(64)
        val zeroEvaluation = zeroHarness.evaluate(zero)
        assertEquals(0.0, zeroEvaluation.objective, 0.0)
        assertTrue(zeroEvaluation.gradient.all { it == 0.0 })
        assertTrue(zeroHarness.predict(0, zero).all { it == 0.0 })

        val constant = DoubleArray(64) { 3.25 }
        val constantPrediction = zeroHarness.predict(0, constant)
        assertTrue(constantPrediction.all { abs(it - 3.25) < 1e-14 })

        val observations = listOf(
            DoubleArray(16) { (it - 4.0) / 9.0 },
            DoubleArray(16) { (7.0 - it) / 12.0 }
        )
        val nonzeroHarness = ExperimentalMultiFrameSolverHarness(
            listOf(field(0f, 0f), field(0f, 0f)), observations, 2
        )
        val evaluation = nonzeroHarness.evaluate(zero)
        val expectedObjective = observations.sumOf { frame -> frame.sumOf { 0.5 * it * it } }
        assertClose(evaluation.objective, expectedObjective, 1e-14, "Non-zero observation objective")
        assertTrue(evaluation.gradient.any { abs(it) > 0.0 })
    }

    @Test
    fun `nonfinite latent is rejected consistently by evaluate and predict`() {
        val harness = makeHarness()
        val invalid = DoubleArray(64)
        invalid[3] = Double.NaN
        try {
            harness.evaluate(invalid)
            throw AssertionError("evaluate accepted NaN latent")
        } catch (_: IllegalArgumentException) { }
        try {
            harness.predict(0, invalid)
            throw AssertionError("predict accepted NaN latent")
        } catch (_: IllegalArgumentException) { }
    }

    @Test(expected = IllegalArgumentException::class)
    fun `nonfinite adjoint input is rejected`() {
        val values = DoubleArray(16)
        values[2] = Double.POSITIVE_INFINITY
        makeHarness().applyFrameAdjoint(0, values)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `evaluate rejects a latent dimension mismatch`() {
        makeHarness().evaluate(DoubleArray(63))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `predict rejects a latent dimension mismatch`() {
        makeHarness().predict(0, DoubleArray(63))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `adjoint rejects an observation dimension mismatch`() {
        makeHarness().applyFrameAdjoint(0, DoubleArray(15))
    }

    @Test(expected = IllegalArgumentException::class)
    fun `nonfinite observations are rejected at construction`() {
        val values = DoubleArray(16)
        values[2] = Double.NaN
        ExperimentalMultiFrameSolverHarness(listOf(field(0f, 0f)), listOf(values), 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `mismatched frame and motion field counts are rejected`() {
        ExperimentalMultiFrameSolverHarness(
            listOf(field(0f, 0f), field(0.1f, 0f)), listOf(DoubleArray(16)), 2
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun `observed frame dimensions are validated`() {
        ExperimentalMultiFrameSolverHarness(listOf(field(0f, 0f)), listOf(DoubleArray(15)), 2)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `nonpositive scale is rejected`() {
        ExperimentalMultiFrameSolverHarness(listOf(field(0f, 0f)), listOf(DoubleArray(16)), 0)
    }
}
