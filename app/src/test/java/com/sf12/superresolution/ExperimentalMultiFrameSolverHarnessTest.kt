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
        var result = 0.0
        for (i in a.indices) result += a[i] * b[i]
        return result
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
        val observations = listOf(DoubleArray(16), DoubleArray(16), DoubleArray(16))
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
    fun `integrated per frame forward and adjoint satisfy dot product identity`() {
        val harness = makeHarness()
        val random = Random(20261204)
        val latent = DoubleArray(harness.latentHeight * harness.latentWidth) { random.nextDouble(-1.0, 1.0) }
        for (frame in 0 until harness.frameCount) {
            val y = DoubleArray(harness.observationHeight * harness.observationWidth) { random.nextDouble(-1.0, 1.0) }
            val lhs = dot(harness.predict(frame, latent), y)
            val rhs = dot(latent, harness.applyFrameAdjoint(frame, y))
            assertTrue(
                "Frame " + frame + " adjoint mismatch: lhs=" + lhs + " rhs=" + rhs,
                abs(lhs - rhs) <= 5e-13 * maxOf(1.0, abs(lhs), abs(rhs))
            )
        }
    }

    @Test
    fun `multi frame analytical objective gradient matches central differences across inputs`() {
        val harness = makeHarness()
        val epsilon = 1e-6
        for (seed in listOf(17, 78123, 20261204)) {
            val random = Random(seed)
            val latent = DoubleArray(harness.latentHeight * harness.latentWidth) { random.nextDouble(-1.0, 1.0) }
            val direction = DoubleArray(latent.size) { random.nextDouble(-1.0, 1.0) }
            val evaluation = harness.evaluate(latent)
            val analytic = dot(evaluation.gradient, direction)
            val plus = DoubleArray(latent.size) { latent[it] + epsilon * direction[it] }
            val minus = DoubleArray(latent.size) { latent[it] - epsilon * direction[it] }
            val numeric = (harness.evaluate(plus).objective - harness.evaluate(minus).objective) / (2.0 * epsilon)
            assertEquals(
                "Directional gradient mismatch for seed " + seed,
                analytic, numeric,
                2e-8 * maxOf(1.0, abs(analytic), abs(numeric))
            )
        }
    }

    @Test
    fun `multi frame gradient components match coordinate central differences`() {
        val harness = makeHarness()
        val latent = DoubleArray(harness.latentHeight * harness.latentWidth) { ((it * 13) % 19 - 9.0) / 13.0 }
        val evaluation = harness.evaluate(latent)
        val epsilon = 1e-6
        for (index in latent.indices) {
            val plus = latent.copyOf()
            val minus = latent.copyOf()
            plus[index] += epsilon
            minus[index] -= epsilon
            val numeric = (harness.evaluate(plus).objective - harness.evaluate(minus).objective) / (2.0 * epsilon)
            assertEquals(
                "Gradient component mismatch at index " + index,
                evaluation.gradient[index], numeric,
                2e-8 * maxOf(1.0, abs(evaluation.gradient[index]), abs(numeric))
            )
        }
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
}
