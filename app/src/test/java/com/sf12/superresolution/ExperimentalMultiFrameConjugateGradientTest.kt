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

    @Test
    fun `gradient agrees with normal operator plus zero-state gradient`() {
        val fields = listOf(field(0f, 0f), field(0.25f, -0.125f), field(-0.2f, 0.15f))
        val random = Random(7331)
        val observations = List(fields.size) {
            DoubleArray(16) { random.nextDouble(-0.5, 0.5) }
        }
        val harness = ExperimentalMultiFrameSolverHarness(fields, observations, 2)
        val latent = DoubleArray(64) { random.nextDouble(-1.0, 1.0) }
        val atZero = harness.evaluate(DoubleArray(64)).gradient
        val atLatent = harness.evaluate(latent).gradient
        val normalLatent = harness.applyNormalOperator(latent)

        for (i in latent.indices) {
            val expected = normalLatent[i] + atZero[i]
            assertTrue("gradient mismatch at $i: ${atLatent[i]} vs $expected",
                abs(atLatent[i] - expected) <= 2e-12 * maxOf(1.0, abs(expected)))
        }
    }

    @Test
    fun `rank deficient system preserves initial nullspace component`() {
        val field = field(0f, 0f)
        val generator = ExperimentalMultiFrameSolverHarness(
            listOf(field), listOf(DoubleArray(16)), 2
        )
        val truth = DoubleArray(64) { 0.25 }
        val observation = generator.predict(0, truth)
        val harness = ExperimentalMultiFrameSolverHarness(listOf(field), listOf(observation), 2)

        // A checkerboard within each 2x2 sensor footprint has zero area average,
        // so it lies in the nullspace of this single-frame downsampling operator.
        val initial = DoubleArray(64)
        for (y in 0 until 4) {
            for (x in 0 until 4) {
                val base = (2 * y) * 8 + 2 * x
                initial[base] = 0.5
                initial[base + 1] = -0.5
                initial[base + 8] = -0.5
                initial[base + 9] = 0.5
            }
        }

        val result = ExperimentalMultiFrameConjugateGradient(harness).solve(
            initial, maxIterations = 8,
            relativeGradientTolerance = 1e-10, absoluteGradientTolerance = 1e-12
        )

        assertTrue("termination=${result.termination}", result.converged)
        for (y in 0 until 4) {
            for (x in 0 until 4) {
                val base = (2 * y) * 8 + 2 * x
                val block = doubleArrayOf(
                    result.solution[base], result.solution[base + 1],
                    result.solution[base + 8], result.solution[base + 9]
                )
                assertEquals(0.25, block.average(), 1e-10)
                assertEquals(1.0, block[0] - block[1], 1e-10)
                assertEquals(1.0, block[0] - block[2], 1e-10)
                assertEquals(1.0, block[3] - block[1], 1e-10)
            }
        }
    }

    @Test
    fun `one iteration limit reports max iterations without false convergence`() {
        val fields = listOf(field(0f, 0f), field(0.25f, -0.125f), field(-0.2f, 0.15f))
        val generator = ExperimentalMultiFrameSolverHarness(
            fields, List(fields.size) { DoubleArray(16) }, 2
        )
        val random = Random(8821)
        val truth = DoubleArray(64) { random.nextDouble(-0.8, 0.8) }
        val observations = fields.indices.map { generator.predict(it, truth) }
        val harness = ExperimentalMultiFrameSolverHarness(fields, observations, 2)
        val initial = DoubleArray(64) { (it % 7 - 3.0) / 11.0 }

        val result = ExperimentalMultiFrameConjugateGradient(harness).solve(
            initial, maxIterations = 1,
            relativeGradientTolerance = 1e-30, absoluteGradientTolerance = 1e-30
        )

        assertEquals(ExperimentalMultiFrameConjugateGradient.Termination.MAX_ITERATIONS,
            result.termination)
        assertEquals(1, result.iterations)
        assertTrue(result.finalObjective < result.initialObjective)
        assertTrue(result.finalGradientNorm > 0.0)
        assertTrue(result.solution.all { it.isFinite() })
    }


    private fun largerField(dx: Float, dy: Float, width: Int, height: Int): SrMotionField =
        SrMotionField(
            sourceWidth = width, sourceHeight = height,
            previewWidth = width, previewHeight = height,
            originX = 0f, originY = 0f, spacingX = 1f, spacingY = 1f,
            columns = 1, rows = 1,
            dxPreview = floatArrayOf(dx), dyPreview = floatArrayOf(dy),
            confidenceValues = floatArrayOf(1f)
        )

    @Test
    fun `larger multi frame fractional motion solve remains stable and repeatable`() {
        // 32x24 LR observations produce a 64x48 = 3,072-variable latent grid,
        // 48x larger than the 8x8 latent grid used by the original 4x4 tests.
        val width = 32
        val height = 24
        val fields = listOf(
            largerField(0f, 0f, width, height),
            largerField(0.25f, -0.125f, width, height),
            largerField(-0.2f, 0.15f, width, height),
            largerField(0.375f, 0.25f, width, height),
            largerField(-0.3125f, -0.1875f, width, height)
        )
        val latentSize = width * height * 4
        val random = Random(20261205)
        val truth = DoubleArray(latentSize) { random.nextDouble(-0.8, 0.8) }
        val emptyObservations = List(fields.size) { DoubleArray(width * height) }
        val generator = ExperimentalMultiFrameSolverHarness(fields, emptyObservations, 2)
        val observations = fields.indices.map { generator.predict(it, truth) }
        val harness = ExperimentalMultiFrameSolverHarness(fields, observations, 2)
        val initial = DoubleArray(latentSize) { random.nextDouble(-0.2, 0.2) }
        val optimizer = ExperimentalMultiFrameConjugateGradient(harness)

        val first = optimizer.solve(
            initial, maxIterations = 120,
            relativeGradientTolerance = 1e-7, absoluteGradientTolerance = 1e-11
        )
        val second = optimizer.solve(
            initial, maxIterations = 120,
            relativeGradientTolerance = 1e-7, absoluteGradientTolerance = 1e-11
        )

        assertArrayEquals(first.solution, second.solution, 0.0)
        assertEquals(first.termination, second.termination)
        assertEquals(first.iterations, second.iterations)
        assertEquals(first.history.map { it.objective }, second.history.map { it.objective })
        assertTrue("termination=${first.termination}, iterations=${first.iterations}",
            first.finalObjective < first.initialObjective)
        assertTrue("gradient did not decay enough: ${first.initialGradientNorm} -> ${first.finalGradientNorm}",
            first.finalGradientNorm < first.initialGradientNorm * 0.1)
        assertTrue(first.history.all {
            it.objective.isFinite() && it.gradientNorm.isFinite() &&
                it.stepSize.isFinite() && it.gradientNorm >= 0.0
        })
        assertTrue(first.history.drop(1).all { it.stepSize > 0.0 })
        assertTrue(first.history.zipWithNext().all { (a, b) ->
            b.objective <= a.objective + 128.0 * Math.ulp(maxOf(1.0, abs(a.objective)))
        })
        assertTrue(first.solution.all { it.isFinite() })
    }

    private fun spatiallyVaryingField(
        width: Int,
        height: Int,
        phase: Double
    ): SrMotionField {
        val columns = 17
        val rows = 13
        val spacingX = (width - 1f) / (columns - 1)
        val spacingY = (height - 1f) / (rows - 1)
        val dx = FloatArray(columns * rows)
        val dy = FloatArray(columns * rows)
        for (gy in 0 until rows) {
            val py = gy * spacingY.toDouble()
            for (gx in 0 until columns) {
                val px = gx * spacingX.toDouble()
                val index = gy * columns + gx
                dx[index] = (
                    kotlin.math.sin(2.0 * kotlin.math.PI * px / 8.0 + phase) *
                        kotlin.math.cos(2.0 * kotlin.math.PI * py / 12.0 + phase * 0.35)
                    ).toFloat()
                dy[index] = (
                    0.6 * kotlin.math.cos(2.0 * kotlin.math.PI * px / 10.0 + phase * 0.2) *
                        kotlin.math.sin(2.0 * kotlin.math.PI * py / 9.0 + phase)
                    ).toFloat()
            }
        }
        return SrMotionField(
            sourceWidth = width, sourceHeight = height,
            previewWidth = width, previewHeight = height,
            originX = 0f, originY = 0f,
            spacingX = spacingX, spacingY = spacingY,
            columns = columns, rows = rows,
            dxPreview = dx, dyPreview = dy,
            confidenceValues = FloatArray(columns * rows) { 1f }
        )
    }

    private fun highFrequencyPattern(width: Int, height: Int, kind: String): DoubleArray =
        DoubleArray(width * height) { index ->
            val x = index % width
            val y = index / width
            when (kind) {
                "horizontal" -> if (x % 2 == 0) 1.0 else -1.0
                "vertical" -> if (y % 2 == 0) 1.0 else -1.0
                "checkerboard" -> if ((x + y) % 2 == 0) 1.0 else -1.0
                else -> throw IllegalArgumentException("Unknown pattern: $kind")
            }
        }

    private fun interiorEnergy(values: DoubleArray, width: Int, height: Int, border: Int): Double {
        var energy = 0.0
        for (y in border until height - border) {
            for (x in border until width - border) {
                val value = values[y * width + x]
                energy += value * value
            }
        }
        return energy
    }

    @Test
    fun `spatially varying motion restores interior observability for Nyquist patterns`() {
        val width = 32
        val height = 24
        val constantHarness = ExperimentalMultiFrameSolverHarness(
            listOf(largerField(0.25f, -0.125f, width, height)),
            listOf(DoubleArray(width * height)), 2
        )
        val varyingHarness = ExperimentalMultiFrameSolverHarness(
            listOf(spatiallyVaryingField(width, height, 0.0)),
            listOf(DoubleArray(width * height)), 2
        )
        val latentWidth = width * 2
        val latentHeight = height * 2

        for (kind in listOf("horizontal", "vertical", "checkerboard")) {
            val pattern = highFrequencyPattern(latentWidth, latentHeight, kind)
            val constantOutput = constantHarness.predict(0, pattern)
            val varyingOutput = varyingHarness.predict(0, pattern)
            val constantEnergy = dot(constantOutput, constantOutput)
            val varyingEnergy = dot(varyingOutput, varyingOutput)
            val constantInterior = interiorEnergy(constantOutput, width, height, border = 2)
            val varyingInterior = interiorEnergy(varyingOutput, width, height, border = 2)

            assertTrue("$kind constant-shift response must be nonzero at boundaries", constantEnergy > 0.0)
            assertTrue(
                "$kind constant-shift interior should cancel: interior=$constantInterior total=$constantEnergy",
                constantInterior <= constantEnergy * 1e-10
            )
            assertTrue("$kind varying-motion response must be nonzero", varyingEnergy > 0.0)
            assertTrue(
                "$kind varying motion should make the pattern observable in the interior: " +
                    "interior=$varyingInterior total=$varyingEnergy",
                varyingInterior > varyingEnergy * 0.1
            )
            assertTrue(
                "$kind varying motion should increase total response energy",
                varyingEnergy > constantEnergy * 2.0
            )
        }
    }

    @Test
    fun `CG geometry comparison remains finite for constant and spatially varying motion`() {
        val width = 32
        val height = 24
        val constantFields = listOf(
            largerField(0f, 0f, width, height),
            largerField(0.25f, -0.125f, width, height),
            largerField(-0.2f, 0.15f, width, height),
            largerField(0.375f, 0.25f, width, height),
            largerField(-0.3125f, -0.1875f, width, height)
        )
        val varyingFields = List(5) { index ->
            spatiallyVaryingField(width, height, index * 0.67)
        }
        val latentSize = width * height * 4
        val random = Random(20261206)
        val truth = DoubleArray(latentSize) { random.nextDouble(-0.8, 0.8) }
        val initial = DoubleArray(latentSize) { random.nextDouble(-0.2, 0.2) }

        fun runGeometry(fields: List<SrMotionField>): ExperimentalMultiFrameConjugateGradient.Result {
            val emptyObservations = List(fields.size) { DoubleArray(width * height) }
            val generator = ExperimentalMultiFrameSolverHarness(fields, emptyObservations, 2)
            val observations = fields.indices.map { generator.predict(it, truth) }
            val harness = ExperimentalMultiFrameSolverHarness(fields, observations, 2)
            return ExperimentalMultiFrameConjugateGradient(harness).solve(
                initial, maxIterations = 120,
                relativeGradientTolerance = 1e-7,
                absoluteGradientTolerance = 1e-11
            )
        }

        val constantResult = runGeometry(constantFields)
        val varyingResult = runGeometry(varyingFields)
        for ((label, result) in listOf("constant" to constantResult, "varying" to varyingResult)) {
            assertTrue("$label geometry should descend", result.finalObjective < result.initialObjective)
            assertTrue("$label geometry should reduce gradient",
                result.finalGradientNorm < result.initialGradientNorm)
            assertTrue("$label geometry objective must be finite",
                result.history.all { it.objective.isFinite() })
            assertTrue("$label geometry gradients and steps must be finite",
                result.history.all { it.gradientNorm.isFinite() && it.stepSize.isFinite() })
            assertTrue("$label geometry accepted steps must be positive",
                result.history.drop(1).all { it.stepSize > 0.0 })
            assertTrue("$label geometry objective must be non-increasing",
                result.history.zipWithNext().all { (a, b) ->
                    b.objective <= a.objective + 128.0 * Math.ulp(maxOf(1.0, abs(a.objective)))
                })
        }

        println(
            "CG_GEOMETRY_DIAGNOSTIC " +
                "constant_iterations=${constantResult.iterations} " +
                "constant_termination=${constantResult.termination} " +
                "constant_relative_gradient=${constantResult.finalGradientNorm / constantResult.initialGradientNorm} " +
                "varying_iterations=${varyingResult.iterations} " +
                "varying_termination=${varyingResult.termination} " +
                "varying_relative_gradient=${varyingResult.finalGradientNorm / varyingResult.initialGradientNorm}"
        )
    }

}
