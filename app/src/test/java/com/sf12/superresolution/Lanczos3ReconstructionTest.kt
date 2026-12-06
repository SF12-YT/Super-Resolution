package com.sf12.superresolution

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class Lanczos3ReconstructionTest {
    @Test
    fun phaseWeightsAreNormalisedAndIntegerPhaseSelectsCentreTap() {
        val weights = FloatArray(6)
        for (fraction in listOf(0f, 0.125f, 0.25f, 0.5f, 0.75f, 0.875f, 1f)) {
            Lanczos3Reconstruction.weightsForFraction(fraction, weights)
            assertEquals(1f, weights.sum(), 1e-5f)
        }

        Lanczos3Reconstruction.weightsForFraction(0f, weights)
        for (index in weights.indices) {
            assertEquals(if (index == 2) 1f else 0f, weights[index], 1e-5f)
        }

        Lanczos3Reconstruction.weightsForFraction(0.5f, weights)
        for (index in 0 until 3) {
            assertEquals(weights[index], weights[5 - index], 1e-5f)
        }
    }

    @Test
    fun constantImageRemainsConstantAcrossDecodedBandAndImageEdges() {
        val width = 8
        val height = 8
        val outputWidth = width * 2
        val outputHeight = height * 2
        val expected = 0xff808080.toInt()
        val pixels = IntArray(width * height) { expected }
        val sums = FloatArray(outputWidth * outputHeight * 4)

        Lanczos3Reconstruction.accumulateFrame(
            pixels = pixels,
            sourceWidth = width,
            sourceHeight = height,
            sourceRegionY = 0,
            bandY = 0,
            outputWidth = outputWidth,
            bandHeight = outputHeight,
            scale = 2,
            frameWeight = 1f,
            motion = SrMotionField.identity(width, height, width, height),
            sums = sums
        )

        val plane = outputWidth * outputHeight
        for (pixel in 0 until plane) {
            assertTrue("pixel $pixel should have a contribution", sums[3 * plane + pixel] > 0.99f)
            assertEquals(128, Lanczos3Reconstruction.linearToSrgbByte(sums[pixel] / sums[3 * plane + pixel]))
            assertEquals(128, Lanczos3Reconstruction.linearToSrgbByte(sums[plane + pixel] / sums[3 * plane + pixel]))
            assertEquals(128, Lanczos3Reconstruction.linearToSrgbByte(sums[2 * plane + pixel] / sums[3 * plane + pixel]))
        }
    }

    @Test
    fun motionCompensationUsesTheExpectedSubpixelSourceCoordinate() {
        val width = 4
        val height = 4
        val pixels = IntArray(width * height) { index ->
            if (index == 0) 0xff14283c.toInt() else 0xff000000.toInt()
        }
        val shiftedField = SrMotionField(
            sourceWidth = width,
            sourceHeight = height,
            previewWidth = width,
            previewHeight = height,
            originX = 0f,
            originY = 0f,
            spacingX = 1f,
            spacingY = 1f,
            columns = 1,
            rows = 1,
            dxPreview = floatArrayOf(0f),
            dyPreview = floatArrayOf(0f),
            confidenceValues = floatArrayOf(1f),
            m02 = -0.25f,
            m12 = -0.25f
        )
        val outputWidth = width * 2
        val outputHeight = height * 2
        val sums = FloatArray(outputWidth * outputHeight * 4)

        Lanczos3Reconstruction.accumulateFrame(
            pixels, width, height, 0, 0, outputWidth, outputHeight, 2,
            1f, shiftedField, sums
        )

        // Output centre (1, 1) maps to reference (0.25, 0.25); the -0.25
        // motion maps it exactly onto source pixel centre (0, 0).
        val plane = outputWidth * outputHeight
        val pixel = outputWidth + 1
        assertEquals(1f, sums[3 * plane + pixel], 1e-5f)
        assertEquals(20, Lanczos3Reconstruction.linearToSrgbByte(sums[pixel] / sums[3 * plane + pixel]))
        assertEquals(40, Lanczos3Reconstruction.linearToSrgbByte(sums[plane + pixel] / sums[3 * plane + pixel]))
        assertEquals(60, Lanczos3Reconstruction.linearToSrgbByte(sums[2 * plane + pixel] / sums[3 * plane + pixel]))
    }

    @Test
    fun zeroConfidenceFrameAddsNoSamples() {
        val width = 4
        val height = 4
        val motion = SrMotionField(
            sourceWidth = width,
            sourceHeight = height,
            previewWidth = width,
            previewHeight = height,
            originX = 0f,
            originY = 0f,
            spacingX = 1f,
            spacingY = 1f,
            columns = 1,
            rows = 1,
            dxPreview = floatArrayOf(0f),
            dyPreview = floatArrayOf(0f),
            confidenceValues = floatArrayOf(0f)
        )
        val sums = FloatArray(width * 2 * height * 2 * 4)
        Lanczos3Reconstruction.accumulateFrame(
            IntArray(width * height) { 0xffabcdef.toInt() }, width, height, 0, 0,
            width * 2, height * 2, 2, 1f, motion, sums
        )
        assertTrue(sums.all { it == 0f })
    }
}
