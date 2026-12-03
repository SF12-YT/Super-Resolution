package com.sf12.superresolution

import org.junit.Assert.assertEquals
import org.junit.Assert.assertArrayEquals
import org.junit.Test

class AlignmentPreviewTest {
    @Test
    fun upsampleDoublesDimensionsAndPreservesConstantImages() {
        val input = FloatArray(3 * 2) { 73f }
        val output = AlignmentPreview.upsampleBilinear(input, 3, 2, 2)
        assertEquals(6 * 4, output.size)
        assertArrayEquals(FloatArray(24) { 73f }, output, 1e-5f)
    }

    @Test
    fun oneToOneScaleReturnsAnIndependentCopy() {
        val input = floatArrayOf(0f, 1f, 2f, 3f)
        val output = AlignmentPreview.upsampleBilinear(input, 2, 2, 1)
        assertArrayEquals(input, output, 0f)
        output[0] = 99f
        assertEquals(0f, input[0], 0f)
    }

    @Test
    fun regionalCoverageDoesNotHidePoorCoverageInAnotherTile() {
        fun field(dx: FloatArray) = SrMotionField(
            sourceWidth = 4,
            sourceHeight = 2,
            previewWidth = 4,
            previewHeight = 2,
            originX = 0f,
            originY = 0f,
            spacingX = 1f,
            spacingY = 1f,
            columns = 4,
            rows = 2,
            dxPreview = dx,
            dyPreview = FloatArray(8) { 0.1f },
            confidenceValues = FloatArray(8) { 1f }
        )

        val fields = listOf(
            field(FloatArray(8) { 0.1f }),
            field(floatArrayOf(0.6f, 0.6f, 0.1f, 0.1f, 0.6f, 0.6f, 0.1f, 0.1f))
        )
        val regional = AlignmentPreview.regionalPhaseCoverage(
            fields = fields,
            acceptedIndices = listOf(0, 1),
            scale = 2,
            tileColumns = 2,
            tileRows = 1
        )
        assertEquals(listOf(2, 1), regional)
    }
}
