package com.sf12.superresolution

import org.junit.Assert.assertEquals
import org.junit.Test

class SrPixelGeometryTest {
    @Test
    fun outputPixelCentresMapToExpectedSourceCoordinates() {
        assertEquals(-0.25f, SrPixelGeometry.outputToSourceCoordinate(0f, 2), 1e-6f)
        assertEquals(0.25f, SrPixelGeometry.outputToSourceCoordinate(1f, 2), 1e-6f)
        assertEquals(0.75f, SrPixelGeometry.outputToSourceCoordinate(2f, 2), 1e-6f)
    }

    @Test
    fun sourceAndOutputCoordinateTransformsAreInverses() {
        for (scale in 2..3) {
            for (sourceCoordinate in listOf(0f, 0.125f, 1f, 17.375f, 100.5f)) {
                val output = SrPixelGeometry.sourceToOutputCoordinate(sourceCoordinate, scale)
                val restored = SrPixelGeometry.outputToSourceCoordinate(output, scale)
                assertEquals(sourceCoordinate, restored, 1e-5f)
            }
        }
    }

    @Test
    fun outputAndSourceCoordinateTransformsRoundTrip() {
        for (scale in 2..3) {
            for (outputCoordinate in listOf(0f, 1f, 2f, 19f, 101f)) {
                val source = SrPixelGeometry.outputToSourceCoordinate(outputCoordinate, scale)
                val restored = SrPixelGeometry.sourceToOutputCoordinate(source, scale)
                assertEquals(outputCoordinate, restored, 1e-5f)
            }
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun outputToSourceRejectsZeroScale() {
        SrPixelGeometry.outputToSourceCoordinate(1f, 0)
    }
}
