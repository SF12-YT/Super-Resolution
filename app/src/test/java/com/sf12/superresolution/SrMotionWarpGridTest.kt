package com.sf12.superresolution

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.floor
import kotlin.math.roundToInt

class SrMotionWarpGridTest {
    private fun constantField(
        dx: Float,
        dy: Float,
        width: Int = 4,
        height: Int = 4
    ) = SrMotionField(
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
        dxPreview = floatArrayOf(dx),
        dyPreview = floatArrayOf(dy),
        confidenceValues = floatArrayOf(1f)
    )

    private fun at(grid: SrMotionWarpGrid, x: Int, y: Int): Pair<Double, Double> {
        val index = y * grid.outputWidth + x
        return grid.sourceX[index] to grid.sourceY[index]
    }

    @Test
    fun `zero displacement is exact identity at every HR pixel centre for 2x and 3x`() {
        for (scale in listOf(2, 3)) {
            val grid = SrMotionWarpGrid.fromMotionField(constantField(0f, 0f), scale)
            assertEquals(4 * scale, grid.sourceWidth)
            assertEquals(4 * scale, grid.sourceHeight)
            for (y in 0 until grid.outputHeight) {
                for (x in 0 until grid.outputWidth) {
                    val (sx, sy) = at(grid, x, y)
                    assertEquals(x.toDouble(), sx, 1e-12)
                    assertEquals(y.toDouble(), sy, 1e-12)
                }
            }
        }
    }

    @Test
    fun `positive and negative integer shifts activate exactly one stencil tap on each axis`() {
        val directions = listOf(
            1f to 0f,   // +X
            -1f to 0f,  // -X
            0f to 1f,   // +Y
            0f to -1f   // -Y
        )
        for (scale in listOf(2, 3)) {
            for ((dx, dy) in directions) {
                val grid = SrMotionWarpGrid.fromMotionField(constantField(dx, dy), scale)
                val targetX = 2 * scale
                val targetY = 2 * scale
                val (sourceX, sourceY) = at(grid, targetX, targetY)
                val expectedX = targetX + dx.toDouble() * scale
                val expectedY = targetY + dy.toDouble() * scale
                assertEquals(expectedX, sourceX, 1e-12)
                assertEquals(expectedY, sourceY, 1e-12)

                // Derive the impulse location from the known integer motion,
                // not by truncating or rounding the implementation's coordinate.
                val expectedIndexX = targetX + dx.toInt() * scale
                val expectedIndexY = targetY + dy.toInt() * scale
                assertEquals(expectedIndexX.toDouble(), sourceX, 1e-12)
                assertEquals(expectedIndexY.toDouble(), sourceY, 1e-12)

                // Nearest-integer conversion is retained only as a diagnostic comparison.
                assertEquals(expectedIndexX, sourceX.roundToInt())
                assertEquals(expectedIndexY, sourceY.roundToInt())

                val source = DoubleArray(grid.sourceWidth * grid.sourceHeight)
                source[expectedIndexY * grid.sourceWidth + expectedIndexX] = 1.0
                val output = grid.asBilinearWarp().apply(source)
                val targetIndex = targetY * grid.outputWidth + targetX
                assertEquals(1.0, output[targetIndex], 0.0)
                assertEquals(1, output.count { it != 0.0 })
            }
        }
    }

    @Test
    fun `fractional shifts expose exact bilinear stencil and weights`() {
        val grid = SrMotionWarpGrid.fromMotionField(constantField(0.25f, -0.25f), 2)
        val (sx, sy) = at(grid, 4, 4)
        assertEquals(4.5, sx, 1e-12)
        assertEquals(3.5, sy, 1e-12)

        val x0 = floor(sx).toInt()
        val y0 = floor(sy).toInt()
        val fx = sx - x0
        val fy = sy - y0
        assertEquals(4, x0)
        assertEquals(3, y0)
        assertEquals(0.5, fx, 1e-12)
        assertEquals(0.5, fy, 1e-12)
        assertEquals(0.25, (1.0 - fx) * (1.0 - fy), 1e-12) // w00
        assertEquals(0.25, fx * (1.0 - fy), 1e-12)         // w01
        assertEquals(0.25, (1.0 - fx) * fy, 1e-12)         // w10
        assertEquals(0.25, fx * fy, 1e-12)                 // w11
    }

    @Test
    fun `boundary taps zero fill without renormalisation and expose support`() {
        val grid = SrMotionWarpGrid.fromMotionField(constantField(-0.125f, 0f, 2, 2), 2)
        val warp = grid.asBilinearWarp()
        val index = 2 * grid.outputWidth
        assertEquals(-0.25, grid.sourceX[index], 1e-12)
        assertEquals(2.0, grid.sourceY[index], 1e-12)

        val coverage = warp.supportCoverage()
        val mask = warp.supportMask()
        assertEquals(0.75, coverage[index], 1e-12)
        assertTrue(mask[index])

        val ones = DoubleArray(grid.sourceWidth * grid.sourceHeight) { 1.0 }
        assertEquals(0.75, warp.apply(ones)[index], 1e-12)
    }

    @Test
    fun `2x and 3x preserve positive and negative subpixel motion on both axes`() {
        val directions = listOf(
            0.5f to 0f,    // +X
            -0.5f to 0f,   // -X
            0f to 0.25f,   // +Y
            0f to -0.25f   // -Y
        )
        for (scale in listOf(2, 3)) {
            for ((dx, dy) in directions) {
                val grid = SrMotionWarpGrid.fromMotionField(constantField(dx, dy), scale)
                val targetX = 2 * scale
                val targetY = 2 * scale
                val (sourceX, sourceY) = at(grid, targetX, targetY)
                assertEquals(targetX + dx.toDouble() * scale, sourceX, 1e-12)
                assertEquals(targetY + dy.toDouble() * scale, sourceY, 1e-12)
            }
        }
    }

    @Test
    fun `unequal preview dimensions retain the existing direct coordinate scaling convention`() {
        val field = SrMotionField(
            sourceWidth = 8,
            sourceHeight = 6,
            previewWidth = 4,
            previewHeight = 3,
            originX = 0f,
            originY = 0f,
            spacingX = 1f,
            spacingY = 1f,
            columns = 2,
            rows = 2,
            dxPreview = floatArrayOf(0f, 2f, 0f, 2f),
            dyPreview = floatArrayOf(0f, 0f, 2f, 2f),
            confidenceValues = floatArrayOf(1f, 1f, 1f, 1f)
        )
        val motion = DoubleArray(3)
        field.sampleIntoDouble(2.0, 2.0, motion)

        // Existing convention: preview = source * previewDimension / sourceDimension.
        // At (2, 2), preview coordinates are (1, 1), so the interpolated
        // two-preview-pixel flow becomes (4, 4) source-pixel displacement.
        // Pixel-centre rescaling would instead sample (0.75, 0.75); this test
        // documents the current convention without changing it.
        assertEquals(4.0, motion[0], 1e-12)
        assertEquals(4.0, motion[1], 1e-12)
        assertEquals(1.0, motion[2], 1e-12)
    }

    @Test
    fun `double sampler composes affine displacement without float coordinate cancellation`() {
        val field = SrMotionField(
            sourceWidth = 4,
            sourceHeight = 4,
            previewWidth = 4,
            previewHeight = 4,
            originX = 0f,
            originY = 0f,
            spacingX = 1f,
            spacingY = 1f,
            columns = 1,
            rows = 1,
            dxPreview = floatArrayOf(0.125f),
            dyPreview = floatArrayOf(-0.0625f),
            confidenceValues = floatArrayOf(1f),
            m00 = 1.0001f,
            m01 = 0.0002f,
            m02 = 0.5f,
            m10 = -0.0003f,
            m11 = 0.9998f,
            m12 = -0.25f
        )
        val x = 1.6666666666666665
        val y = 1.3333333333333333
        val motion = DoubleArray(3)
        field.sampleIntoDouble(x, y, motion)

        val a00 = 1.0001f.toDouble()
        val a01 = 0.0002f.toDouble()
        val a02 = 0.5f.toDouble()
        val a10 = -0.0003f.toDouble()
        val a11 = 0.9998f.toDouble()
        val a12 = -0.25f.toDouble()
        val expectedX = (a00 - 1.0) * x + a01 * y + a02 +
            a00 * 0.125 + a01 * -0.0625
        val expectedY = a10 * x + (a11 - 1.0) * y + a12 +
            a10 * 0.125 + a11 * -0.0625
        assertEquals(expectedX, motion[0], 1e-12)
        assertEquals(expectedY, motion[1], 1e-12)
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non positive magnification is rejected`() {
        SrMotionWarpGrid.fromMotionField(constantField(0f, 0f), 0)
    }
}
