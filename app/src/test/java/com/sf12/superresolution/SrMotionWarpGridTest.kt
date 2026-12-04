package com.sf12.superresolution

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.floor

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
    fun `positive and negative integer LR shifts use reference plus displacement backward sign`() {
        for (scale in listOf(2, 3)) {
            val positive = SrMotionWarpGrid.fromMotionField(constantField(1f, -1f), scale)
            val negative = SrMotionWarpGrid.fromMotionField(constantField(-1f, 1f), scale)
            val (positiveX, positiveY) = at(positive, 2 * scale, 2 * scale)
            val (negativeX, negativeY) = at(negative, 2 * scale, 2 * scale)
            assertEquals(3.0 * scale, positiveX, 1e-12)
            assertEquals(1.0 * scale, positiveY, 1e-12)
            assertEquals(1.0 * scale, negativeX, 1e-12)
            assertEquals(3.0 * scale, negativeY, 1e-12)

            // Integer source coordinates must activate one stencil tap only.
            val warp = positive.asBilinearWarp()
            val source = DoubleArray(positive.sourceWidth * positive.sourceHeight)
            source[(positiveY.toInt()) * positive.sourceWidth + positiveX.toInt()] = 1.0
            val output = warp.apply(source)
            assertEquals(1.0, output[2 * scale * positive.outputWidth + 2 * scale], 0.0)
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
    fun `scale two and three convert LR motion vectors by the exact magnification`() {
        for (scale in listOf(2, 3)) {
            val grid = SrMotionWarpGrid.fromMotionField(constantField(0.5f, -0.25f), scale)
            val targetX = 2 * scale
            val targetY = 2 * scale
            val (sx, sy) = at(grid, targetX, targetY)
            assertEquals(targetX + 0.5 * scale, sx, 1e-12)
            assertEquals(targetY - 0.25 * scale, sy, 1e-12)
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun `non positive magnification is rejected`() {
        SrMotionWarpGrid.fromMotionField(constantField(0f, 0f), 0)
    }
}
