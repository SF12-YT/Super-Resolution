package com.sf12.superresolution

import kotlin.math.floor
import kotlin.math.min

/**
 * Utilities for alignment-only working previews and spatial phase diagnostics.
 * Upsampled preview values are an interpolation aid, never independent source samples.
 */
internal object AlignmentPreview {
    fun upsampleBilinear(input: FloatArray, width: Int, height: Int, factor: Int): FloatArray {
        require(width > 0 && height > 0) { "Preview dimensions must be positive." }
        require(input.size == width * height) { "Preview buffer size does not match its dimensions." }
        require(factor in 1..4) { "Alignment preview scale must be between 1x and 4x." }
        if (factor == 1) return input.copyOf()

        val outputWidth = Math.multiplyExact(width, factor)
        val outputHeight = Math.multiplyExact(height, factor)
        val output = FloatArray(Math.multiplyExact(outputWidth, outputHeight))
        for (y in 0 until outputHeight) {
            val sourceY = SrPixelGeometry.outputToSourceCoordinate(y.toFloat(), factor)
                .coerceIn(0f, (height - 1).toFloat())
            val y0 = floor(sourceY).toInt()
            val y1 = min(y0 + 1, height - 1)
            val fy = sourceY - y0
            for (x in 0 until outputWidth) {
                val sourceX = SrPixelGeometry.outputToSourceCoordinate(x.toFloat(), factor)
                    .coerceIn(0f, (width - 1).toFloat())
                val x0 = floor(sourceX).toInt()
                val x1 = min(x0 + 1, width - 1)
                val fx = sourceX - x0
                val top = input[y0 * width + x0] * (1f - fx) + input[y0 * width + x1] * fx
                val bottom = input[y1 * width + x0] * (1f - fx) + input[y1 * width + x1] * fx
                output[y * outputWidth + x] = top * (1f - fy) + bottom * fy
            }
        }
        return output
    }

    /**
     * Distinct subpixel phases represented in each spatial tile.
     * Each output entry is the number of observed (x,y) phase bins in that tile.
     */
    fun regionalPhaseCoverage(
        fields: List<SrMotionField>,
        acceptedIndices: List<Int>,
        scale: Int,
        tileColumns: Int = 4,
        tileRows: Int = 4,
        minimumConfidence: Float = 0.25f
    ): List<Int> {
        require(scale > 0) { "Output scale must be positive." }
        require(tileColumns > 0 && tileRows > 0) { "Tile dimensions must be positive." }
        val phasesPerTile = Array(tileColumns * tileRows) { BooleanArray(scale * scale) }

        for (frameIndex in acceptedIndices) {
            require(frameIndex in fields.indices) { "Accepted frame index is out of range." }
            val field = fields[frameIndex]
            val grid = field.toGpuGrid()
            val columns = field.gpuGridColumns
            val rows = field.gpuGridRows
            for (gy in 0 until rows) {
                val tileY = (gy * tileRows / rows).coerceIn(0, tileRows - 1)
                for (gx in 0 until columns) {
                    val offset = (gy * columns + gx) * 4
                    if (grid[offset + 2] < minimumConfidence) continue
                    val dxFraction = grid[offset] - floor(grid[offset])
                    val dyFraction = grid[offset + 1] - floor(grid[offset + 1])
                    val phaseX = floor(dxFraction * scale).toInt().coerceIn(0, scale - 1)
                    val phaseY = floor(dyFraction * scale).toInt().coerceIn(0, scale - 1)
                    if (columns == 1 && rows == 1) {
                        // The identity reference represents the whole image, not only the first tile.
                        for (tile in phasesPerTile.indices) {
                            phasesPerTile[tile][phaseY * scale + phaseX] = true
                        }
                    } else {
                        val tileX = (gx * tileColumns / columns).coerceIn(0, tileColumns - 1)
                        phasesPerTile[tileY * tileColumns + tileX][phaseY * scale + phaseX] = true
                    }
                }
            }
        }
        return phasesPerTile.map { phaseBins -> phaseBins.count { it } }
    }
}
