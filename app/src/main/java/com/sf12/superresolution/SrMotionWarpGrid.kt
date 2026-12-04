package com.sf12.superresolution

/**
 * Converts a reference-to-source SrMotionField into the fixed backward map
 * consumed by BilinearWarp2D.
 *
 * The output lattice is the reference HR lattice. For each HR target pixel
 * centre, it:
 *  1. maps the HR centre to the reference LR lattice using pixel-centre scale,
 *  2. samples the reference-to-source displacement in LR source pixels,
 *  3. adds that displacement (backward-map sign: target -> source), and
 *  4. maps the resulting source LR centre onto the source HR lattice.
 *
 * No coordinates are clamped here. BilinearWarp2D owns zero-extension and
 * support accounting.
 */
internal class SrMotionWarpGrid private constructor(
    val scale: Int,
    val sourceHeight: Int,
    val sourceWidth: Int,
    val outputHeight: Int,
    val outputWidth: Int,
    val sourceY: DoubleArray,
    val sourceX: DoubleArray
) {
    fun asBilinearWarp(): BilinearWarp2D = BilinearWarp2D(
        sourceHeight, sourceWidth, outputHeight, outputWidth, sourceY, sourceX
    )

    companion object {
        fun fromMotionField(field: SrMotionField, scale: Int): SrMotionWarpGrid {
            require(scale > 0) { "Scale must be positive." }
            val outputWidth = Math.multiplyExact(field.sourceWidth, scale)
            val outputHeight = Math.multiplyExact(field.sourceHeight, scale)
            val count = Math.multiplyExact(outputWidth, outputHeight)
            val sourceX = DoubleArray(count)
            val sourceY = DoubleArray(count)
            val motion = FloatArray(3)

            for (y in 0 until outputHeight) {
                val referenceY = ((y + 0.5) / scale.toDouble() - 0.5).toFloat()
                for (x in 0 until outputWidth) {
                    val referenceX = ((x + 0.5) / scale.toDouble() - 0.5).toFloat()
                    field.sampleInto(referenceX, referenceY, motion)

                    // SrMotionField stores reference-to-source displacement.
                    // A backward warp therefore samples source at reference + d.
                    val sourceLrX = referenceX.toDouble() + motion[0].toDouble()
                    val sourceLrY = referenceY.toDouble() + motion[1].toDouble()
                    val index = y * outputWidth + x
                    sourceX[index] = (sourceLrX + 0.5) * scale.toDouble() - 0.5
                    sourceY[index] = (sourceLrY + 0.5) * scale.toDouble() - 0.5
                }
            }
            return SrMotionWarpGrid(
                scale, outputHeight / scale, outputWidth / scale,
                outputHeight, outputWidth, sourceY, sourceX
            )
        }
    }
}
