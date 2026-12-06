package com.sf12.superresolution

/**
 * Pixel-centre transforms between the low-resolution sensor/image lattice and
 * the enlarged output lattice.
 *
 * Integer coordinates denote pixel centres, so scaling is not simply x * scale.
 */
internal object SrPixelGeometry {
    fun outputToSourceCoordinate(outputCoordinate: Float, scale: Int): Float {
        require(scale > 0) { "Scale must be positive." }
        return (outputCoordinate + 0.5f) / scale.toFloat() - 0.5f
    }

    fun sourceToOutputCoordinate(sourceCoordinate: Float, scale: Int): Float {
        require(scale > 0) { "Scale must be positive." }
        return (sourceCoordinate + 0.5f) * scale.toFloat() - 0.5f
    }
}
