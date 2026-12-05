package com.sf12.superresolution

/**
 * Composed single-frame forward model A_k = D H_k W_k and its exact
 * discrete adjoint A_k^T = W_k^T H_k^T D^T.
 *
 * The warp maps the latent/source grid to the high-resolution working grid.
 * The PSF and area downsampler operate on that working grid. All component
 * coefficients and boundary rules are inherited unchanged from their
 * respective operators.
 */
internal class FrameForwardOperator(
    private val warp: BilinearWarp2D,
    private val psf: SeparablePSF2D,
    private val downsample: AreaDownsample2D
) {
    val sourceHeight: Int = warp.sourceHeight
    val sourceWidth: Int = warp.sourceWidth
    val workingHeight: Int = warp.outputHeight
    val workingWidth: Int = warp.outputWidth
    val outputHeight: Int = downsample.outputHeight
    val outputWidth: Int = downsample.outputWidth

    init {
        require(psf.height == workingHeight && psf.width == workingWidth) {
            "PSF grid ${psf.height}x${psf.width} must match warp output grid ${workingHeight}x${workingWidth}."
        }
        require(downsample.height == workingHeight && downsample.width == workingWidth) {
            "Downsample input grid ${downsample.height}x${downsample.width} must match working grid ${workingHeight}x${workingWidth}."
        }
    }

    /** Applies W, then H, then D. */
    fun apply(input: DoubleArray): DoubleArray =
        downsample.apply(psf.apply(warp.apply(input)))

    /** Applies D^T, then H^T, then W^T. */
    fun adjoint(values: DoubleArray): DoubleArray =
        warp.adjoint(psf.adjoint(downsample.adjoint(values)))
}
