package com.sf12.superresolution

/**
 * Isolated Double-precision multi-frame data-term validation harness.
 * No optimizer iterations or parameter selection are performed here.
 * Each frame uses A_k = D H_k W_k and its exact composed adjoint.
 * The initial PSF control is the identity kernel [1.0] on both axes.
 */
internal class ExperimentalMultiFrameSolverHarness(
    motionFields: List<SrMotionField>,
    observedFrames: List<DoubleArray>,
    val scale: Int
) {
    internal data class Evaluation(val objective: Double, val gradient: DoubleArray)

    private val observations: List<DoubleArray>
    private val operators: List<FrameForwardOperator>
    val frameCount: Int get() = operators.size
    val latentHeight: Int
    val latentWidth: Int
    val observationHeight: Int
    val observationWidth: Int

    init {
        require(scale > 0) { "Scale must be positive." }
        require(motionFields.isNotEmpty()) { "At least one motion field is required." }
        require(motionFields.size == observedFrames.size) { "Motion-field and observation counts must match." }
        val width = motionFields.first().sourceWidth
        val height = motionFields.first().sourceHeight
        require(width > 0 && height > 0)
        require(motionFields.all { it.sourceWidth == width && it.sourceHeight == height }) {
            "All motion fields must share source dimensions."
        }
        latentWidth = Math.multiplyExact(width, scale)
        latentHeight = Math.multiplyExact(height, scale)
        observationWidth = width
        observationHeight = height
        val observationSize = Math.multiplyExact(width, height)
        observations = observedFrames.mapIndexed { index, frame ->
            require(frame.size == observationSize) {
                "Observed frame " + index + " has " + frame.size + " values; expected " + observationSize + "."
            }
            require(frame.all { it.isFinite() }) { "Observed frame must be finite." }
            frame.copyOf()
        }
        operators = motionFields.map { field ->
            val grid = SrMotionWarpGrid.fromMotionField(field, scale)
            val psf = SeparablePSF2D(
                latentHeight, latentWidth, doubleArrayOf(1.0), doubleArrayOf(1.0)
            )
            val downsample = AreaDownsample2D(latentHeight, latentWidth, scale)
            FrameForwardOperator(grid.asBilinearWarp(), psf, downsample)
        }
    }

    /** 0.5 * sum_k ||A_k x - b_k||^2; gradient = sum_k A_k^T(A_k x - b_k). */
    fun evaluate(latent: DoubleArray): Evaluation {
        require(latent.size == latentHeight * latentWidth) {
            "Latent input size does not match the high-resolution grid."
        }
        require(latent.all { it.isFinite() }) { "Latent input must be finite." }
        val gradient = DoubleArray(latent.size)
        var objective = 0.0
        for (frameIndex in operators.indices) {
            val predicted = operators[frameIndex].apply(latent)
            val observed = observations[frameIndex]
            val residual = DoubleArray(predicted.size)
            for (i in predicted.indices) {
                val error = predicted[i] - observed[i]
                residual[i] = error
                objective += 0.5 * error * error
            }
            val frameGradient = operators[frameIndex].adjoint(residual)
            for (i in gradient.indices) gradient[i] += frameGradient[i]
        }
        return Evaluation(objective, gradient)
    }

    /** Applies the normal operator H = sum_k A_k^T A_k without forming a matrix. */
    fun applyNormalOperator(values: DoubleArray): DoubleArray {
        require(values.size == latentHeight * latentWidth) {
            "Normal-operator input size does not match the high-resolution grid."
        }
        require(values.all { it.isFinite() }) { "Normal-operator input must be finite." }
        val result = DoubleArray(values.size)
        for (operator in operators) {
            val projected = operator.apply(values)
            val contribution = operator.adjoint(projected)
            for (i in result.indices) result[i] += contribution[i]
        }
        require(result.all { it.isFinite() }) { "Normal-operator result is not finite." }
        return result
    }

    fun predict(frameIndex: Int, latent: DoubleArray): DoubleArray {
        require(frameIndex in operators.indices) { "Frame index out of range." }
        require(latent.size == latentHeight * latentWidth) {
            "Latent input size does not match the high-resolution grid."
        }
        require(latent.all { it.isFinite() }) { "Latent input must be finite." }
        return operators[frameIndex].apply(latent)
    }

    fun applyFrameAdjoint(frameIndex: Int, values: DoubleArray): DoubleArray {
        require(frameIndex in operators.indices) { "Frame index out of range." }
        require(values.size == observationHeight * observationWidth) {
            "Observation input size does not match the low-resolution grid."
        }
        require(values.all { it.isFinite() }) { "Adjoint input must be finite." }
        return operators[frameIndex].adjoint(values)
    }
}
