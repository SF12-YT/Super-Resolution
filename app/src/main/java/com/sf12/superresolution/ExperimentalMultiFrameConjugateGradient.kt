package com.sf12.superresolution

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Isolated matrix-free conjugate-gradient optimizer for
 * J(x) = 0.5 * sum_k ||A_k x - b_k||^2.
 *
 * It operates only through ExperimentalMultiFrameSolverHarness. No image
 * priors, regularisation, clipping, sharpening, GPU work, or app-mode changes.
 * The normal operator is positive semidefinite; singular systems are allowed.
 */
internal class ExperimentalMultiFrameConjugateGradient(
    private val harness: ExperimentalMultiFrameSolverHarness
) {
    enum class Termination {
        CONVERGED,
        MAX_ITERATIONS,
        NON_POSITIVE_CURVATURE,
        NUMERICAL_BREAKDOWN
    }

    internal data class Iteration(
        val index: Int,
        val objective: Double,
        val gradientNorm: Double,
        val stepSize: Double
    )

    internal data class Result(
        val solution: DoubleArray,
        val termination: Termination,
        val converged: Boolean,
        val iterations: Int,
        val initialObjective: Double,
        val finalObjective: Double,
        val initialGradientNorm: Double,
        val finalGradientNorm: Double,
        val history: List<Iteration>
    )

    fun solve(
        initial: DoubleArray,
        maxIterations: Int = 200,
        relativeGradientTolerance: Double = 1e-8,
        absoluteGradientTolerance: Double = 1e-12
    ): Result {
        require(initial.size == harness.latentHeight * harness.latentWidth) {
            "Initial estimate dimensions do not match the latent grid."
        }
        require(initial.all { it.isFinite() }) { "Initial estimate must be finite." }
        require(maxIterations > 0) { "Maximum iterations must be positive." }
        require(relativeGradientTolerance.isFinite() && relativeGradientTolerance >= 0.0) {
            "Relative gradient tolerance must be finite and nonnegative."
        }
        require(absoluteGradientTolerance.isFinite() && absoluteGradientTolerance >= 0.0) {
            "Absolute gradient tolerance must be finite and nonnegative."
        }
        require(relativeGradientTolerance > 0.0 || absoluteGradientTolerance > 0.0) {
            "At least one gradient tolerance must be positive."
        }

        var x = initial.copyOf()
        var evaluation = harness.evaluate(x)
        require(evaluation.objective.isFinite() && evaluation.gradient.all { it.isFinite() }) {
            "Initial objective or gradient is not finite."
        }
        val initialObjective = evaluation.objective
        val initialGradientNorm = norm(evaluation.gradient)
        val targetGradientNorm = maxOf(
            absoluteGradientTolerance,
            relativeGradientTolerance * initialGradientNorm
        )
        val history = mutableListOf(
            Iteration(0, evaluation.objective, initialGradientNorm, 0.0)
        )

        if (initialGradientNorm <= targetGradientNorm) {
            return result(
                x, Termination.CONVERGED, 0, initialObjective,
                initialGradientNorm, evaluation, initialGradientNorm, history
            )
        }

        var residual = DoubleArray(evaluation.gradient.size) { -evaluation.gradient[it] }
        var direction = residual.copyOf()
        var residualSquared = dot(residual, residual)
        if (!residualSquared.isFinite() || residualSquared <= 0.0) {
            return result(
                x, Termination.NUMERICAL_BREAKDOWN, 0, initialObjective,
                initialGradientNorm, evaluation, initialGradientNorm, history
            )
        }

        var termination = Termination.MAX_ITERATIONS
        var completedIterations = 0

        for (iteration in 1..maxIterations) {
            val normalDirection = harness.applyNormalOperator(direction)
            val curvature = dot(direction, normalDirection)
            if (!curvature.isFinite()) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }
            if (curvature <= 0.0) {
                termination = Termination.NON_POSITIVE_CURVATURE
                break
            }

            val alpha = residualSquared / curvature
            if (!alpha.isFinite() || alpha <= 0.0) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }

            val candidate = DoubleArray(x.size) { x[it] + alpha * direction[it] }
            if (!candidate.all { it.isFinite() }) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }
            val candidateEvaluation = harness.evaluate(candidate)
            if (!candidateEvaluation.objective.isFinite() ||
                !candidateEvaluation.gradient.all { it.isFinite() }) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }

            // A quadratic CG step should not increase J. Permit only a small
            // floating-point summation envelope; never accept a material rise.
            val objectiveAllowance = 128.0 * Math.ulp(maxOf(1.0, abs(evaluation.objective)))
            if (candidateEvaluation.objective > evaluation.objective + objectiveAllowance) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }

            val nextResidual = DoubleArray(candidateEvaluation.gradient.size) {
                -candidateEvaluation.gradient[it]
            }
            val nextResidualSquared = dot(nextResidual, nextResidual)
            if (!nextResidualSquared.isFinite() || nextResidualSquared < 0.0) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }

            val nextGradientNorm = sqrt(nextResidualSquared)
            x = candidate
            evaluation = candidateEvaluation
            completedIterations = iteration
            history += Iteration(iteration, evaluation.objective, nextGradientNorm, alpha)

            if (nextGradientNorm <= targetGradientNorm) {
                termination = Termination.CONVERGED
                break
            }
            if (nextResidualSquared == 0.0 || residualSquared == 0.0) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }

            val beta = nextResidualSquared / residualSquared
            if (!beta.isFinite() || beta < 0.0) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }
            direction = DoubleArray(direction.size) {
                nextResidual[it] + beta * direction[it]
            }
            if (!direction.all { it.isFinite() }) {
                termination = Termination.NUMERICAL_BREAKDOWN
                break
            }
            residual = nextResidual
            residualSquared = nextResidualSquared
        }

        return result(
            x, termination, completedIterations, initialObjective,
            initialGradientNorm, evaluation, norm(evaluation.gradient), history
        )
    }

    private fun result(
        solution: DoubleArray,
        termination: Termination,
        iterations: Int,
        initialObjective: Double,
        initialGradientNorm: Double,
        evaluation: ExperimentalMultiFrameSolverHarness.Evaluation,
        finalGradientNorm: Double,
        history: List<Iteration>
    ) = Result(
        solution = solution.copyOf(),
        termination = termination,
        converged = termination == Termination.CONVERGED,
        iterations = iterations,
        initialObjective = initialObjective,
        finalObjective = evaluation.objective,
        initialGradientNorm = initialGradientNorm,
        finalGradientNorm = finalGradientNorm,
        history = history.toList()
    )

    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        require(a.size == b.size)
        var sum = 0.0
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }

    private fun norm(values: DoubleArray): Double = sqrt(dot(values, values))
}
