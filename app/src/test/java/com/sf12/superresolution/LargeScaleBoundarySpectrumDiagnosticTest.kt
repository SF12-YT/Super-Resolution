package com.sf12.superresolution

import java.io.File
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Isolated 3,072-variable A/B/C diagnostic; no production reconstruction code is changed. */
class LargeScaleBoundarySpectrumDiagnosticTest {
    private enum class Mode { A_ZERO, B_CLAMPED, C_INTERIOR }
    private enum class RestartInvariantFailurePolicy { STRICT, EXPLORATORY_NON_FATAL }

    private companion object {
        const val LR_W = 32
        const val LR_H = 24
        const val SCALE = 2
        const val HR_W = LR_W * SCALE
        const val HR_H = LR_H * SCALE
        const val N = HR_W * HR_H
        const val FRAMES = 5
        const val K = 8
        const val EIGEN_BLOCK_SIZE = 12
        const val EIGEN_MAX_ITERATIONS = 650
        const val PRECONDITIONER_TILE_SIZE = 8
        const val PRECONDITIONER_SHIFT_FACTOR = 1e-7
        const val EIGEN_RELATIVE_RESIDUAL_TOLERANCE = 2e-3
        const val EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE = 1e-8
        const val EIGEN_NEAR_ZERO_RELATIVE_OPERATOR_THRESHOLD = 1e-8
        const val EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE = 1e-9
        const val SLQ_PROBES = 8
        const val SLQ_COARSE = 48
        const val SLQ_FINE = 72
        const val CG_LIMIT = 120
        const val CG_REL = 1e-7
        const val CG_ABS = 1e-11
        const val SEED = 20261205
        const val INTER_RESTART_VECTOR_NORM_FLOOR = 1e-12
        const val INTER_RESTART_ORTHOGONALITY_TOLERANCE = 1e-10
        val RANK_FACTORS = doubleArrayOf(1e-8, 1e-9, 1e-10, 1e-11)
        var exploratoryTelemetryJson: String? = null
    }

    private fun dot(a: DoubleArray, b: DoubleArray): Double {
        require(a.size == b.size)
        var sum = 0.0
        for (i in a.indices) sum += a[i] * b[i]
        return sum
    }

    private fun norm(a: DoubleArray) = sqrt(dot(a, a))
    private data class ScalarAudit(
        val value: Double?, val valid: Boolean, val passed: Boolean?,
        val normA: Double? = null, val normB: Double? = null
    )
    private data class VectorPairAudit(val dot: ScalarAudit, val cosine: ScalarAudit)
    private data class InterRestartTracking(
        val crossSubspaceCosine: ScalarAudit, val previousLeftCorrectionResidualDot: ScalarAudit,
        val previousLeftCorrectionResidualCosine: ScalarAudit, val successiveLeftCorrectionCosine: ScalarAudit,
        val successiveRightCorrectionCosine: ScalarAudit, val rawRightResidualNorm: Double?,
        val rightResidualInnovationNorm: Double?, val appendedRightCorrectionNorm: Double?, val rightCorrectionSourceSide: String?
    )
    private data class InterRestartFailureContext(
        val restart: Int,
        val previousRightCorrectionSourceSide: String?,
        val currentRightCorrectionSourceSide: String?,
        val previousRawRightResidualNorm: Double?,
        val currentRawRightResidualNorm: Double?,
        val previousRightResidualInnovationNorm: Double?,
        val currentRightResidualInnovationNorm: Double?,
        val previousAppendedRightCorrectionNorm: Double?,
        val currentAppendedRightCorrectionNorm: Double?,
        val previousCorrectionActiveBasisProjectionFraction: Double?,
        val previousCorrectionRetainedSubspaceProjectionFraction: Double?,
        val previousCorrectionRetainedSubspaceEnergyFraction: Double?,
        val previousCorrectionDiscardedSubspaceNormFraction: Double?,
        val previousCorrectionDiscardedSubspaceEnergyFraction: Double?,
        val fallbackForwardImagePreviousCorrectionRawDot: Double?,
        val fallbackAdjointImagePreviousCorrectionNormalizedDot: Double?,
        val fallbackLeftResidualNormalizationScale: Double?,
        val fallbackAdjointIdentityRescaledDot: Double?,
        val fallbackAdjointIdentityAbsoluteError: Double?,
        val fallbackForwardImageLeftResidualCosine: Double?,
        val currentRawRightResidualPreviousCorrectionCosine: Double?,
        val currentRightInnovationPreviousCorrectionCosine: Double?,
        val fallbackAdjointImagePreviousCorrectionCosine: Double?,
        val fallbackPostMgsPreviousCorrectionCosine: Double?,
        val fallbackAcceptedCorrectionPreviousCorrectionCosine: Double?,
        val previousAcceptedRightCorrectionRestart: Int?,
        val previousAcceptedRightCorrectionRetainedIndex: Int?,
        val currentCorrectionRestart: Int,
        val currentCorrectionRetainedIndex: Int,
        val previousCorrectionPairingValid: Boolean?,
        val previousCorrectionDimensionMatches: Boolean?,
        val rightBasisPreOrthogonalityDefectFrobenius: Double?,
        val rightBasisPostOrthogonalityDefectFrobenius: Double?,
        val forwardPreviousCorrectionNorm: Double?,
        val leftResidualNorm: Double?,
        val previousRightCorrectionNorm: Double?,
        val adjointImageNorm: Double?,
        val cosineDenominatorRatioR: Double?,
        val cosineDenominatorRatioRInvalidReason: String?,
        val rawForwardLeftResidualCosine: Double?,
        val rawAdjointImagePreviousCorrectionCosine: Double?,
        val postMgsLeftResidualNorm: Double?,
        val postMgsAdjointImageNorm: Double?,
        val postMgsCosineDenominatorRatioR: Double?,
        val leftResidualRemovedNorm: Double?,
        val leftResidualOrthogonalizedNorm: Double?,
        val leftResidualRemovedEnergyFraction: Double?,
        val leftResidualOrthogonalizedEnergyFraction: Double?,
        val leftResidualDecompositionReconstructionError: Double?,
        val leftResidualRawRestartedLeftProjectionNormFraction: Double?,
        val leftResidualRawMaximumRestartedLeftCosine: Double?,
        val leftResidualRawPreviousAcceptedLeftCorrectionCosine: Double?,
        val leftResidualRawPreviousRawWeakestLeftResidualCosine: Double?,
        val leftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine: Double?,
        val leftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine: Double?,
        val candidateLeftNorm: Double?,
        val candidateLeftOrthogonalizedResidualDirectionCosine: Double?,
        val candidateLeftNormalizationScale: Double?,
        val rightProjectionBasisValid: Boolean?,
        val rightProjectionBasisSize: Int?,
        val rightPreviousCorrectionParallelNorm: Double?,
        val rightPreviousCorrectionPerpendicularNorm: Double?,
        val rightPreviousCorrectionPerpendicularEnergyFraction: Double?,
        val rightCandidateParallelNorm: Double?,
        val rightCandidatePerpendicularNorm: Double?,
        val rightCandidatePerpendicularEnergyFraction: Double?,
        val vParallelDotCPerp: Double?,
        val vPerpDotCPerp: Double?,
        val vPrevDotCPerp: Double?,
        val vParallelDotCPerpCosine: Double?,
        val vPerpDotCPerpCosine: Double?,
        val vPrevDotCPerpCosine: Double?,
        val rightPreviousCorrectionProjectionReconstructionError: Double?,
        val rightCandidateProjectionReconstructionError: Double?,
        val rightCandidateRawAdjointDirectionCosine: Double?,
        val rightCandidateRawAdjointNormRatio: Double?,
        val rightCandidateExpectedNormRatioFromLeftNormalization: Double?,
        val rightCandidateRawAdjointNormRatioRelativeError: Double?,
        val rightCandidatePerpVsActualPostMgsNorm: Double?,
        val rightCandidatePerpVsActualPostMgsDirectionCosine: Double?,
        val rightActualPostMgsReplayError: Double?,
        val rightActualPostMgsPreviousCorrectionCosine: Double?
    )
    private fun invalidScalarAudit(normA: Double? = null, normB: Double? = null) =
        ScalarAudit(null, false, null, normA, normB)
    private fun vectorPairAudit(a: DoubleArray?, b: DoubleArray?, checkTolerance: Boolean): VectorPairAudit {
        if (a == null || b == null || a.size != b.size)
            return VectorPairAudit(invalidScalarAudit(), invalidScalarAudit())
        val normA = norm(a); val normB = norm(b)
        if (!normA.isFinite() || !normB.isFinite() ||
            normA <= INTER_RESTART_VECTOR_NORM_FLOOR || normB <= INTER_RESTART_VECTOR_NORM_FLOOR) {
            val invalid = invalidScalarAudit(normA, normB)
            return VectorPairAudit(invalid, invalid)
        }
        val rawDot = dot(a, b)
        if (!rawDot.isFinite()) {
            val invalid = invalidScalarAudit(normA, normB)
            return VectorPairAudit(invalid, invalid)
        }
        val dotAudit = ScalarAudit(rawDot, true, null, normA, normB)
        val cosine = rawDot / normA / normB
        if (!cosine.isFinite())
            return VectorPairAudit(dotAudit, invalidScalarAudit(normA, normB))
        val passed = if (checkTolerance) abs(cosine) <= INTER_RESTART_ORTHOGONALITY_TOLERANCE else null
        return VectorPairAudit(dotAudit, ScalarAudit(cosine, true, passed, normA, normB))
    }
    private fun scalarAuditJson(a: ScalarAudit): String =
        """{"value":${a.value?.let { jnum(it) } ?: "null"},"valid":${a.valid},"passed":${a.passed?.toString() ?: "null"},"normA":${a.normA?.let { jnum(it) } ?: "null"},"normB":${a.normB?.let { jnum(it) } ?: "null"}}"""
    private fun scalarAuditDiagnostic(name: String, audit: ScalarAudit): String {
        val normA = audit.normA
        val normB = audit.normB
        return "$name(value=${audit.value}, valid=${audit.valid}, passed=${audit.passed}, " +
            "normA=${normA}, normAFinite=${normA?.isFinite()}, " +
            "normABelowFloor=${normA?.let { it.isFinite() && it <= INTER_RESTART_VECTOR_NORM_FLOOR }}, " +
            "normB=${normB}, normBFinite=${normB?.isFinite()}, " +
            "normBBelowFloor=${normB?.let { it.isFinite() && it <= INTER_RESTART_VECTOR_NORM_FLOOR }})"
    }
    private fun axpy(y: DoubleArray, a: Double, x: DoubleArray) {
        for (i in y.indices) y[i] += a * x[i]
    }
    private fun scale(x: DoubleArray, a: Double) = DoubleArray(x.size) { x[it] * a }

    private data class MotionSetup(
        val field: SrMotionField,
        val phase: Double,
        val dxPreview: FloatArray,
        val dyPreview: FloatArray
    )

    private fun motionField(width: Int, height: Int, phase: Double): MotionSetup {
        val columns = 17
        val rows = 13
        val sx = (width - 1f) / (columns - 1)
        val sy = (height - 1f) / (rows - 1)
        val dx = FloatArray(columns * rows)
        val dy = FloatArray(columns * rows)
        for (gy in 0 until rows) for (gx in 0 until columns) {
            val px = gx * sx.toDouble()
            val py = gy * sy.toDouble()
            val i = gy * columns + gx
            dx[i] = (kotlin.math.sin(2.0 * Math.PI * px / 8.0 + phase) *
                kotlin.math.cos(2.0 * Math.PI * py / 12.0 + phase * 0.35)).toFloat()
            dy[i] = (0.6 * kotlin.math.cos(2.0 * Math.PI * px / 10.0 + phase * 0.2) *
                kotlin.math.sin(2.0 * Math.PI * py / 9.0 + phase)).toFloat()
        }
        val field = SrMotionField(
            sourceWidth = width, sourceHeight = height,
            previewWidth = width, previewHeight = height,
            originX = 0f, originY = 0f,
            spacingX = sx, spacingY = sy,
            columns = columns, rows = rows,
            dxPreview = dx, dyPreview = dy,
            confidenceValues = FloatArray(columns * rows) { 1f }
        )
        return MotionSetup(field, phase, dx.copyOf(), dy.copyOf())
    }

    private fun sharedFields() = List(FRAMES) { motionField(LR_W, LR_H, it * 0.67) }

    /** Clamped E and its exact E^T scatter-add. */
    private class EdgeWarp(
        private val h: Int, private val w: Int,
        private val ys: DoubleArray, private val xs: DoubleArray
    ) {
        private fun clamp(i: Int, n: Int) = i.coerceIn(0, n - 1)
        fun apply(input: DoubleArray): DoubleArray {
            require(input.size == h * w)
            val out = DoubleArray(h * w)
            for (p in out.indices) {
                val y0 = kotlin.math.floor(ys[p]).toInt()
                val x0 = kotlin.math.floor(xs[p]).toInt()
                val fy = ys[p] - y0
                val fx = xs[p] - x0
                val ya = clamp(y0, h); val yb = clamp(y0 + 1, h)
                val xa = clamp(x0, w); val xb = clamp(x0 + 1, w)
                out[p] = input[ya*w+xa]*(1-fy)*(1-fx) + input[ya*w+xb]*(1-fy)*fx +
                    input[yb*w+xa]*fy*(1-fx) + input[yb*w+xb]*fy*fx
            }
            return out
        }
        fun adjoint(values: DoubleArray): DoubleArray {
            require(values.size == h * w)
            val out = DoubleArray(h * w)
            for (p in values.indices) {
                val y0 = kotlin.math.floor(ys[p]).toInt()
                val x0 = kotlin.math.floor(xs[p]).toInt()
                val fy = ys[p] - y0
                val fx = xs[p] - x0
                val ya = clamp(y0, h); val yb = clamp(y0 + 1, h)
                val xa = clamp(x0, w); val xb = clamp(x0 + 1, w)
                val v = values[p]
                out[ya*w+xa] += v*(1-fy)*(1-fx)
                out[ya*w+xb] += v*(1-fy)*fx
                out[yb*w+xa] += v*fy*(1-fx)
                out[yb*w+xb] += v*fy*fx
            }
            return out
        }
    }

    private class Frame(
        private val zero: FrameForwardOperator?,
        private val edge: EdgeWarp?,
        private val down: AreaDownsample2D,
        val mask: DoubleArray
    ) {
        fun apply(x: DoubleArray): DoubleArray {
            val raw = if (zero != null) zero.apply(x) else down.apply(requireNotNull(edge).apply(x))
            return DoubleArray(raw.size) { raw[it] * mask[it] }
        }
        fun adjoint(y: DoubleArray): DoubleArray {
            val masked = DoubleArray(y.size) { y[it] * mask[it] }
            return if (zero != null) zero.adjoint(masked)
                else requireNotNull(edge).adjoint(down.adjoint(masked))
        }
        fun maskObservation(y: DoubleArray) = DoubleArray(y.size) { y[it] * mask[it] }
    }

    private fun buildFrames(mode: Mode, fields: List<MotionSetup>): List<Frame> {
        val down = AreaDownsample2D(HR_H, HR_W, SCALE)
        return fields.map { setup ->
            val grid = SrMotionWarpGrid.fromMotionField(setup.field, SCALE)
            val mask = DoubleArray(LR_W * LR_H) { i ->
                if (mode != Mode.C_INTERIOR) 1.0 else {
                    val x = i % LR_W; val y = i / LR_W
                    if (x in 1 until LR_W-1 && y in 1 until LR_H-1) 1.0 else 0.0
                }
            }
            when (mode) {
                Mode.A_ZERO, Mode.C_INTERIOR -> {
                    val identity = SeparablePSF2D(HR_H, HR_W, doubleArrayOf(1.0), doubleArrayOf(1.0))
                    Frame(FrameForwardOperator(grid.asBilinearWarp(), identity, down), null, down, mask)
                }
                Mode.B_CLAMPED -> Frame(null, EdgeWarp(HR_H, HR_W, grid.sourceY, grid.sourceX), down, mask)
            }
        }
    }

    private data class Evaluation(val objective: Double, val gradient: DoubleArray)

    private inner class SystemModel(val mode: Mode, val frames: List<Frame>, raw: List<DoubleArray>) {
        val observations = raw.mapIndexed { i, value -> frames[i].maskObservation(value) }
        val measurements = frames.sumOf { it.mask.count { v -> v != 0.0 } }
        fun normal(x: DoubleArray): DoubleArray {
            val out = DoubleArray(N)
            for (frame in frames) axpy(out, 1.0, frame.adjoint(frame.apply(x)))
            return out
        }
        fun evaluate(x: DoubleArray): Evaluation {
            var objective = 0.0
            val gradient = DoubleArray(N)
            for (i in frames.indices) {
                val predicted = frames[i].apply(x)
                val residual = DoubleArray(predicted.size) { predicted[it] - observations[i][it] }
                for (v in residual) objective += 0.5 * v * v
                axpy(gradient, 1.0, frames[i].adjoint(residual))
            }
            return Evaluation(objective, gradient)
        }
        fun parityError(i: Int, x: DoubleArray, y: DoubleArray): Double {
            val lhs = dot(frames[i].apply(x), y)
            val rhs = dot(x, frames[i].adjoint(y))
            return abs(lhs-rhs) / max(1.0, max(abs(lhs), abs(rhs)))
        }
    }

    private data class CgPoint(
        val iteration: Int, val objective: Double, val normalizedObjective: Double,
        val gradientNorm: Double, val normalizedGradientNorm: Double, val step: Double
    )
    private data class CgResult(val termination: String, val history: List<CgPoint>)

    private fun runCg(model: SystemModel, initial: DoubleArray): CgResult {
        var x = initial.copyOf()
        var evaluation = model.evaluate(x)
        var gradient = evaluation.gradient
        val initialNorm = norm(gradient)
        val target = max(CG_ABS, CG_REL * initialNorm)
        val sqrtM = sqrt(model.measurements.toDouble())
        val history = mutableListOf(CgPoint(0, evaluation.objective,
            evaluation.objective/model.measurements, initialNorm, initialNorm/sqrtM, 0.0))
        if (initialNorm <= target) return CgResult("CONVERGED", history)
        val initialResidual = scale(gradient, -1.0)
        var direction = initialResidual.copyOf()
        var rr = dot(initialResidual, initialResidual)
        var termination = "MAX_ITERATIONS"
        for (it in 1..CG_LIMIT) {
            val hd = model.normal(direction)
            val curvature = dot(direction, hd)
            if (!curvature.isFinite()) { termination = "NUMERICAL_BREAKDOWN"; break }
            if (curvature <= 0.0) { termination = "NON_POSITIVE_CURVATURE"; break }
            val alpha = rr / curvature
            if (!alpha.isFinite() || alpha <= 0.0) { termination = "NUMERICAL_BREAKDOWN"; break }
            val candidate = DoubleArray(N) { i -> x[i] + alpha * direction[i] }
            val next = model.evaluate(candidate)
            val allowance = 128.0 * Math.ulp(max(1.0, abs(evaluation.objective)))
            if (next.objective > evaluation.objective + allowance) { termination = "OBJECTIVE_INCREASE"; break }
            x = candidate
            evaluation = next
            gradient = next.gradient
            val nextResidual = scale(gradient, -1.0)
            val nextRr = dot(nextResidual, nextResidual)
            if (!nextRr.isFinite()) { termination = "NUMERICAL_BREAKDOWN"; break }
            val gnorm = sqrt(nextRr)
            history += CgPoint(it, next.objective, next.objective/model.measurements,
                gnorm, gnorm/sqrtM, alpha)
            if (gnorm <= target) { termination = "CONVERGED"; break }
            if (nextRr <= 0.0 || rr <= 0.0) { termination = "NUMERICAL_BREAKDOWN"; break }
            val beta = nextRr / rr
            if (!beta.isFinite() || beta < 0.0) { termination = "NUMERICAL_BREAKDOWN"; break }
            direction = DoubleArray(N) { nextResidual[it] + beta * direction[it] }
            rr = nextRr
        }
        return CgResult(termination, history)
    }


    private data class Eigen(val values: DoubleArray, val vectors: Array<DoubleArray>)

    /** Implicit-shift QL eigensolver for symmetric tridiagonal Lanczos matrices. */
    private fun tridiagonalEigen(diagonal: DoubleArray, off: DoubleArray): Eigen {
        val n = diagonal.size
        require(n > 0 && off.size == n-1)
        val d = diagonal.copyOf()
        val e = DoubleArray(n)
        for (i in off.indices) e[i] = off[i]
        val z = Array(n) { r -> DoubleArray(n) { c -> if (r==c) 1.0 else 0.0 } }
        for (l in 0 until n) {
            var iterations = 0
            while (true) {
                var m = l
                while (m < n-1) {
                    val scale = abs(d[m]) + abs(d[m+1])
                    if (abs(e[m]) + scale == scale) break
                    m++
                }
                if (m == l) break
                check(iterations++ < 80) { "Tridiagonal QL failed at index $l" }
                var g = (d[l+1]-d[l])/(2.0*e[l])
                var r = hypot(g, 1.0)
                g = d[m]-d[l]+e[l]/(g + if (g >= 0.0) r else -r)
                var s = 1.0; var c = 1.0; var p = 0.0
                for (i in m-1 downTo l) {
                    val f = s*e[i]
                    val b = c*e[i]
                    if (abs(f)+abs(g) == 0.0) {
                        c=1.0; s=0.0; e[i+1]=0.0
                    } else if (abs(f) >= abs(g)) {
                        c=g/f; r=hypot(c,1.0); e[i+1]=f*r; s=1.0/r; c*=s
                    } else {
                        s=f/g; r=hypot(s,1.0); e[i+1]=g*r; c=1.0/r; s*=c
                    }
                    g=d[i+1]-p
                    r=(d[i]-g)*s+2.0*c*b
                    p=s*r
                    d[i+1]=g+p
                    g=c*r-b
                    for (row in 0 until n) {
                        val zi=z[row][i]; val zj=z[row][i+1]
                        z[row][i+1]=s*zi+c*zj
                        z[row][i]=c*zi-s*zj
                    }
                }
                d[l]-=p; e[l]=g; e[m]=0.0
            }
        }
        val order=(0 until n).sortedBy { d[it] }
        return Eigen(DoubleArray(n){d[order[it]]},
            Array(n){r->DoubleArray(n){c->z[r][order[c]]}})
    }

    /** Cyclic Jacobi is used only on small Rayleigh-Ritz and k-by-k matrices. */
    private fun symmetricEigen(input: Array<DoubleArray>): Eigen {
        val n=input.size
        val a=Array(n){input[it].copyOf()}
        val v=Array(n){r->DoubleArray(n){c->if(r==c)1.0 else 0.0}}
        for (sweep in 0 until 100) {
            var largest=0.0; var scale=1.0
            for (i in 0 until n) { scale=max(scale,abs(a[i][i])); for(j in i+1 until n) largest=max(largest,abs(a[i][j])) }
            if (largest <= 2e-14*scale) break
            val threshold=2e-14*scale
            for(p in 0 until n-1) for(q in p+1 until n) {
                val apq=a[p][q]
                if(abs(apq)<=threshold) continue
                val tau=(a[q][q]-a[p][p])/(2.0*apq)
                val t=if(tau>=0.0) 1.0/(tau+hypot(tau,1.0)) else -1.0/(-tau+hypot(tau,1.0))
                val c=1.0/hypot(1.0,t); val s=t*c
                val app=a[p][p]; val aqq=a[q][q]
                a[p][p]=app-t*apq; a[q][q]=aqq+t*apq; a[p][q]=0.0; a[q][p]=0.0
                for(k in 0 until n) if(k!=p && k!=q) {
                    val kp=a[k][p]; val kq=a[k][q]
                    a[k][p]=c*kp-s*kq; a[p][k]=a[k][p]
                    a[k][q]=s*kp+c*kq; a[q][k]=a[k][q]
                }
                for(k in 0 until n) { val kp=v[k][p]; val kq=v[k][q]; v[k][p]=c*kp-s*kq; v[k][q]=s*kp+c*kq }
            }
        }
        val order=(0 until n).sortedBy { a[it][it] }
        return Eigen(DoubleArray(n){a[order[it]][order[it]]},Array(n){r->DoubleArray(n){c->v[r][order[c]]}})
    }

    private data class Lanczos(
        val basis: List<DoubleArray>, val diagonal: DoubleArray,
        val off: DoubleArray, val terminalBeta: Double
    )

    /** Multi-pass full re-orthogonalized matrix-free Lanczos. */
    private fun lanczos(op: (DoubleArray)->DoubleArray, initial: DoubleArray, steps: Int): Lanczos {
        var q=scale(initial,1.0/norm(initial))
        var previous=DoubleArray(q.size)
        var previousBeta=0.0
        val basis=ArrayList<DoubleArray>(steps)
        val diagonal=ArrayList<Double>(steps)
        val off=ArrayList<Double>(steps-1)
        var terminal=0.0
        for(step in 0 until steps) {
            basis.add(q.copyOf())
            val w=op(q)
            if(step>0) axpy(w,-previousBeta,previous)
            val alpha=dot(q,w)
            axpy(w,-alpha,q)
            repeat(2) { for (v in basis) axpy(w,-dot(v,w),v) }
            val beta=norm(w)
            diagonal.add(alpha)
            terminal=beta
            if(step==steps-1 || beta<=1e-14) break
            off.add(beta)
            previous=q
            q=scale(w,1.0/beta)
            previousBeta=beta
        }
        return Lanczos(basis,diagonal.toDoubleArray(),off.toDoubleArray(),terminal)
    }

    private data class MeasurementRow(
        val outputIndex: Int,
        val indices: IntArray,
        val weights: DoubleArray
    )

private data class ModularPrimeRank(
        val prime: Long,
        val rank: Int,
        val dimension: Int,
        val nonzeroEntries: Int,
        val eliminationUpdates: Long
    )

    private data class ModularRankCertificate(
        val minorDimension: Int,
        val minorNonzeroEntries: Int,
        val primeResults: List<ModularPrimeRank>,
        val exactRankLowerBound: Int,
        val exactRankCertified: Boolean
    )

    private data class StructuralRankCheck(
        val rows: Int, val columns: Int, val nonzeroEntries: Int, val zeroColumns: Int,
        val structuralRank: Int, val structuralNullityLowerBound: Int,
        val minimumVertexCoverRows: Int, val minimumVertexCoverColumns: Int,
        val minimumVertexCoverSize: Int, val vertexCoverCoversEveryEdge: Boolean,
        val sparseNormalParityMaximumRelativeError: Double,
        val modularRankCertificate: ModularRankCertificate
    )

    private fun modularPower(base: Long, exponent: Long, prime: Long): Long {
        var value = base % prime
        var power = exponent
        var result = 1L
        while (power > 0L) {
            if ((power and 1L) != 0L) result = (result * value) % prime
            value = (value * value) % prime
            power = power ushr 1
        }
        return result
    }

    /**
     * Maps the exact finite-binary64 value into an odd prime field.
     * Every finite Double is sign * significand * 2^exponent, so its only
     * denominator is a power of two and is invertible modulo either prime.
     */
    private fun exactDoubleResidue(value: Double, prime: Long): Long {
        require(value.isFinite())
        if (value == 0.0) return 0L
        val bits = java.lang.Double.doubleToRawLongBits(value)
        val exponentBits = ((bits ushr 52) and 0x7ffL).toInt()
        check(exponentBits != 0x7ff) { "Non-finite coefficient in modular rank matrix" }
        val fraction = bits and 0x000fffffffffffffL
        val significand = if (exponentBits == 0) fraction else (1L shl 52) or fraction
        val exponent2 = if (exponentBits == 0) -1074 else exponentBits - 1075
        var residue = significand % prime
        val powerOfTwoExponent = if (exponent2 >= 0) {
            exponent2.toLong()
        } else {
            prime - 1L + exponent2.toLong()
        }
        residue = (residue * modularPower(2L, powerOfTwoExponent, prime)) % prime
        if (bits < 0L) residue = (prime - residue) % prime
        return residue
    }

    /**
     * Computes the rank of the maximum-matching square minor over GF(prime).
     * A full-rank result proves that minor's exact dyadic-rational determinant
     * is nonzero; the structural matching/cover then supplies the matching
     * upper bound for the complete measurement matrix.
     */
    private fun modularRankOfMatchedMinor(
        rows: List<MeasurementRow>,
        matchedRows: IntArray,
        matchedColumns: IntArray,
        columnCount: Int,
        prime: Long
    ): ModularPrimeRank {
        require(matchedRows.size == matchedColumns.size)
        val n = matchedRows.size
        val columnToMinor = IntArray(columnCount) { -1 }
        for (minorColumn in matchedColumns.indices) {
            val sourceColumn = matchedColumns[minorColumn]
            require(sourceColumn in 0 until columnCount && columnToMinor[sourceColumn] == -1)
            columnToMinor[sourceColumn] = minorColumn
        }

        val matrixRows = Array(n) { java.util.TreeMap<Int, Long>() }
        val columnRows = Array(n) { java.util.TreeSet<Int>() }
        var initialNonzeroEntries = 0
        for (minorRow in 0 until n) {
            val sourceRow = rows[matchedRows[minorRow]]
            for (entry in sourceRow.indices.indices) {
                val minorColumn = columnToMinor[sourceRow.indices[entry]]
                if (minorColumn < 0) continue
                val residue = exactDoubleResidue(sourceRow.weights[entry], prime)
                if (residue != 0L) {
                    check(matrixRows[minorRow].put(minorColumn, residue) == null)
                    columnRows[minorColumn].add(minorRow)
                    initialNonzeroEntries++
                }
            }
        }

        var rank = 0
        var eliminationUpdates = 0L
        for (column in 0 until n) {
            var pivotRow = -1
            var bestDegree = Int.MAX_VALUE
            for (candidate in columnRows[column].tailSet(column)) {
                val degree = matrixRows[candidate].size
                if (degree < bestDegree) {
                    bestDegree = degree
                    pivotRow = candidate
                }
            }
            if (pivotRow < 0) break

            if (pivotRow != column) {
                val currentColumns = matrixRows[column].keys.toList()
                val pivotColumns = matrixRows[pivotRow].keys.toList()
                for (sourceColumn in currentColumns) columnRows[sourceColumn].remove(column)
                for (sourceColumn in pivotColumns) columnRows[sourceColumn].remove(pivotRow)
                for (sourceColumn in currentColumns) columnRows[sourceColumn].add(pivotRow)
                for (sourceColumn in pivotColumns) columnRows[sourceColumn].add(column)
                val temporary = matrixRows[column]
                matrixRows[column] = matrixRows[pivotRow]
                matrixRows[pivotRow] = temporary
            }

            val pivotValue = matrixRows[column][column]
                ?: error("Modular pivot missing at column $column for prime $prime")
            val pivotInverse = modularPower(pivotValue, prime - 2L, prime)
            val pivotEntries = matrixRows[column].entries
                .filter { it.key > column }
                .map { it.key to it.value }
            val targetRows = columnRows[column].tailSet(column + 1).toList()
            for (targetRow in targetRows) {
                val coefficient = matrixRows[targetRow].remove(column) ?: continue
                columnRows[column].remove(targetRow)
                val factor = (coefficient * pivotInverse) % prime
                for ((targetColumn, pivotEntry) in pivotEntries) {
                    val oldValue = matrixRows[targetRow][targetColumn] ?: 0L
                    val product = (factor * pivotEntry) % prime
                    val newValue = if (oldValue >= product) {
                        oldValue - product
                    } else {
                        oldValue + prime - product
                    }
                    eliminationUpdates++
                    when {
                        newValue == 0L -> if (oldValue != 0L) {
                            matrixRows[targetRow].remove(targetColumn)
                            columnRows[targetColumn].remove(targetRow)
                        }
                        oldValue == 0L -> {
                            matrixRows[targetRow][targetColumn] = newValue
                            columnRows[targetColumn].add(targetRow)
                        }
                        else -> matrixRows[targetRow][targetColumn] = newValue
                    }
                }
            }

            for (pivotColumn in matrixRows[column].keys.toList()) {
                columnRows[pivotColumn].remove(column)
            }
            matrixRows[column].clear()
            columnRows[column].clear()
            rank++
        }

        return ModularPrimeRank(
            prime = prime,
            rank = rank,
            dimension = n,
            nonzeroEntries = initialNonzeroEntries,
            eliminationUpdates = eliminationUpdates
        )
    }

    private data class SingularRitzCheck(
        val singularValueRitz: Double,
        val leftResidualNorm: Double,
        val rightResidualNorm: Double,
        val relativeTwoSidedResidual: Double
    )
    private data class BasisRankAudit(
        val originalRowCount: Int,
        val originalColumnCount: Int,
        val postCleaningColumnCount: Int,
        val sigmaMax: Double,
        val fixedTolerance: Double,
        val preSingularValues: DoubleArray,
        val postSingularValues: DoubleArray,
        val preCleaningRank: Int,
        val postCleaningRank: Int,
        val preSmallestKeptSingularValue: Double?,
        val preLargestDroppedSingularValue: Double?,
        val postSmallestKeptSingularValue: Double?,
        val postLargestDroppedSingularValue: Double?,
        val rankDropCount: Int,
        val rankCollapsedToZero: Boolean,
        val rankIncreaseAnomaly: Boolean,
        val preEmptyInputBasis: Boolean,
        val postEmptyInputBasis: Boolean,
        val preNumericalRankZeroFromSpectrum: Boolean,
        val postNumericalRankZeroFromSpectrum: Boolean,
        val preOrthogonalityDefectFrobenius: Double,
        val postOrthogonalityDefectFrobenius: Double,
        val toleranceFormula: String = "epsilon_machine * max(original_m, original_n) * raw_sigma_max",
        val rankBoundarySemantics: String = "kept iff singular_value > fixed_tau; dropped iff singular_value <= fixed_tau"
    )
    private data class BasisCheckpointAudit(
        val checkpoint: String,
        val left: BasisRankAudit,
        val right: BasisRankAudit
    )
    private data class DiscardedRitzVectors(
        val left: List<DoubleArray>,
        val right: List<DoubleArray>
    )
    private data class SubspaceOverlapSideAudit(
        val retainedRank: Int,
        val discardedRank: Int,
        val crossGram: Array<DoubleArray>,
        val alignmentSingularValues: DoubleArray,
        val etaAlignment: Double,
        val etaResidual: Double,
        val principalAnglesRadians: DoubleArray,
        val referenceNormSquared: Double?,
        val retainedReferenceEnergy: Double?,
        val discardedReferenceEnergy: Double?,
        val retainedReferenceEnergyFraction: Double?,
        val discardedReferenceEnergyFraction: Double?
    )
    private data class RetainedDiscardedOverlapAudit(
        val left: SubspaceOverlapSideAudit,
        val right: SubspaceOverlapSideAudit,
        val energiesAreAdditive: Boolean = false
    )
    private data class SmallCoreSvd(
        val singularValues: DoubleArray,
        /** Row = right-space coordinate; column = singular vector. */
        val rightVectors: Array<DoubleArray>,
        val sweeps: Int,
        val converged: Boolean
    )
    private data class GolubKahanDiagnostic(
        val rows: Int,
        val columns: Int,
        val steps: Int,
        val startingSeed: Int,
        val maximumBasisOrthogonalityLeakage: Double,
        val projectedCoreOffBidiagonalRelativeFrobenius: Double,
        val projectedSingularValueMaximum: Double,
        val oneSidedJacobiSweeps: Int,
        val oneSidedJacobiConverged: Boolean,
        val smallestRitzPairs: List<SingularRitzCheck>,
        val weakestRitzPairsConverged: Boolean,
        val relativeResidualTolerance: Double
    )

    private fun sparseMeasurementApply(rows: List<MeasurementRow>, vector: DoubleArray): DoubleArray {
        val output = DoubleArray(rows.size)
        for (rowIndex in rows.indices) {
            val row = rows[rowIndex]
            var value = 0.0
            for (entry in row.indices.indices) value += row.weights[entry] * vector[row.indices[entry]]
            output[rowIndex] = value
        }
        return output
    }

    private fun sparseMeasurementAdjoint(
        rows: List<MeasurementRow>, values: DoubleArray, columnCount: Int
    ): DoubleArray {
        require(values.size == rows.size)
        val output = DoubleArray(columnCount)
        for (rowIndex in rows.indices) {
            val row = rows[rowIndex]
            val value = values[rowIndex]
            for (entry in row.indices.indices) output[row.indices[entry]] += row.weights[entry] * value
        }
        return output
    }

    /** Two-pass modified Gram-Schmidt; returns largest post-pass leakage. */
    private fun reorthogonalize(vector: DoubleArray, basis: List<DoubleArray>): Double {
        repeat(2) {
            for (basisVector in basis) {
                val coefficient = dot(basisVector, vector)
                axpy(vector, -coefficient, basisVector)
            }
        }
        var maximumLeakage = 0.0
        for (basisVector in basis) maximumLeakage = max(maximumLeakage, abs(dot(basisVector, vector)))
        return maximumLeakage
    }

    /** One-sided Jacobi SVD of a small rectangular core; never forms core^T*core. */
    private fun oneSidedJacobiSvd(input: Array<DoubleArray>, maximumSweeps: Int = 80): SmallCoreSvd {
        val rowCount = input.size
        require(rowCount > 0)
        val columnCount = input[0].size
        require(columnCount > 0 && input.all { it.size == columnCount })
        val work = Array(rowCount) { input[it].copyOf() }
        val rotations = Array(columnCount) { row ->
            DoubleArray(columnCount) { column -> if (row == column) 1.0 else 0.0 }
        }
        var completedSweeps = 0
        var converged = false
        for (sweep in 0 until maximumSweeps) {
            var changed = false
            for (p in 0 until columnCount - 1) for (q in p + 1 until columnCount) {
                var alpha = 0.0
                var beta = 0.0
                var gamma = 0.0
                for (row in 0 until rowCount) {
                    val vp = work[row][p]
                    val vq = work[row][q]
                    alpha += vp * vp
                    beta += vq * vq
                    gamma += vp * vq
                }
                if (alpha <= 0.0 || beta <= 0.0 || abs(gamma) <= 4e-15 * sqrt(alpha * beta)) continue
                val tau = (beta - alpha) / (2.0 * gamma)
                val t = if (tau >= 0.0) 1.0 / (tau + hypot(tau, 1.0))
                    else -1.0 / (-tau + hypot(tau, 1.0))
                val cosine = 1.0 / hypot(1.0, t)
                val sine = t * cosine
                for (row in 0 until rowCount) {
                    val oldP = work[row][p]
                    val oldQ = work[row][q]
                    work[row][p] = cosine * oldP - sine * oldQ
                    work[row][q] = sine * oldP + cosine * oldQ
                }
                for (row in 0 until columnCount) {
                    val oldP = rotations[row][p]
                    val oldQ = rotations[row][q]
                    rotations[row][p] = cosine * oldP - sine * oldQ
                    rotations[row][q] = sine * oldP + cosine * oldQ
                }
                changed = true
            }
            completedSweeps = sweep + 1
            if (!changed) {
                converged = true
                break
            }
        }
        val unsortedValues = DoubleArray(columnCount) { column ->
            var squaredNorm = 0.0
            for (row in 0 until rowCount) squaredNorm += work[row][column] * work[row][column]
            sqrt(squaredNorm)
        }
        val order = (0 until columnCount).sortedBy { unsortedValues[it] }
        val singularValues = DoubleArray(columnCount) { unsortedValues[order[it]] }
        val rightVectors = Array(columnCount) { row ->
            DoubleArray(columnCount) { column -> rotations[row][order[column]] }
        }
        return SmallCoreSvd(singularValues, rightVectors, completedSweeps, converged)
    }

    private fun basisColumnMatrix(columns: List<DoubleArray>, rowCount: Int): Array<DoubleArray> {
        require(columns.all { it.size == rowCount })
        return Array(rowCount) { row -> DoubleArray(columns.size) { column -> columns[column][row] } }
    }

    private fun basisOrthogonalityDefectFrobenius(columns: List<DoubleArray>, rowCount: Int): Double {
        if (columns.isEmpty()) return 0.0
        require(columns.all { it.size == rowCount })
        var squared = 0.0
        for (i in columns.indices) for (j in columns.indices) {
            val target = if (i == j) 1.0 else 0.0
            val error = dot(columns[i], columns[j]) - target
            squared += error * error
        }
        return sqrt(squared)
    }

    /**
     * Audits raw and cleaned column bases against one tolerance derived only
     * from the original raw dimensions and raw sigma_max. The cleaned pass
     * deliberately reuses that exact threshold even if its column count changes.
     */
    private fun auditBasisPair(
        rawColumns: List<DoubleArray>,
        cleanedColumns: List<DoubleArray>,
        originalRowCount: Int,
        originalColumnCount: Int
    ): BasisRankAudit {
        require(originalRowCount >= 0 && originalColumnCount >= 0)
        require(rawColumns.size == originalColumnCount) {
            "Raw basis has ${rawColumns.size} columns; original count is $originalColumnCount"
        }
        require(rawColumns.all { it.size == originalRowCount })
        require(cleanedColumns.all { it.size == originalRowCount })

        fun singularValues(columns: List<DoubleArray>): DoubleArray {
            if (columns.isEmpty() || originalRowCount == 0) return DoubleArray(0)
            return oneSidedJacobiSvd(basisColumnMatrix(columns, originalRowCount)).singularValues
        }
        val preValues = singularValues(rawColumns)
        val sigmaMax = preValues.lastOrNull() ?: 0.0
        val fixedTolerance = Math.ulp(1.0) * max(originalRowCount, originalColumnCount) * sigmaMax
        val postValues = singularValues(cleanedColumns)
        val preEmpty = rawColumns.isEmpty() || preValues.isEmpty()
        val postEmpty = cleanedColumns.isEmpty() || postValues.isEmpty()
        val preRank = if (preEmpty) 0 else preValues.count { it > fixedTolerance }
        val postRank = if (postEmpty) 0 else postValues.count { it > fixedTolerance }
        val preNumericalZero = !preEmpty && preValues.none { it > fixedTolerance }
        val postNumericalZero = !postEmpty && postValues.none { it > fixedTolerance }
        val rankDrop = preRank - postRank
        fun smallestKept(values: DoubleArray): Double? = values.filter { it > fixedTolerance }.minOrNull()
        fun largestDropped(values: DoubleArray): Double? = values.filter { it <= fixedTolerance }.maxOrNull()
        return BasisRankAudit(
            originalRowCount = originalRowCount,
            originalColumnCount = originalColumnCount,
            postCleaningColumnCount = cleanedColumns.size,
            sigmaMax = sigmaMax,
            fixedTolerance = fixedTolerance,
            preSingularValues = preValues,
            postSingularValues = postValues,
            preCleaningRank = preRank,
            postCleaningRank = postRank,
            preSmallestKeptSingularValue = smallestKept(preValues),
            preLargestDroppedSingularValue = largestDropped(preValues),
            postSmallestKeptSingularValue = smallestKept(postValues),
            postLargestDroppedSingularValue = largestDropped(postValues),
            rankDropCount = rankDrop,
            rankCollapsedToZero = preRank > 0 && postRank == 0,
            rankIncreaseAnomaly = rankDrop < 0,
            preEmptyInputBasis = preEmpty,
            postEmptyInputBasis = postEmpty,
            preNumericalRankZeroFromSpectrum = preNumericalZero,
            postNumericalRankZeroFromSpectrum = postNumericalZero,
            preOrthogonalityDefectFrobenius =
                basisOrthogonalityDefectFrobenius(rawColumns, originalRowCount),
            postOrthogonalityDefectFrobenius =
                basisOrthogonalityDefectFrobenius(cleanedColumns, originalRowCount)
        )
    }

    private fun cleanedBasisByTwoPassMgs(columns: List<DoubleArray>): List<DoubleArray> {
        if (columns.isEmpty()) return emptyList()
        val rowCount = columns.first().size
        require(columns.all { it.size == rowCount })
        val cleaned = mutableListOf<DoubleArray>()
        for (column in columns) {
            val candidate = column.copyOf()
            repeat(2) { for (basis in cleaned) axpy(candidate, -dot(basis, candidate), basis) }
            val candidateNorm = norm(candidate)
            if (candidateNorm > 0.0 && candidateNorm.isFinite()) {
                cleaned += scale(candidate, 1.0 / candidateNorm)
            }
        }
        return cleaned
    }

    /** Stable Euclidean norm that does not square values at their original scale. */
    private fun stableDiagnosticNorm(vector: DoubleArray): Double {
        var result = 0.0
        for (value in vector) {
            if (!value.isFinite()) return Double.NaN
            result = hypot(result, value)
        }
        return result
    }

    private fun safeCosineDenominatorRatioR(
        forwardPreviousCorrectionNorm: Double?,
        leftResidualNorm: Double?,
        previousRightCorrectionNorm: Double?,
        adjointImageNorm: Double?
    ): Double? {
        val values = listOf(
            forwardPreviousCorrectionNorm, leftResidualNorm,
            previousRightCorrectionNorm, adjointImageNorm
        )
        if (values.any { it == null || !it.isFinite() || it < 0.0 }) return null
        val rightNorm = previousRightCorrectionNorm ?: return null
        val adjointNorm = adjointImageNorm ?: return null
        if (rightNorm == 0.0 || adjointNorm == 0.0) return null
        val denominator = rightNorm * adjointNorm
        if (!denominator.isFinite() || denominator < java.lang.Double.MIN_NORMAL) return null
        val numerator = (forwardPreviousCorrectionNorm ?: return null) *
            (leftResidualNorm ?: return null)
        return numerator / denominator
    }
    /**
     * Scale-independent diagnostic cosine. Unlike vectorPairAudit, this does not
     * apply the invariant's absolute norm floor to residual vectors.
     */
    private fun stableDiagnosticCosine(a: DoubleArray?, b: DoubleArray?): Double? {
        if (a == null || b == null || a.isEmpty() || a.size != b.size) return null
        val scaleA = a.maxOf { abs(it) }
        val scaleB = b.maxOf { abs(it) }
        if (!scaleA.isFinite() || !scaleB.isFinite() || scaleA == 0.0 || scaleB == 0.0) return null
        val scaledA = DoubleArray(a.size) { a[it] / scaleA }
        val scaledB = DoubleArray(b.size) { b[it] / scaleB }
        val normA = stableDiagnosticNorm(scaledA)
        val normB = stableDiagnosticNorm(scaledB)
        if (!(normA > 0.0) || !(normB > 0.0) || !normA.isFinite() || !normB.isFinite()) return null
        var scaledDot = 0.0
        for (i in scaledA.indices) scaledDot += (scaledA[i] / normA) * (scaledB[i] / normB)
        if (!scaledDot.isFinite() || abs(scaledDot) > 1.0 + 1e-9) return null
        return scaledDot.coerceIn(-1.0, 1.0)
    }

    private fun signedRitzCouplingCosines(
        vector: DoubleArray,
        ritzPairs: List<LiftedSingularRitz>,
        leftSide: Boolean
    ): List<Double?> = ritzPairs.map { pair ->
        stableDiagnosticCosine(vector, if (leftSide) pair.leftVector else pair.rightVector)
    }

    private fun candidateRitzCouplingAudit(
        sourceSide: String,
        sourceCandidate: DoubleArray,
        sourceIsRight: Boolean,
        pairedImageBeforeMgs: DoubleArray,
        pairedImageAfterMgs: DoubleArray,
        rawLeftResidual: DoubleArray,
        rawRightResidual: DoubleArray,
        weakestRitzPairs: List<LiftedSingularRitz>
    ): CandidateRitzCouplingAudit = CandidateRitzCouplingAudit(
        weakestRitzPairIndices = IntArray(weakestRitzPairs.size) { it },
        sourceCandidateSide = if (sourceIsRight) "RIGHT" else "LEFT",
        pairedImageSide = if (sourceIsRight) "LEFT" else "RIGHT",
        rawLeftResidualCosines = signedRitzCouplingCosines(rawLeftResidual, weakestRitzPairs, true),
        rawRightResidualCosines = signedRitzCouplingCosines(rawRightResidual, weakestRitzPairs, false),
        sourceCandidateCosines = signedRitzCouplingCosines(sourceCandidate, weakestRitzPairs, !sourceIsRight),
        pairedImageBeforeMgsCosines =
            signedRitzCouplingCosines(pairedImageBeforeMgs, weakestRitzPairs, sourceIsRight),
        pairedImageAfterMgsCosines =
            signedRitzCouplingCosines(pairedImageAfterMgs, weakestRitzPairs, sourceIsRight)
    )

    /**
     * Strict two-pass MGS for projection diagnostics. A column is rejected when
     * its post-orthogonalization norm is at most 1e-12 of its original norm.
     */
    private fun cleanedProjectionBasisByTwoPassMgs(columns: List<DoubleArray>): List<DoubleArray>? {
        if (columns.isEmpty()) return emptyList()
        val rowCount = columns.first().size
        if (columns.any { it.size != rowCount }) return null
        val cleaned = mutableListOf<DoubleArray>()
        for (column in columns) {
            val originalNorm = stableDiagnosticNorm(column)
            if (!(originalNorm > 0.0) || !originalNorm.isFinite()) return null
            val candidate = column.copyOf()
            repeat(2) {
                for (basis in cleaned) {
                    val coefficient = dot(basis, candidate)
                    if (!coefficient.isFinite()) return null
                    axpy(candidate, -coefficient, basis)
                }
            }
            val candidateNorm = stableDiagnosticNorm(candidate)
            if (!candidateNorm.isFinite() || candidateNorm <= originalNorm * 1e-12) return null
            cleaned += DoubleArray(candidate.size) { candidate[it] / candidateNorm }
        }
        return cleaned
    }

    /** Fraction of a vector's norm captured by the span of the supplied columns. */
    private fun subspaceProjectionFraction(
        vector: DoubleArray?,
        columns: List<DoubleArray>
    ): Double? {
        if (vector == null || columns.any { it.size != vector.size }) return null
        val vectorNorm = stableDiagnosticNorm(vector)
        if (!vectorNorm.isFinite() || vectorNorm <= INTER_RESTART_VECTOR_NORM_FLOOR) return null
        val orthonormalBasis = cleanedProjectionBasisByTwoPassMgs(columns) ?: return null
        var projectedNormSquared = 0.0
        for (basisVector in orthonormalBasis) {
            val coefficient = dot(basisVector, vector)
            if (!coefficient.isFinite()) return null
            projectedNormSquared += coefficient * coefficient
        }
        if (!projectedNormSquared.isFinite()) return null
        val fraction = sqrt(projectedNormSquared) / vectorNorm
        if (!fraction.isFinite() || fraction < 0.0 || fraction > 1.0 + 1e-9) return null
        return fraction.coerceAtMost(1.0)
    }

    private fun basisCheckpointAudit(
        checkpoint: String,
        leftColumns: List<DoubleArray>,
        rightColumns: List<DoubleArray>,
        leftRowCount: Int,
        rightRowCount: Int
    ): BasisCheckpointAudit {
        val leftCleaned = cleanedBasisByTwoPassMgs(leftColumns)
        val rightCleaned = cleanedBasisByTwoPassMgs(rightColumns)
        return BasisCheckpointAudit(
            checkpoint = checkpoint,
            left = auditBasisPair(leftColumns, leftCleaned, leftRowCount, leftColumns.size),
            right = auditBasisPair(rightColumns, rightCleaned, rightRowCount, rightColumns.size)
        )
    }

    private fun liftDiscardedRitzVectors(
        leftBasis: List<DoubleArray>,
        rightBasis: List<DoubleArray>,
        core: Array<DoubleArray>,
        svd: SmallCoreSvd,
        firstDiscardedIndex: Int
    ): DiscardedRitzVectors {
        val left = mutableListOf<DoubleArray>()
        val right = mutableListOf<DoubleArray>()
        for (index in firstDiscardedIndex until svd.singularValues.size) {
            val sigma = svd.singularValues[index]
            if (!(sigma > 1e-300 && sigma.isFinite())) continue
            val rightCoefficients = DoubleArray(rightBasis.size) { svd.rightVectors[it][index] }
            val leftCoefficients = DoubleArray(leftBasis.size) { row ->
                var value = 0.0
                for (column in rightBasis.indices) value += core[row][column] * rightCoefficients[column]
                value / sigma
            }
            val leftVector = DoubleArray(leftBasis.first().size)
            for (i in leftBasis.indices) axpy(leftVector, leftCoefficients[i], leftBasis[i])
            val rightVector = DoubleArray(rightBasis.first().size)
            for (i in rightBasis.indices) axpy(rightVector, rightCoefficients[i], rightBasis[i])
            if (leftVector.all { it.isFinite() } && rightVector.all { it.isFinite() }) {
                left += leftVector
                right += rightVector
            }
        }
        return DiscardedRitzVectors(left, right)
    }

    private fun subspaceOverlapSideAudit(
        retainedColumns: List<DoubleArray>,
        discardedColumns: List<DoubleArray>,
        reference: DoubleArray?,
        rowCount: Int
    ): SubspaceOverlapSideAudit {
        require(retainedColumns.all { it.size == rowCount })
        require(discardedColumns.all { it.size == rowCount })
        if (reference != null) require(reference.size == rowCount)
        val retained = cleanedBasisByTwoPassMgs(retainedColumns)
        val discarded = cleanedBasisByTwoPassMgs(discardedColumns)
        val retainedRank = retained.size
        val discardedRank = discarded.size
        val crossGram = Array(retainedRank) { i ->
            DoubleArray(discardedRank) { j -> dot(retained[i], discarded[j]) }
        }
        val alignmentSvd = if (retainedRank > 0 && discardedRank > 0)
            oneSidedJacobiSvd(crossGram) else null
        val alignmentValues = alignmentSvd?.singularValues ?: DoubleArray(0)
        val etaAlignment = alignmentValues.lastOrNull() ?: 0.0
        val residualColumns = retained.map { retainedVector ->
            val residual = retainedVector.copyOf()
            for (discardedVector in discarded) {
                axpy(residual, -dot(discardedVector, retainedVector), discardedVector)
            }
            residual
        }
        val residualSvd = if (residualColumns.isNotEmpty() && rowCount > 0)
            oneSidedJacobiSvd(basisColumnMatrix(residualColumns, rowCount)) else null
        val etaResidual = residualSvd?.singularValues?.lastOrNull() ?: 0.0
        val angleCount = retainedRank
        val finitePrincipalCosines = if (alignmentSvd == null) emptyList() else
            alignmentValues.takeLast(min(retainedRank, discardedRank)).sortedDescending()
        val principalAngles = DoubleArray(angleCount) { index ->
            if (index >= finitePrincipalCosines.size) Math.PI / 2.0
            else acos(finitePrincipalCosines[index].coerceIn(0.0, 1.0))
        }
        val referenceNormSquared = reference?.let { dot(it, it) }
        val retainedEnergy = reference?.let { vector ->
            retained.sumOf { q -> val projection = dot(q, vector); projection * projection }
        }
        val discardedEnergy = reference?.let { vector ->
            discarded.sumOf { q -> val projection = dot(q, vector); projection * projection }
        }
        return SubspaceOverlapSideAudit(
            retainedRank, discardedRank, crossGram, alignmentValues,
            etaAlignment, etaResidual, principalAngles,
            referenceNormSquared, retainedEnergy, discardedEnergy,
            if (referenceNormSquared != null && referenceNormSquared > 0.0)
                retainedEnergy!! / referenceNormSquared else null,
            if (referenceNormSquared != null && referenceNormSquared > 0.0)
                discardedEnergy!! / referenceNormSquared else null
        )
    }

    private fun retainedDiscardedOverlapAudit(
        retained: List<LiftedSingularRitz>,
        discarded: DiscardedRitzVectors,
        reference: JointResidualSvdReference,
        leftRowCount: Int,
        rightRowCount: Int
    ): RetainedDiscardedOverlapAudit = RetainedDiscardedOverlapAudit(
        left = subspaceOverlapSideAudit(
            retained.map { it.leftVector }, discarded.left, reference.leftReference, leftRowCount
        ),
        right = subspaceOverlapSideAudit(
            retained.map { it.rightVector }, discarded.right, reference.pairedRightReference, rightRowCount
        )
    )

    /**
     * Deterministic fully re-orthogonalized Golub-Kahan bidiagonalization of
     * sparse A_C, followed by direct one-sided Jacobi SVD of its projected core.
     */
    private fun golubKahanDiagnostic(
        rows: List<MeasurementRow>, columnCount: Int, steps: Int = 256
    ): GolubKahanDiagnostic {
        require(rows.isNotEmpty() && columnCount > 0 && steps > 1)
        val seed = SEED + 24001
        val random = Random(seed)
        val initial = DoubleArray(columnCount) { random.nextDouble(-1.0, 1.0) }
        val firstLeft = sparseMeasurementApply(rows, initial)
        val firstLeftNorm = norm(firstLeft)
        require(firstLeftNorm > 0.0 && firstLeftNorm.isFinite())
        val leftBasis = mutableListOf(scale(firstLeft, 1.0 / firstLeftNorm))
        val firstAdjoint = sparseMeasurementAdjoint(rows, leftBasis[0], columnCount)
        val firstBeta = norm(firstAdjoint)
        require(firstBeta > 0.0 && firstBeta.isFinite())
        val rightBasis = mutableListOf(scale(firstAdjoint, 1.0 / firstBeta))
        val beta = mutableListOf(firstBeta)
        val alpha = ArrayList<Double>(steps)
        var maximumOrthogonalityLeakage = 0.0

        for (step in 0 until steps) {
            val leftResidual = sparseMeasurementApply(rows, rightBasis[step])
            axpy(leftResidual, -beta[step], leftBasis[step])
            maximumOrthogonalityLeakage = max(
                maximumOrthogonalityLeakage, reorthogonalize(leftResidual, leftBasis)
            )
            val nextAlpha = norm(leftResidual)
            check(nextAlpha.isFinite() && nextAlpha > 1e-14) {
                "Golub-Kahan left breakdown at step $step: alpha=$nextAlpha"
            }
            alpha += nextAlpha
            val nextLeft = scale(leftResidual, 1.0 / nextAlpha)
            leftBasis += nextLeft

            val rightResidual = sparseMeasurementAdjoint(rows, nextLeft, columnCount)
            axpy(rightResidual, -nextAlpha, rightBasis[step])
            maximumOrthogonalityLeakage = max(
                maximumOrthogonalityLeakage, reorthogonalize(rightResidual, rightBasis)
            )
            val nextBeta = norm(rightResidual)
            check(nextBeta.isFinite())
            beta += nextBeta
            if (step + 1 < steps) {
                check(nextBeta > 1e-14) {
                    "Golub-Kahan right breakdown before requested depth at step $step"
                }
                rightBasis += scale(rightResidual, 1.0 / nextBeta)
            }
        }

        // Recompute U^T A_C V from the original sparse matrix so reorthogonalization
        // corrections are visible rather than silently assuming an exact bidiagonal core.
        val core = Array(steps + 1) { DoubleArray(steps) }
        for (column in 0 until steps) {
            val applied = sparseMeasurementApply(rows, rightBasis[column])
            for (row in 0..steps) core[row][column] = dot(leftBasis[row], applied)
        }
        var offBidiagonalSquared = 0.0
        var coreSquared = 0.0
        for (row in core.indices) for (column in 0 until steps) {
            val value = core[row][column]
            coreSquared += value * value
            if (row != column && row != column + 1) offBidiagonalSquared += value * value
        }
        val offBidiagonalRelative = sqrt(offBidiagonalSquared) / max(1e-300, sqrt(coreSquared))
        val coreSvd = oneSidedJacobiSvd(core)
        val ritzPairs = (0 until min(8, steps)).map { sortedIndex ->
            val singularValue = coreSvd.singularValues[sortedIndex]
            check(singularValue > 0.0 && singularValue.isFinite())
            val rightCoefficients = DoubleArray(steps) { row -> coreSvd.rightVectors[row][sortedIndex] }
            val leftCoefficients = DoubleArray(steps + 1) { row ->
                var value = 0.0
                for (column in 0 until steps) value += core[row][column] * rightCoefficients[column]
                value / singularValue
            }
            val leftRitz = DoubleArray(rows.size)
            for (basisIndex in leftBasis.indices) axpy(leftRitz, leftCoefficients[basisIndex], leftBasis[basisIndex])
            val rightRitz = DoubleArray(columnCount)
            for (basisIndex in rightBasis.indices) axpy(rightRitz, rightCoefficients[basisIndex], rightBasis[basisIndex])
            val leftResidual = sparseMeasurementApply(rows, rightRitz)
            axpy(leftResidual, -singularValue, leftRitz)
            val rightResidual = sparseMeasurementAdjoint(rows, leftRitz, columnCount)
            axpy(rightResidual, -singularValue, rightRitz)
            val leftResidualNorm = norm(leftResidual)
            val rightResidualNorm = norm(rightResidual)
            SingularRitzCheck(
                singularValue,
                leftResidualNorm,
                rightResidualNorm,
                hypot(leftResidualNorm, rightResidualNorm) / max(1e-300, singularValue)
            )
        }
        val ritzTolerance = 1e-6
        return GolubKahanDiagnostic(
            rows = rows.size,
            columns = columnCount,
            steps = steps,
            startingSeed = seed,
            maximumBasisOrthogonalityLeakage = maximumOrthogonalityLeakage,
            projectedCoreOffBidiagonalRelativeFrobenius = offBidiagonalRelative,
            projectedSingularValueMaximum = coreSvd.singularValues.last(),
            oneSidedJacobiSweeps = coreSvd.sweeps,
            oneSidedJacobiConverged = coreSvd.converged,
            smallestRitzPairs = ritzPairs,
            weakestRitzPairsConverged = ritzPairs.all { it.relativeTwoSidedResidual <= ritzTolerance },
            relativeResidualTolerance = ritzTolerance
        )
    }


    private data class LiftedSingularRitz(
        val check: SingularRitzCheck, val leftVector: DoubleArray, val rightVector: DoubleArray
    )
    private data class CandidateRitzCouplingAudit(
        val weakestRitzPairIndices: IntArray,
        val sourceCandidateSide: String,
        val pairedImageSide: String,
        val rawLeftResidualCosines: List<Double?>,
        val rawRightResidualCosines: List<Double?>,
        val sourceCandidateCosines: List<Double?>,
        val pairedImageBeforeMgsCosines: List<Double?>,
        val pairedImageAfterMgsCosines: List<Double?>
    )
    private data class CorrectionExpansionAttempt(
        val sourceSide: String,
        val sourceResidualInnovationNorm: Double,
        val pairedImageNormBeforeOrthogonalization: Double,
        val pairedImageInnovationNormAfterOrthogonalization: Double,
        val pairedImageInnovationFraction: Double,
        val pairedBasisOrthogonalityLeakage: Double,
        val accepted: Boolean,
        val candidateRitzCoupling: CandidateRitzCouplingAudit? = null
    )
    private data class CorrectionExpansionTrace(
        val retainedPairIndex: Int,
        val singularValueRitz: Double,
        val rawLeftResidualNorm: Double,
        val frozenLeftInnovationNorm: Double,
        val frozenLeftInnovationFraction: Double,
        val leftResidualInnovationNorm: Double,
        val leftResidualInnovationFraction: Double,
        val rawRightResidualNorm: Double,
        val frozenRightInnovationNorm: Double,
        val frozenRightInnovationFraction: Double,
        val rightResidualInnovationNorm: Double,
        val rightResidualInnovationFraction: Double,
        val attempts: List<CorrectionExpansionAttempt>
    )
    private data class FrozenBasisInnovationTrace(
        val retainedPairIndex: Int,
        val singularValueRitz: Double,
        val rawLeftResidualNorm: Double,
        val frozenLeftInnovationNorm: Double,
        val frozenLeftInnovationFraction: Double,
        val rawRightResidualNorm: Double,
        val frozenRightInnovationNorm: Double,
        val frozenRightInnovationFraction: Double
    )
    private data class JointResidualSvdReference(
        val svdConverged: Boolean, val svdSweeps: Int,
        val singularValuesDescending: DoubleArray,
        val leadingSingularValue: Double, val secondSingularValue: Double?,
        val leadingSingularValueGap: Double?, val leadingModeExplainedEnergyShare: Double,
        val uniquenessTolerance: Double, val dominantModeUnique: Boolean,
        val leftReference: DoubleArray, val sharedCoefficients: DoubleArray,
        val signLockPivotIndex: Int, val signLockApplied: Boolean,
        val reconstructionResidualFrobenius: Double,
        val pairedRightImageNorm: Double, val pairedRightGuardNorm: Double,
        val rightReferenceAboveSignalFloor: Boolean, val pairedRightPhaseAlignment: Double?,
        val pairedRightDimensionVerified: Boolean, val pairedRightDegenerateNorm: Boolean,
        val pairedRightReference: DoubleArray?
    )
    private data class ResidualColumnSpectrumAudit(
        val rowCount: Int,
        val columnCount: Int,
        /** Singular values in descending order; computed directly from the column matrix, not its Gram matrix. */
        val singularValuesDescending: DoubleArray,
        val svdConverged: Boolean,
        val svdSweeps: Int,
        val roundoffRelativeThreshold: Double,
        val roundoffAbsoluteThreshold: Double,
        val effectiveNumericalRank: Int?,
        val rankSensitivityRelativeThresholds: DoubleArray,
        val rankSensitivityNumericalRanks: IntArray?
    )
    private data class FrozenBasisInnovationAudit(
        val pairTraces: List<FrozenBasisInnovationTrace>,
        /** Raw residual columns, in retained Ritz-pair order: 3300 x retainedCount. */
        val leftResidualColumns: List<DoubleArray>,
        /** Raw residual columns, in the identical retained Ritz-pair order: 3072 x retainedCount. */
        val rightResidualColumns: List<DoubleArray>,
        /** Frozen-basis innovations after projection, retained separately from raw residuals. */
        val frozenLeftInnovationColumns: List<DoubleArray>,
        val frozenRightInnovationColumns: List<DoubleArray>,
        val leftResidualRowCount: Int,
        val rightResidualRowCount: Int,
        val residualColumnCount: Int,
        val retainedPairIndices: List<Int>,
        val columnAlignmentVerified: Boolean,
        val jointResidualSvdReference: JointResidualSvdReference,
        /** Raw left residuals before projection against the frozen retained left basis. */
        val rawLeftResidualGramMatrix: Array<DoubleArray>,
        val rawLeftResidualCorrelationMatrix: Array<DoubleArray>,
        val rawLeftResidualSpectrum: ResidualColumnSpectrumAudit,
        /** Existing leftResidual* matrices below are frozen innovations after retained-basis projection. */
        val frozenLeftInnovationSpectrum: ResidualColumnSpectrumAudit,
        val rawLeftMaximumAbsoluteOffDiagonalCorrelation: Double,
        val leftResidualGramMatrix: Array<DoubleArray>,
        val leftResidualCorrelationMatrix: Array<DoubleArray>,
        val rightResidualGramMatrix: Array<DoubleArray>,
        val rightResidualCorrelationMatrix: Array<DoubleArray>,
        val leftMaximumAbsoluteOffDiagonalCorrelation: Double,
        val rightMaximumAbsoluteOffDiagonalCorrelation: Double,
        val maximumFrozenLeftProjectionLeakage: Double,
        val maximumFrozenRightProjectionLeakage: Double,
        val correlationNormFloor: Double
    )
    private data class RitzContinuitySideAudit(
        val available: Boolean, val unavailableReason: String?,
        val bestMatchPreviousIndices: IntArray, val bestMatchAbsoluteOverlaps: DoubleArray,
        val principalAngleCosines: DoubleArray, val principalAnglesRadians: DoubleArray,
        val pairSubspaceDelta: DoubleArray
    )
    private data class RitzContinuityAudit(
        val previousRestart: Int, val currentRestart: Int, val fixedSubspaceDimension: Int,
        val valueMovementLabel: String, val left: RitzContinuitySideAudit, val right: RitzContinuitySideAudit
    )
    private data class ThickRestartIteration(
        val restart: Int, val projectedDimension: Int,
        val smallestRitzPairs: List<SingularRitzCheck>, val appendedCorrectionPairs: Int,
        val correctionExpansionTrace: List<CorrectionExpansionTrace>,
        val interRestartTracking: InterRestartTracking,
        val frozenBasisInnovationAudit: FrozenBasisInnovationAudit,
        val basisCheckpointAudits: List<BasisCheckpointAudit>,
        val retainedDiscardedOverlapAudit: RetainedDiscardedOverlapAudit,
        val maximumRelativeChangeFromPreviousRestart: Double?,
        val ritzContinuityAudit: RitzContinuityAudit? = null,
        val actualLeftVectorsAppended: Int = 0,
        val actualRightVectorsAppended: Int = 0,
        val preparedLeftBasisSize: Int = 0,
        val preparedRightBasisSize: Int = 0,
        val expansionAttempted: Boolean = false,
        val candidateAttemptCount: Int = 0,
        val acceptedCandidateAttemptCount: Int = 0,
        val rejectedCandidateAttemptCount: Int = 0,
        val retainedPairsWithoutCandidateAttempt: Int = 0,
        val expansionOutcome: String = "NOT_RECORDED",
        val terminationReason: String = "NOT_RECORDED",
        val previousRightCorrectionRetainedProjectionFraction: Double? = null,
        val previousRightCorrectionRetainedComplementNorm: Double? = null,
        val previousRightCorrectionRetainedComplementFraction: Double? = null,
        val acceptedRightCorrectionRetainedProjectionFraction: Double? = null,
        val acceptedRightCorrectionRetainedComplementNorm: Double? = null,
        val acceptedRightCorrectionRetainedComplementFraction: Double? = null
    )
    private data class ThickRestartedGolubKahanDiagnostic(
        val rows: Int, val columns: Int, val startingSeed: Int,
        val requestedInitialKrylovPairs: Int, val actualInitialKrylovPairs: Int,
        val requestedRestarts: Int, val actualRestarts: Int, val retainedRitzPairs: Int,
        val maximumBasisOrthogonalityLeakage: Double, val initialCompatibleLeftVectorNorm: Double,
        val rowSpacePreservedByConstruction: Boolean, val iterations: List<ThickRestartIteration>,
        val weakestRitzPairsConverged: Boolean, val stableAcrossLastRestarts: Boolean,
        val relativeResidualTolerance: Double, val relativeStabilityTolerance: Double,
        val executionMode: String = "STRICT_GATE_3",
        val exploratoryInvariantFailures: List<String> = emptyList()
    )
    private fun projectedMeasurementCore(
        rows: List<MeasurementRow>, leftBasis: List<DoubleArray>, rightBasis: List<DoubleArray>
    ): Array<DoubleArray> {
        val core = Array(leftBasis.size) { DoubleArray(rightBasis.size) }
        for (column in rightBasis.indices) {
            val applied = sparseMeasurementApply(rows, rightBasis[column])
            for (row in leftBasis.indices) core[row][column] = dot(leftBasis[row], applied)
        }
        return core
    }
    private fun liftSingularRitzPairs(
        rows: List<MeasurementRow>, columnCount: Int,
        leftBasis: List<DoubleArray>, rightBasis: List<DoubleArray>,
        core: Array<DoubleArray>, svd: SmallCoreSvd, requestedPairs: Int
    ): List<LiftedSingularRitz> {
        val result = ArrayList<LiftedSingularRitz>(requestedPairs)
        for (index in 0 until min(requestedPairs, svd.singularValues.size)) {
            val sigma = svd.singularValues[index]
            if (!(sigma > 1e-300 && sigma.isFinite())) continue
            val rightCoefficients = DoubleArray(rightBasis.size) { svd.rightVectors[it][index] }
            val leftCoefficients = DoubleArray(leftBasis.size) { row ->
                var value = 0.0
                for (column in rightBasis.indices) value += core[row][column] * rightCoefficients[column]
                value / sigma
            }
            val u = DoubleArray(rows.size)
            for (i in leftBasis.indices) axpy(u, leftCoefficients[i], leftBasis[i])
            val v = DoubleArray(columnCount)
            for (i in rightBasis.indices) axpy(v, rightCoefficients[i], rightBasis[i])
            val rLeft = sparseMeasurementApply(rows, v)
            axpy(rLeft, -sigma, u)
            val rRight = sparseMeasurementAdjoint(rows, u, columnCount)
            axpy(rRight, -sigma, v)
            val nl = norm(rLeft)
            val nr = norm(rRight)
            result += LiftedSingularRitz(
                SingularRitzCheck(sigma, nl, nr, hypot(nl, nr) / max(1e-300, sigma)), u, v
            )
        }
        return result
    }
    private fun ritzContinuitySideAudit(
        previousVectors: List<DoubleArray>, currentVectors: List<DoubleArray>, fixedDimension: Int
    ): RitzContinuitySideAudit {
        fun unavailable(reason: String) = RitzContinuitySideAudit(
            false, reason, IntArray(0), DoubleArray(0), DoubleArray(0), DoubleArray(0), DoubleArray(0)
        )
        if (previousVectors.size != fixedDimension || currentVectors.size != fixedDimension)
            return unavailable("FIXED_DIMENSION_MISMATCH")
        if (previousVectors.isEmpty() || previousVectors.any { it.size != previousVectors.first().size } ||
            currentVectors.any { it.size != previousVectors.first().size })
            return unavailable("VECTOR_DIMENSION_MISMATCH")
        val previousQ = cleanedProjectionBasisByTwoPassMgs(previousVectors)
            ?: return unavailable("PREVIOUS_SUBSPACE_ORTHONORMALIZATION_FAILED")
        val currentQ = cleanedProjectionBasisByTwoPassMgs(currentVectors)
            ?: return unavailable("CURRENT_SUBSPACE_ORTHONORMALIZATION_FAILED")
        if (previousQ.size != fixedDimension || currentQ.size != fixedDimension)
            return unavailable("ORTHONORMALIZED_SUBSPACE_RANK_MISMATCH")
        val crossGram = Array(fixedDimension) { i ->
            DoubleArray(fixedDimension) { j -> dot(previousQ[i], currentQ[j]) }
        }
        val svd = oneSidedJacobiSvd(crossGram)
        if (!svd.converged) return unavailable("CROSS_GRAM_SVD_DID_NOT_CONVERGE")
        // Local Jacobi SVD sorts ascending; reverse for descending cosines.
        val cosines = svd.singularValues.reversedArray().map { it.coerceIn(0.0, 1.0) }.toDoubleArray()
        val angles = DoubleArray(cosines.size) { acos(cosines[it]) }
        val indices = IntArray(fixedDimension)
        val overlaps = DoubleArray(fixedDimension)
        val deltas = DoubleArray(fixedDimension)
        val strongestSubspaceCosine = cosines.firstOrNull()
            ?: return unavailable("EMPTY_PRINCIPAL_ANGLE_SPECTRUM")
        for (currentIndex in 0 until fixedDimension) {
            var bestIndex = -1
            var bestOverlap = -1.0
            for (previousIndex in 0 until fixedDimension) {
                val overlap = stableDiagnosticCosine(
                    previousVectors[previousIndex], currentVectors[currentIndex]
                )?.let { abs(it) } ?: continue
                if (overlap > bestOverlap) { bestOverlap = overlap; bestIndex = previousIndex }
            }
            if (bestIndex < 0 || !bestOverlap.isFinite()) return unavailable("PAIR_OVERLAP_UNAVAILABLE")
            indices[currentIndex] = bestIndex
            overlaps[currentIndex] = bestOverlap
            deltas[currentIndex] = bestOverlap - strongestSubspaceCosine
        }
        return RitzContinuitySideAudit(true, null, indices, overlaps, cosines, angles, deltas)
    }

    private fun ritzContinuityAudit(
        previousRestart: Int, currentRestart: Int,
        previous: List<LiftedSingularRitz>, current: List<LiftedSingularRitz>, fixedDimension: Int
    ) = RitzContinuityAudit(
        previousRestart, currentRestart, fixedDimension,
        "SORTED_RITZ_VALUE_MOVEMENT_NOT_PAIR_IDENTITY",
        ritzContinuitySideAudit(previous.map { it.leftVector }, current.map { it.leftVector }, fixedDimension),
        ritzContinuitySideAudit(previous.map { it.rightVector }, current.map { it.rightVector }, fixedDimension)
    )

    private fun maximumAbsoluteOffDiagonalCorrelation(matrix: Array<DoubleArray>): Double {
        var maximum = 0.0
        var found = false
        for (i in matrix.indices) for (j in matrix.indices) {
            if (i != j && matrix[i][j].isFinite()) {
                maximum = max(maximum, abs(matrix[i][j]))
                found = true
            }
        }
        return if (found) maximum else Double.NaN
    }

    private fun residualColumnSpectrumAudit(
        rowCount: Int,
        columnCount: Int,
        singularValuesDescending: DoubleArray,
        svdSweeps: Int,
        svdConverged: Boolean
    ): ResidualColumnSpectrumAudit {
        require(rowCount > 0 && columnCount > 0)
        require(singularValuesDescending.size == columnCount)
        val sigmaMaximum = singularValuesDescending.firstOrNull() ?: 0.0
        val finiteSpectrum = singularValuesDescending.all { it.isFinite() && it >= 0.0 } &&
            sigmaMaximum.isFinite()
        val relativeThreshold = max(rowCount, columnCount).toDouble() * Math.ulp(1.0)
        val absoluteThreshold = sigmaMaximum * relativeThreshold
        val rankAvailable = svdConverged && finiteSpectrum
        val effectiveRank = if (rankAvailable) {
            singularValuesDescending.count { it > absoluteThreshold }
        } else null
        val sensitivityRanks = if (rankAvailable) {
            IntArray(RANK_FACTORS.size) { index ->
                val cutoff = sigmaMaximum * RANK_FACTORS[index]
                singularValuesDescending.count { it > cutoff }
            }
        } else null
        return ResidualColumnSpectrumAudit(
            rowCount = rowCount,
            columnCount = columnCount,
            singularValuesDescending = singularValuesDescending.copyOf(),
            svdConverged = svdConverged && finiteSpectrum,
            svdSweeps = svdSweeps,
            roundoffRelativeThreshold = relativeThreshold,
            roundoffAbsoluteThreshold = absoluteThreshold,
            effectiveNumericalRank = effectiveRank,
            rankSensitivityRelativeThresholds = RANK_FACTORS.copyOf(),
            rankSensitivityNumericalRanks = sensitivityRanks
        )
    }

    /** Joint SVD of raw paired residual columns; innovation columns are excluded. */
    private fun jointResidualSvdReference(
        leftColumns: List<DoubleArray>,
        rightColumns: List<DoubleArray>,
        rightSignalNormFloor: Double
    ): JointResidualSvdReference {
        require(leftColumns.isNotEmpty() && rightColumns.isNotEmpty())
        val leftRows = leftColumns.first().size
        val rightRows = rightColumns.first().size
        val pairCount = leftColumns.size
        require(leftRows > 0 && rightRows > 0)
        require(rightColumns.size == pairCount) { "Left/right residual column count mismatch" }
        require(leftColumns.all { it.size == leftRows } && rightColumns.all { it.size == rightRows })
        val leftMatrix = Array(leftRows) { row -> DoubleArray(pairCount) { col -> leftColumns[col][row] } }
        val rightMatrix = Array(rightRows) { row -> DoubleArray(pairCount) { col -> rightColumns[col][row] } }
        val svd = oneSidedJacobiSvd(leftMatrix)
        val leading = svd.singularValues.lastIndex
        val sigma1 = svd.singularValues[leading]
        val sigma2 = if (leading > 0) svd.singularValues[leading - 1] else null
        val gap = sigma2?.let { sigma1 - it }
        val energy = svd.singularValues.sumOf { it * it }
        val explained = if (energy > 0.0) sigma1 * sigma1 / energy else 0.0
        val epsilon = Math.ulp(1.0)
        val uniquenessTolerance = 10.0 * epsilon * max(leftRows, pairCount).toDouble() * sigma1
        val dominantModeUnique = sigma1 > 0.0 && gap != null && gap > uniquenessTolerance
        var coefficients = DoubleArray(pairCount) { row -> svd.rightVectors[row][leading] }
        val leftReference = DoubleArray(leftRows)
        if (sigma1 > 0.0 && sigma1.isFinite()) {
            for (col in 0 until pairCount) axpy(leftReference, coefficients[col], leftColumns[col])
            for (row in leftReference.indices) leftReference[row] /= sigma1
        }
        var pivotIndex = 0
        for (i in 1 until leftReference.size) if (abs(leftReference[i]) > abs(leftReference[pivotIndex])) pivotIndex = i
        val signLockApplied = leftReference.isNotEmpty() && leftReference[pivotIndex] < 0.0
        if (signLockApplied) {
            for (i in leftReference.indices) leftReference[i] = -leftReference[i]
            coefficients = DoubleArray(coefficients.size) { -coefficients[it] }
        }
        var reconstructionSquared = 0.0
        for (row in 0 until leftRows) for (col in 0 until pairCount) {
            var reconstructed = 0.0
            for (mode in svd.singularValues.indices) {
                val sigma = svd.singularValues[mode]
                var uValue = 0.0
                if (sigma > 0.0) {
                    for (basisCol in 0 until pairCount) uValue += leftColumns[basisCol][row] * svd.rightVectors[basisCol][mode]
                    uValue /= sigma
                }
                reconstructed += sigma * uValue * svd.rightVectors[col][mode]
            }
            val error = leftMatrix[row][col] - reconstructed
            reconstructionSquared += error * error
        }
        val pairedRightDimensionVerified =
            rightColumns.size == coefficients.size && rightColumns.all { it.size == rightRows }
        require(pairedRightDimensionVerified) { "R.cols must equal c_shared.size before R*c_shared" }
        val rightImage = DoubleArray(rightRows)
        for (col in coefficients.indices) axpy(rightImage, coefficients[col], rightColumns[col])
        val rightImageNorm = norm(rightImage)
        var rightFrobeniusSquared = 0.0
        for (column in rightColumns) for (value in column) rightFrobeniusSquared += value * value
        val rightGuardNorm = 10.0 * epsilon * max(rightRows, pairCount).toDouble() * sqrt(rightFrobeniusSquared)
        val rightDegenerate = !(rightImageNorm > rightGuardNorm && rightImageNorm.isFinite())
        val rightAboveSignalFloor = rightImageNorm > rightSignalNormFloor && rightImageNorm.isFinite()
        val pairedRight = if (rightDegenerate) null else scale(rightImage, 1.0 / rightImageNorm)
        // Positive alignment confirms that the normalized reference preserves
        // the sign of R*c_shared; no independent right-side sign lock is applied.
        val pairedRightPhaseAlignment = pairedRight?.let {
            dot(it, rightImage) / rightImageNorm
        }
        return JointResidualSvdReference(
            svdConverged = svd.converged, svdSweeps = svd.sweeps,
            singularValuesDescending = svd.singularValues.reversedArray(),
            leadingSingularValue = sigma1, secondSingularValue = sigma2, leadingSingularValueGap = gap,
            leadingModeExplainedEnergyShare = explained, uniquenessTolerance = uniquenessTolerance,
            dominantModeUnique = dominantModeUnique, leftReference = leftReference,
            sharedCoefficients = coefficients, signLockPivotIndex = pivotIndex, signLockApplied = signLockApplied,
            reconstructionResidualFrobenius = sqrt(reconstructionSquared), pairedRightImageNorm = rightImageNorm,
            pairedRightGuardNorm = rightGuardNorm, rightReferenceAboveSignalFloor = rightAboveSignalFloor,
            pairedRightPhaseAlignment = pairedRightPhaseAlignment,
            pairedRightDimensionVerified = pairedRightDimensionVerified,
            pairedRightDegenerateNorm = rightDegenerate, pairedRightReference = pairedRight
        )
    }
    private fun frozenBasisInnovationAudit(
        rows: List<MeasurementRow>,
        columnCount: Int,
        retained: List<LiftedSingularRitz>,
        correlationNormFloor: Double = 1e-12
    ): FrozenBasisInnovationAudit {
        require(retained.isNotEmpty())
        val frozenLeftBasis = retained.map { it.leftVector.copyOf() }
        val frozenRightBasis = retained.map { it.rightVector.copyOf() }
        // Preserve raw residuals and frozen-basis innovations as actual columns.
        // Column j always corresponds to retained[j] on both operator sides.
        val leftResidualColumns = ArrayList<DoubleArray>(retained.size)
        val rightResidualColumns = ArrayList<DoubleArray>(retained.size)
        val leftInnovations = ArrayList<DoubleArray>(retained.size)
        val rightInnovations = ArrayList<DoubleArray>(retained.size)
        val traces = ArrayList<FrozenBasisInnovationTrace>(retained.size)
        var maximumFrozenLeftProjectionLeakage = 0.0
        var maximumFrozenRightProjectionLeakage = 0.0

        for ((index, pair) in retained.withIndex()) {
            val sigma = pair.check.singularValueRitz
            val rawLeft = sparseMeasurementApply(rows, pair.rightVector)
            axpy(rawLeft, -sigma, pair.leftVector)
            val rawRight = sparseMeasurementAdjoint(rows, pair.leftVector, columnCount)
            axpy(rawRight, -sigma, pair.rightVector)
            val rawLeftNorm = norm(rawLeft)
            val rawRightNorm = norm(rawRight)
            require(rawLeft.size == rows.size) {
                "Left residual column $index has ${rawLeft.size} rows; expected ${rows.size}"
            }
            require(rawRight.size == columnCount) {
                "Right residual column $index has ${rawRight.size} rows; expected $columnCount"
            }
            leftResidualColumns += rawLeft.copyOf()
            rightResidualColumns += rawRight.copyOf()

            // Each candidate is projected only against immutable copies of the
            // 12 retained Ritz vectors; no earlier residual correction can mask it.
            val leftInnovation = rawLeft.copyOf()
            val rightInnovation = rawRight.copyOf()
            maximumFrozenLeftProjectionLeakage = max(
                maximumFrozenLeftProjectionLeakage,
                reorthogonalize(leftInnovation, frozenLeftBasis)
            )
            maximumFrozenRightProjectionLeakage = max(
                maximumFrozenRightProjectionLeakage,
                reorthogonalize(rightInnovation, frozenRightBasis)
            )
            val leftInnovationNorm = norm(leftInnovation)
            val rightInnovationNorm = norm(rightInnovation)
            leftInnovations += leftInnovation
            rightInnovations += rightInnovation
            traces += FrozenBasisInnovationTrace(
                index, sigma,
                rawLeftNorm, leftInnovationNorm,
                if (rawLeftNorm > 0.0) leftInnovationNorm / rawLeftNorm else 0.0,
                rawRightNorm, rightInnovationNorm,
                if (rawRightNorm > 0.0) rightInnovationNorm / rawRightNorm else 0.0
            )
        }

        fun gram(vectors: List<DoubleArray>): Array<DoubleArray> =
            Array(vectors.size) { i ->
                DoubleArray(vectors.size) { j -> dot(vectors[i], vectors[j]) }
            }

        fun correlations(
            gram: Array<DoubleArray>,
            vectors: List<DoubleArray>
        ): Array<DoubleArray> {
            val norms = vectors.map(::norm)
            return Array(vectors.size) { i ->
                DoubleArray(vectors.size) { j ->
                    if (norms[i] > correlationNormFloor && norms[j] > correlationNormFloor) {
                        gram[i][j] / (norms[i] * norms[j])
                    } else {
                        Double.NaN
                    }
                }
            }
        }

        val rawLeftGram = gram(leftResidualColumns)
        val rawLeftCorrelation = correlations(rawLeftGram, leftResidualColumns)
        val leftGram = gram(leftInnovations)
        val rightGram = gram(rightInnovations)
        val jointReference = jointResidualSvdReference(
            leftResidualColumns, rightResidualColumns, correlationNormFloor
        )
        val rawLeftSpectrum = residualColumnSpectrumAudit(
            rowCount = rows.size,
            columnCount = leftResidualColumns.size,
            singularValuesDescending = jointReference.singularValuesDescending,
            svdSweeps = jointReference.svdSweeps,
            svdConverged = jointReference.svdConverged
        )
        val frozenLeftSvd = oneSidedJacobiSvd(
            basisColumnMatrix(leftInnovations, rows.size)
        )
        val frozenLeftSpectrum = residualColumnSpectrumAudit(
            rowCount = rows.size,
            columnCount = leftInnovations.size,
            singularValuesDescending = frozenLeftSvd.singularValues.reversedArray(),
            svdSweeps = frozenLeftSvd.sweeps,
            svdConverged = frozenLeftSvd.converged
        )
        val leftCorrelation = correlations(leftGram, leftInnovations)
        val rightCorrelation = correlations(rightGram, rightInnovations)
        // Matrix orientation is explicit: each list entry is one column.
        // The left/right lists share the exact retained Ritz-pair index ordering.
        val expectedPairIndices = retained.indices.toList()
        check(leftResidualColumns.size == retained.size)
        check(rightResidualColumns.size == retained.size)
        check(leftInnovations.size == retained.size)
        check(rightInnovations.size == retained.size)
        check(traces.map { it.retainedPairIndex } == expectedPairIndices)
        check(leftResidualColumns.size == rightResidualColumns.size)
        check(leftInnovations.size == rightInnovations.size)
        check(leftResidualColumns.size == leftInnovations.size)
        check(rightResidualColumns.size == rightInnovations.size)
        check(leftResidualColumns.all { it.size == rows.size })
        check(leftInnovations.all { it.size == rows.size })
        check(rightResidualColumns.all { it.size == columnCount })
        check(rightInnovations.all { it.size == columnCount })
        return FrozenBasisInnovationAudit(
            pairTraces = traces,
            leftResidualColumns = leftResidualColumns.map { it.copyOf() },
            rightResidualColumns = rightResidualColumns.map { it.copyOf() },
            frozenLeftInnovationColumns = leftInnovations.map { it.copyOf() },
            frozenRightInnovationColumns = rightInnovations.map { it.copyOf() },
            leftResidualRowCount = rows.size,
            rightResidualRowCount = columnCount,
            residualColumnCount = retained.size,
            retainedPairIndices = expectedPairIndices,
            columnAlignmentVerified = true,
            jointResidualSvdReference = jointReference,
            rawLeftResidualGramMatrix = rawLeftGram,
            rawLeftResidualCorrelationMatrix = rawLeftCorrelation,
            rawLeftResidualSpectrum = rawLeftSpectrum,
            frozenLeftInnovationSpectrum = frozenLeftSpectrum,
            rawLeftMaximumAbsoluteOffDiagonalCorrelation =
                maximumAbsoluteOffDiagonalCorrelation(rawLeftCorrelation),
            leftResidualGramMatrix = leftGram,
            leftResidualCorrelationMatrix = leftCorrelation,
            rightResidualGramMatrix = rightGram,
            rightResidualCorrelationMatrix = rightCorrelation,
            leftMaximumAbsoluteOffDiagonalCorrelation =
                maximumAbsoluteOffDiagonalCorrelation(leftCorrelation),
            rightMaximumAbsoluteOffDiagonalCorrelation =
                maximumAbsoluteOffDiagonalCorrelation(rightCorrelation),
            maximumFrozenLeftProjectionLeakage = maximumFrozenLeftProjectionLeakage,
            maximumFrozenRightProjectionLeakage = maximumFrozenRightProjectionLeakage,
            correlationNormFloor = correlationNormFloor
        )
    }

    private fun diagnosticReportFile(): File {
        val workspace = System.getenv("GITHUB_WORKSPACE")
        return if (!workspace.isNullOrBlank()) File(workspace, "app/build/reports/sr-abc-3072.json")
            else File("build/reports/sr-abc-3072.json")
    }

    private fun jsonDiagnosticString(value: String): String =
        "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"")
            .replace("\n", "\\n").replace("\r", "\\r") + "\""

    private fun jsonDiagnosticDouble(value: Double?): String = value?.let {
        if (it.isFinite()) java.lang.Double.toString(it) else jsonDiagnosticString(it.toString())
    } ?: "null"

    private fun jsonFiniteDouble(value: Double?): String =
        value?.takeIf { it.isFinite() }?.let { java.lang.Double.toString(it) } ?: "null"

    private fun jsonNonFiniteRaw(value: Double?): String =
        value?.takeIf { !it.isFinite() }?.let { jsonDiagnosticString(it.toString()) } ?: "null"

    private fun jsonDiagnosticNumberFields(name: String, value: Double?): String =
        "\"" + name + "\":" + jsonFiniteDouble(value) +
            ",\"" + name + "Raw\":" + jsonNonFiniteRaw(value)

    private fun writeInterRestartInvariantFailureReport(
        audits: List<Pair<String, ScalarAudit>>,
        failureMessage: String,
        context: InterRestartFailureContext
    ) {
        val invariants = audits.joinToString(prefix = "[", postfix = "]") { (name, audit) ->
            val normA = audit.normA
            val normB = audit.normB
            """{"name":${jsonDiagnosticString(name)},${jsonDiagnosticNumberFields("value", audit.value)},"valid":${audit.valid},"passed":${audit.passed?.toString() ?: "null"},${jsonDiagnosticNumberFields("normA", normA)},"normAFinite":${normA?.isFinite()?.toString() ?: "null"},"normABelowFloor":${normA?.let { it.isFinite() && it <= INTER_RESTART_VECTOR_NORM_FLOOR }?.toString() ?: "null"},${jsonDiagnosticNumberFields("normB", normB)},"normBFinite":${normB?.isFinite()?.toString() ?: "null"},"normBBelowFloor":${normB?.let { it.isFinite() && it <= INTER_RESTART_VECTOR_NORM_FLOOR }?.toString() ?: "null"}}"""
        }
        val contextFields = listOf(
            "\"restart\":" + context.restart,
            "\"previousRightCorrectionSourceSide\":" +
                (context.previousRightCorrectionSourceSide?.let { jsonDiagnosticString(it) } ?: "null"),
            "\"currentRightCorrectionSourceSide\":" +
                (context.currentRightCorrectionSourceSide?.let { jsonDiagnosticString(it) } ?: "null"),
            jsonDiagnosticNumberFields("previousRawRightResidualNorm", context.previousRawRightResidualNorm),
            jsonDiagnosticNumberFields("currentRawRightResidualNorm", context.currentRawRightResidualNorm),
            jsonDiagnosticNumberFields(
                "previousRightResidualInnovationNorm", context.previousRightResidualInnovationNorm
            ),
            jsonDiagnosticNumberFields(
                "currentRightResidualInnovationNorm", context.currentRightResidualInnovationNorm
            ),
            jsonDiagnosticNumberFields(
                "previousAppendedRightCorrectionNorm", context.previousAppendedRightCorrectionNorm
            ),
            jsonDiagnosticNumberFields(
                "currentAppendedRightCorrectionNorm", context.currentAppendedRightCorrectionNorm
            ),
            jsonDiagnosticNumberFields(
                "previousCorrectionActiveBasisProjectionFraction",
                context.previousCorrectionActiveBasisProjectionFraction
            ),
            jsonDiagnosticNumberFields(
                "previousCorrectionRetainedSubspaceProjectionFraction",
                context.previousCorrectionRetainedSubspaceProjectionFraction
            ),
            jsonDiagnosticNumberFields(
                "previousCorrectionRetainedSubspaceEnergyFraction",
                context.previousCorrectionRetainedSubspaceEnergyFraction
            ),
            jsonDiagnosticNumberFields(
                "previousCorrectionDiscardedSubspaceNormFraction",
                context.previousCorrectionDiscardedSubspaceNormFraction
            ),
            jsonDiagnosticNumberFields(
                "previousCorrectionDiscardedSubspaceEnergyFraction",
                context.previousCorrectionDiscardedSubspaceEnergyFraction
            ),
            jsonDiagnosticNumberFields(
                "fallbackForwardImagePreviousCorrectionRawDot",
                context.fallbackForwardImagePreviousCorrectionRawDot
            ),
            jsonDiagnosticNumberFields(
                "fallbackAdjointImagePreviousCorrectionNormalizedDot",
                context.fallbackAdjointImagePreviousCorrectionNormalizedDot
            ),
            jsonDiagnosticNumberFields(
                "fallbackLeftResidualNormalizationScale",
                context.fallbackLeftResidualNormalizationScale
            ),
            jsonDiagnosticNumberFields(
                "fallbackAdjointIdentityRescaledDot",
                context.fallbackAdjointIdentityRescaledDot
            ),
            jsonDiagnosticNumberFields(
                "fallbackAdjointIdentityAbsoluteError",
                context.fallbackAdjointIdentityAbsoluteError
            ),
            jsonDiagnosticNumberFields(
                "fallbackForwardImageLeftResidualCosine",
                context.fallbackForwardImageLeftResidualCosine
            ),
            jsonDiagnosticNumberFields(
                "currentRawRightResidualPreviousCorrectionCosine",
                context.currentRawRightResidualPreviousCorrectionCosine
            ),
            jsonDiagnosticNumberFields(
                "currentRightInnovationPreviousCorrectionCosine",
                context.currentRightInnovationPreviousCorrectionCosine
            ),
            jsonDiagnosticNumberFields(
                "fallbackAdjointImagePreviousCorrectionCosine",
                context.fallbackAdjointImagePreviousCorrectionCosine
            ),
            jsonDiagnosticNumberFields(
                "fallbackPostMgsPreviousCorrectionCosine",
                context.fallbackPostMgsPreviousCorrectionCosine
            ),
            jsonDiagnosticNumberFields(
                "fallbackAcceptedCorrectionPreviousCorrectionCosine",
                context.fallbackAcceptedCorrectionPreviousCorrectionCosine
            ),
            "\"previousAcceptedRightCorrectionRestart\":" +
                (context.previousAcceptedRightCorrectionRestart?.toString() ?: "null"),
            "\"previousAcceptedRightCorrectionRetainedIndex\":" +
                (context.previousAcceptedRightCorrectionRetainedIndex?.toString() ?: "null"),
            "\"currentCorrectionRestart\":" + context.currentCorrectionRestart,
            "\"currentCorrectionRetainedIndex\":" + context.currentCorrectionRetainedIndex,
            "\"previousCorrectionPairingValid\":" +
                (context.previousCorrectionPairingValid?.toString() ?: "null"),
            "\"previousCorrectionDimensionMatches\":" +
                (context.previousCorrectionDimensionMatches?.toString() ?: "null"),
            jsonDiagnosticNumberFields(
                "rightBasisPreOrthogonalityDefectFrobenius",
                context.rightBasisPreOrthogonalityDefectFrobenius
            ),
            jsonDiagnosticNumberFields(
                "rightBasisPostOrthogonalityDefectFrobenius",
                context.rightBasisPostOrthogonalityDefectFrobenius
            ),
            jsonDiagnosticNumberFields("forwardPreviousCorrectionNorm", context.forwardPreviousCorrectionNorm),
            jsonDiagnosticNumberFields("leftResidualNorm", context.leftResidualNorm),
            jsonDiagnosticNumberFields("previousRightCorrectionNorm", context.previousRightCorrectionNorm),
            jsonDiagnosticNumberFields("adjointImageNorm", context.adjointImageNorm),
            jsonDiagnosticNumberFields("cosineDenominatorRatioR", context.cosineDenominatorRatioR),
            "\"cosineDenominatorRatioRInvalidReason\":" +
                (context.cosineDenominatorRatioRInvalidReason?.let { jsonDiagnosticString(it) } ?: "null"),
            jsonDiagnosticNumberFields("rawForwardLeftResidualCosine", context.rawForwardLeftResidualCosine),
            jsonDiagnosticNumberFields("rawAdjointImagePreviousCorrectionCosine", context.rawAdjointImagePreviousCorrectionCosine),
            jsonDiagnosticNumberFields("postMgsLeftResidualNorm", context.postMgsLeftResidualNorm),
            jsonDiagnosticNumberFields("postMgsAdjointImageNorm", context.postMgsAdjointImageNorm),
            jsonDiagnosticNumberFields("postMgsCosineDenominatorRatioR", context.postMgsCosineDenominatorRatioR),
            jsonDiagnosticNumberFields("leftResidualRemovedNorm", context.leftResidualRemovedNorm),
            jsonDiagnosticNumberFields("leftResidualOrthogonalizedNorm", context.leftResidualOrthogonalizedNorm),
            jsonDiagnosticNumberFields("leftResidualRemovedEnergyFraction", context.leftResidualRemovedEnergyFraction),
            jsonDiagnosticNumberFields("leftResidualOrthogonalizedEnergyFraction", context.leftResidualOrthogonalizedEnergyFraction),
            jsonDiagnosticNumberFields("leftResidualDecompositionReconstructionError", context.leftResidualDecompositionReconstructionError),
            jsonDiagnosticNumberFields("leftResidualRawRestartedLeftProjectionNormFraction", context.leftResidualRawRestartedLeftProjectionNormFraction),
            jsonDiagnosticNumberFields("leftResidualRawMaximumRestartedLeftCosine", context.leftResidualRawMaximumRestartedLeftCosine),
            jsonDiagnosticNumberFields("leftResidualRawPreviousAcceptedLeftCorrectionCosine", context.leftResidualRawPreviousAcceptedLeftCorrectionCosine),
            jsonDiagnosticNumberFields("leftResidualRawPreviousRawWeakestLeftResidualCosine", context.leftResidualRawPreviousRawWeakestLeftResidualCosine),
            jsonDiagnosticNumberFields("leftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine", context.leftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine),
            jsonDiagnosticNumberFields("leftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine", context.leftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine),
            jsonDiagnosticNumberFields("candidateLeftNorm", context.candidateLeftNorm),
            jsonDiagnosticNumberFields("candidateLeftOrthogonalizedResidualDirectionCosine", context.candidateLeftOrthogonalizedResidualDirectionCosine),
            jsonDiagnosticNumberFields("candidateLeftNormalizationScale", context.candidateLeftNormalizationScale),
            "\"rightProjectionBasisValid\":" + (context.rightProjectionBasisValid?.toString() ?: "null"),
            "\"rightProjectionBasisSize\":" + (context.rightProjectionBasisSize?.toString() ?: "null"),
            jsonDiagnosticNumberFields("rightPreviousCorrectionParallelNorm", context.rightPreviousCorrectionParallelNorm),
            jsonDiagnosticNumberFields("rightPreviousCorrectionPerpendicularNorm", context.rightPreviousCorrectionPerpendicularNorm),
            jsonDiagnosticNumberFields("rightPreviousCorrectionPerpendicularEnergyFraction", context.rightPreviousCorrectionPerpendicularEnergyFraction),
            jsonDiagnosticNumberFields("rightCandidateParallelNorm", context.rightCandidateParallelNorm),
            jsonDiagnosticNumberFields("rightCandidatePerpendicularNorm", context.rightCandidatePerpendicularNorm),
            jsonDiagnosticNumberFields("rightCandidatePerpendicularEnergyFraction", context.rightCandidatePerpendicularEnergyFraction),
            jsonDiagnosticNumberFields("vParallelDotCPerp", context.vParallelDotCPerp),
            jsonDiagnosticNumberFields("vPerpDotCPerp", context.vPerpDotCPerp),
            jsonDiagnosticNumberFields("vPrevDotCPerp", context.vPrevDotCPerp),
            jsonDiagnosticNumberFields("vParallelDotCPerpCosine", context.vParallelDotCPerpCosine),
            jsonDiagnosticNumberFields("vPerpDotCPerpCosine", context.vPerpDotCPerpCosine),
            jsonDiagnosticNumberFields("vPrevDotCPerpCosine", context.vPrevDotCPerpCosine),
            jsonDiagnosticNumberFields("rightPreviousCorrectionProjectionReconstructionError", context.rightPreviousCorrectionProjectionReconstructionError),
            jsonDiagnosticNumberFields("rightCandidateProjectionReconstructionError", context.rightCandidateProjectionReconstructionError),
            jsonDiagnosticNumberFields("rightCandidateRawAdjointDirectionCosine", context.rightCandidateRawAdjointDirectionCosine),
            jsonDiagnosticNumberFields("rightCandidateRawAdjointNormRatio", context.rightCandidateRawAdjointNormRatio),
            jsonDiagnosticNumberFields("rightCandidateExpectedNormRatioFromLeftNormalization", context.rightCandidateExpectedNormRatioFromLeftNormalization),
            jsonDiagnosticNumberFields("rightCandidateRawAdjointNormRatioRelativeError", context.rightCandidateRawAdjointNormRatioRelativeError),
            jsonDiagnosticNumberFields("rightCandidatePerpVsActualPostMgsNorm", context.rightCandidatePerpVsActualPostMgsNorm),
            jsonDiagnosticNumberFields("rightCandidatePerpVsActualPostMgsDirectionCosine", context.rightCandidatePerpVsActualPostMgsDirectionCosine),
            jsonDiagnosticNumberFields("rightActualPostMgsReplayError", context.rightActualPostMgsReplayError),
            jsonDiagnosticNumberFields("rightActualPostMgsPreviousCorrectionCosine", context.rightActualPostMgsPreviousCorrectionCosine),
        ).joinToString(",")
        val report = diagnosticReportFile()
        report.parentFile?.mkdirs()
        val json = "{\"schema\":\"sr-abc-3072-inter-restart-failure-v1\"," +
            "\"status\":\"FAILED\",\"stage\":\"inter_restart_orthogonality_invariant\"," +
            "\"failureMessage\":" + jsonDiagnosticString(failureMessage) +
            ",\"failureContext\":{" + contextFields + "},\"invariants\":" + invariants +
            ",\"exploratoryTelemetry\":" + (exploratoryTelemetryJson ?: "null") + "}"
        report.writeText(json, Charsets.UTF_8)
        println("SR_ABC_3072_FAILURE_REPORT_PATH=${report.absolutePath}")
    }

    /**
     * Compatible-left-start thick restart on A_C/A_C^T. u0=A_C z lies in range(A_C);
     * v1=A_C^T u0 lies in range(A_C^T). Later vectors are operator residuals or
     * linear combinations, preserving the relevant row spaces without a nullspace projector.
     */
    private fun thickRestartedGolubKahanDiagnostic(
        rows: List<MeasurementRow>, columnCount: Int,
        initialKrylovPairs: Int = 72, restartCount: Int = 5,
        retainedPairs: Int = 12, reportedWeakPairs: Int = 8
    ): ThickRestartedGolubKahanDiagnostic = thickRestartedGolubKahanDiagnosticCore(
        rows, columnCount, initialKrylovPairs, restartCount, retainedPairs, reportedWeakPairs,
        RestartInvariantFailurePolicy.STRICT
    )

    /** Shared restart implementation; policy changes only invariant throw vs telemetry. */
    private fun thickRestartedGolubKahanDiagnosticCore(
        rows: List<MeasurementRow>, columnCount: Int,
        initialKrylovPairs: Int, restartCount: Int,
        retainedPairs: Int, reportedWeakPairs: Int,
        invariantFailurePolicy: RestartInvariantFailurePolicy
    ): ThickRestartedGolubKahanDiagnostic {
        require(rows.isNotEmpty() && columnCount > 0 && initialKrylovPairs > retainedPairs)
        require(restartCount > 0 && retainedPairs >= reportedWeakPairs && reportedWeakPairs > 0)
        val seed = SEED + 24002
        val random = Random(seed)
        val initialRight = DoubleArray(columnCount) { random.nextDouble(-1.0, 1.0) }
        val compatibleLeft = sparseMeasurementApply(rows, initialRight)
        val compatibleLeftNorm = norm(compatibleLeft)
        require(compatibleLeftNorm > 0.0 && compatibleLeftNorm.isFinite())
        val leftBasis = mutableListOf(scale(compatibleLeft, 1.0 / compatibleLeftNorm))
        val firstRight = sparseMeasurementAdjoint(rows, leftBasis[0], columnCount)
        val firstRightNorm = norm(firstRight)
        require(firstRightNorm > 0.0 && firstRightNorm.isFinite())
        val rightBasis = mutableListOf(scale(firstRight, 1.0 / firstRightNorm))
        var maximumLeakage = 0.0
        var actualInitialPairs = 1
        for (step in 1 until initialKrylovPairs) {
            val rLeft = sparseMeasurementApply(rows, rightBasis.last())
            maximumLeakage = max(maximumLeakage, reorthogonalize(rLeft, leftBasis))
            val nl = norm(rLeft)
            if (!(nl > 1e-13 && nl.isFinite())) break
            val nextLeft = scale(rLeft, 1.0 / nl)
            val rRight = sparseMeasurementAdjoint(rows, nextLeft, columnCount)
            maximumLeakage = max(maximumLeakage, reorthogonalize(rRight, rightBasis))
            val nr = norm(rRight)
            if (!(nr > 1e-13 && nr.isFinite())) break
            leftBasis += nextLeft
            rightBasis += scale(rRight, 1.0 / nr)
            actualInitialPairs++
        }
        val residualTolerance = 1e-6
        val stabilityTolerance = 1e-3
        val history = mutableListOf<ThickRestartIteration>()
        var previousSmallest: List<Double>? = null
        var previousWeakestLifted: List<LiftedSingularRitz>? = null
        var previousRawWeakestLeftResidual: DoubleArray? = null
        var previousAcceptedLeftCorrection: DoubleArray? = null
        var previousAcceptedRightCorrection: DoubleArray? = null
        var previousAcceptedRightCorrectionRestart: Int? = null
        var previousAcceptedRightCorrectionRetainedIndex: Int? = null
        var actualRestarts = 0
        val exploratoryInvariantFailures = mutableListOf<String>()
        for (restart in 0..restartCount) {
            val basisCheckpointAudits = mutableListOf<BasisCheckpointAudit>()
            val krylovBasisAudit = basisCheckpointAudit(
                "KRYLOV_BASIS_AUGMENTATION", leftBasis, rightBasis, rows.size, columnCount
            )
            basisCheckpointAudits += krylovBasisAudit
            val core = projectedMeasurementCore(rows, leftBasis, rightBasis)
            val svd = oneSidedJacobiSvd(core)
            // Projected bidiagonalisation/SVD consumes the same unmodified Krylov
            // bases, so preserve the exact measured snapshot under this checkpoint.
            basisCheckpointAudits += krylovBasisAudit.copy(
                checkpoint = "PROJECTED_BIDIAGONALIZATION_AND_SVD"
            )
            check(svd.converged) { "Thick-restarted projected-core Jacobi SVD did not converge" }
            val lifted = liftSingularRitzPairs(
                rows, columnCount, leftBasis, rightBasis, core, svd, retainedPairs
            )
            check(lifted.size >= reportedWeakPairs) {
                "Thick-restarted projection produced too few finite singular Ritz pairs"
            }
            val currentWeakestLifted = lifted.take(reportedWeakPairs)
            val weakest = currentWeakestLifted.map { it.check }
            val continuityAudit = previousWeakestLifted?.let { previous ->
                ritzContinuityAudit(restart - 1, restart, previous, currentWeakestLifted, reportedWeakPairs)
            }
            val currentValues = weakest.map { it.singularValueRitz }
            val relativeChange = previousSmallest?.let { previous ->
                var largest = 0.0
                for (i in 0 until min(previous.size, currentValues.size)) {
                    largest = max(largest, abs(currentValues[i] - previous[i]) /
                        max(1e-300, max(abs(currentValues[i]), abs(previous[i]))))
                }
                largest
            }
            val selectionAudit = basisCheckpointAudit(
                "RITZ_VECTOR_SELECTION_AND_ORDERING",
                lifted.map { it.leftVector }, lifted.map { it.rightVector }, rows.size, columnCount
            )
            basisCheckpointAudits += selectionAudit
            val retained = lifted.take(retainedPairs)
            // Retention is a distinct checkpoint even when the current projected
            // solve yields exactly the requested number of Ritz pairs.
            basisCheckpointAudits += selectionAudit.copy(
                checkpoint = "RETAINED_12_SMALLEST_RITZ_PAIRS"
            )
            // This audit is frozen before any sequential correction is appended.
            // Every residual is projected against the same immutable 12-vector bases.
            val frozenAudit = frozenBasisInnovationAudit(rows, columnCount, retained)
            val discardedRitzVectors = liftDiscardedRitzVectors(
                leftBasis, rightBasis, core, svd, retained.size
            )
            val overlapAudit = retainedDiscardedOverlapAudit(retained, discardedRitzVectors, frozenAudit.jointResidualSvdReference, rows.size, columnCount)
            val weakestPair = retained.first()
            val retainedRightVectors = retained.map { it.rightVector }
            val previousRightCorrectionRetainedProjectionFraction =
                subspaceProjectionFraction(previousAcceptedRightCorrection, retainedRightVectors)
            val previousRightCorrectionNormForProjection =
                previousAcceptedRightCorrection?.let { stableDiagnosticNorm(it) }
            val previousRightCorrectionRetainedComplementFraction =
                previousRightCorrectionRetainedProjectionFraction?.let {
                    sqrt((1.0 - it * it).coerceAtLeast(0.0))
                }
            val previousRightCorrectionRetainedComplementNorm =
                if (previousRightCorrectionNormForProjection != null &&
                    previousRightCorrectionRetainedComplementFraction != null)
                    previousRightCorrectionNormForProjection * previousRightCorrectionRetainedComplementFraction
                else null
            val currentRawWeakestLeftResidual = sparseMeasurementApply(rows, weakestPair.rightVector)
            axpy(currentRawWeakestLeftResidual, -weakestPair.check.singularValueRitz, weakestPair.leftVector)
            val currentRawWeakestRightResidual = sparseMeasurementAdjoint(rows, weakestPair.leftVector, columnCount)
            axpy(currentRawWeakestRightResidual, -weakestPair.check.singularValueRitz, weakestPair.rightVector)
            val crossAudit = vectorPairAudit(previousRawWeakestLeftResidual, currentRawWeakestLeftResidual, false)
            val previousCorrectionAudit = vectorPairAudit(previousAcceptedLeftCorrection, currentRawWeakestLeftResidual, true)
            if (restart == restartCount) {
                val finalTracking = InterRestartTracking(crossAudit.cosine, previousCorrectionAudit.dot, previousCorrectionAudit.cosine,
                    invalidScalarAudit(), invalidScalarAudit(), norm(currentRawWeakestRightResidual).takeIf { it.isFinite() }, null, null, null)
                history += ThickRestartIteration(
                    restart, rightBasis.size, weakest, 0, emptyList(), finalTracking,
                    frozenAudit, basisCheckpointAudits, overlapAudit, relativeChange,
                    ritzContinuityAudit = continuityAudit,
                    preparedLeftBasisSize = leftBasis.size,
                    preparedRightBasisSize = rightBasis.size,
                    expansionAttempted = false,
                    expansionOutcome = "NOT_RUN_FINAL_PROJECTION",
                    terminationReason = "FINAL_PROJECTION_NO_EXPANSION_ATTEMPT",
                    previousRightCorrectionRetainedProjectionFraction =
                        previousRightCorrectionRetainedProjectionFraction,
                    previousRightCorrectionRetainedComplementNorm =
                        previousRightCorrectionRetainedComplementNorm,
                    previousRightCorrectionRetainedComplementFraction =
                        previousRightCorrectionRetainedComplementFraction
                )
                break
            }
            val restartedLeft = retained.map { it.leftVector.copyOf() }.toMutableList()
            val restartedRight = retained.map { it.rightVector.copyOf() }.toMutableList()
            var appended = 0
            val expansionTrace = mutableListOf<CorrectionExpansionTrace>()
            var weakestRightResidualInnovationNorm: Double? = null
            var weakestLeftCorrection: DoubleArray? = null
            var weakestRightCorrection: DoubleArray? = null
            var weakestRightCorrectionSourceSide: String? = null
            var weakestRawRightResidualPreviousCorrectionCosine: Double? = null
            var weakestInnovationRightResidualPreviousCorrectionCosine: Double? = null
            var weakestFallbackAdjointImagePreviousCorrectionCosine: Double? = null
            var weakestFallbackPostMgsPreviousCorrectionCosine: Double? = null
            var weakestFallbackForwardImagePreviousCorrectionRawDot: Double? = null
            var weakestFallbackAdjointImagePreviousCorrectionNormalizedDot: Double? = null
            var weakestFallbackLeftResidualNormalizationScale: Double? = null
            var weakestFallbackAdjointIdentityRescaledDot: Double? = null
            var weakestFallbackAdjointIdentityAbsoluteError: Double? = null
            var weakestFallbackForwardImageLeftResidualCosine: Double? = null
            var weakestFallbackAcceptedCorrectionPreviousCorrectionCosine: Double? = null
            var weakestPreviousCorrectionPairingValid: Boolean? = null
            var weakestPreviousCorrectionDimensionMatches: Boolean? = null
            var weakestForwardPreviousCorrectionNorm: Double? = null
            var weakestLeftResidualNorm: Double? = null
            var weakestPreviousRightCorrectionNorm: Double? = null
            var weakestAdjointImageNorm: Double? = null
            var weakestCosineDenominatorRatioR: Double? = null
            var weakestCosineDenominatorRatioRInvalidReason: String? = null
            var weakestRawForwardLeftResidualCosine: Double? = null
            var weakestRawAdjointImagePreviousCorrectionCosine: Double? = null
            var weakestPostMgsLeftResidualNorm: Double? = null
            var weakestPostMgsAdjointImageNorm: Double? = null
            var weakestPostMgsCosineDenominatorRatioR: Double? = null
            var weakestLeftResidualRemovedNorm: Double? = null
            var weakestLeftResidualOrthogonalizedNorm: Double? = null
            var weakestLeftResidualRemovedEnergyFraction: Double? = null
            var weakestLeftResidualOrthogonalizedEnergyFraction: Double? = null
            var weakestLeftResidualDecompositionReconstructionError: Double? = null
            var weakestLeftResidualRawRestartedLeftProjectionNormFraction: Double? = null
            var weakestLeftResidualRawMaximumRestartedLeftCosine: Double? = null
            var weakestLeftResidualRawPreviousAcceptedLeftCorrectionCosine: Double? = null
            var weakestLeftResidualRawPreviousRawWeakestLeftResidualCosine: Double? = null
            var weakestLeftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine: Double? = null
            var weakestLeftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine: Double? = null
            var weakestCandidateLeftNorm: Double? = null
            var weakestCandidateLeftOrthogonalizedResidualDirectionCosine: Double? = null
            var weakestCandidateLeftNormalizationScale: Double? = null
            var weakestRightProjectionBasisValid: Boolean? = null
            var weakestRightProjectionBasisSize: Int? = null
            var weakestRightPreviousCorrectionParallelNorm: Double? = null
            var weakestRightPreviousCorrectionPerpendicularNorm: Double? = null
            var weakestRightPreviousCorrectionPerpendicularEnergyFraction: Double? = null
            var weakestRightCandidateParallelNorm: Double? = null
            var weakestRightCandidatePerpendicularNorm: Double? = null
            var weakestRightCandidatePerpendicularEnergyFraction: Double? = null
            var weakestVParallelDotCPerp: Double? = null
            var weakestVPerpDotCPerp: Double? = null
            var weakestVPrevDotCPerp: Double? = null
            var weakestVParallelDotCPerpCosine: Double? = null
            var weakestVPerpDotCPerpCosine: Double? = null
            var weakestVPrevDotCPerpCosine: Double? = null
            var weakestRightPreviousCorrectionProjectionReconstructionError: Double? = null
            var weakestRightCandidateProjectionReconstructionError: Double? = null
            var weakestRightCandidateRawAdjointDirectionCosine: Double? = null
            var weakestRightCandidateRawAdjointNormRatio: Double? = null
            var weakestRightCandidateExpectedNormRatioFromLeftNormalization: Double? = null
            var weakestRightCandidateRawAdjointNormRatioRelativeError: Double? = null
            var weakestRightCandidatePerpVsActualPostMgsNorm: Double? = null
            var weakestRightCandidatePerpVsActualPostMgsDirectionCosine: Double? = null
            var weakestRightActualPostMgsReplayError: Double? = null
            var weakestRightActualPostMgsPreviousCorrectionCosine: Double? = null
            var weakestRightProjectionCandidatePerp: DoubleArray? = null
            var weakestRightProjectionCandidateBeforeMgs: DoubleArray? = null
            for ((retainedIndex, pair) in retained.withIndex()) {
                val sigma = pair.check.singularValueRitz
                val rLeft = sparseMeasurementApply(rows, pair.rightVector)
                axpy(rLeft, -sigma, pair.leftVector)
                val rRight = sparseMeasurementAdjoint(rows, pair.leftVector, columnCount)
                axpy(rRight, -sigma, pair.rightVector)

                // Sequential innovation is measured after all earlier accepted
                // corrections in this restart; frozen values remain separate.
                val rawLeftResidualNorm = norm(rLeft)
                val rawRightResidualNorm = norm(rRight)
                if (retainedIndex == 0) {
                    weakestPreviousCorrectionPairingValid =
                        previousAcceptedRightCorrection != null &&
                            previousAcceptedRightCorrectionRestart == restart - 1 &&
                            previousAcceptedRightCorrectionRetainedIndex == 0
                    weakestPreviousCorrectionDimensionMatches =
                        previousAcceptedRightCorrection?.size == columnCount
                }
                if (retainedIndex == 0) {
                    weakestRawRightResidualPreviousCorrectionCosine =
                        stableDiagnosticCosine(previousAcceptedRightCorrection, rRight)
                }
                val rawLeftResidualForCoupling = rLeft.copyOf()
                val rawRightResidualForCoupling = rRight.copyOf()
                val rawLeftResidualForDiagnostics =
                    if (retainedIndex == 0) rawLeftResidualForCoupling.copyOf() else null
                maximumLeakage = max(maximumLeakage, reorthogonalize(rLeft, restartedLeft))
                maximumLeakage = max(maximumLeakage, reorthogonalize(rRight, restartedRight))
                if (retainedIndex == 0) {
                    weakestInnovationRightResidualPreviousCorrectionCosine =
                        stableDiagnosticCosine(previousAcceptedRightCorrection, rRight)
                }
                val nl = norm(rLeft)
                val nr = norm(rRight)
                if (retainedIndex == 0) weakestRightResidualInnovationNorm = nr.takeIf { it.isFinite() }
                val leftInnovationFraction =
                    if (rawLeftResidualNorm > 0.0) nl / rawLeftResidualNorm else 0.0
                val rightInnovationFraction =
                    if (rawRightResidualNorm > 0.0) nr / rawRightResidualNorm else 0.0
                val frozenTrace = frozenAudit.pairTraces[retainedIndex]

                // Keep the existing sequential expansion policy and report the
                // opposite-operator image survival for whichever source side is chosen.
                var leftCorrection: DoubleArray? = null
                var rightCorrection: DoubleArray? = null
                val attempts = mutableListOf<CorrectionExpansionAttempt>()
                if (nr >= nl && nr > INTER_RESTART_VECTOR_NORM_FLOOR && nr.isFinite()) {
                    val candidateRight = scale(rRight, 1.0 / nr)
                    val candidateLeft = sparseMeasurementApply(rows, candidateRight)
                    val candidateLeftBeforeMgsForCoupling = candidateLeft.copyOf()
                    val pairedImageNorm = norm(candidateLeft)
                    val pairedLeakage = reorthogonalize(candidateLeft, restartedLeft)
                    maximumLeakage = max(maximumLeakage, pairedLeakage)
                    val candidateLeftNorm = norm(candidateLeft)
                    val pairedImageFraction =
                        if (pairedImageNorm > 0.0) candidateLeftNorm / pairedImageNorm else 0.0
                    val accepted = candidateLeftNorm > INTER_RESTART_VECTOR_NORM_FLOOR && candidateLeftNorm.isFinite()
                    attempts += CorrectionExpansionAttempt(
                        "RIGHT_RESIDUAL_A_C", nr, pairedImageNorm, candidateLeftNorm,
                        pairedImageFraction, pairedLeakage, accepted,
                        candidateRitzCoupling = candidateRitzCouplingAudit(
                            sourceSide = "RIGHT_RESIDUAL_A_C",
                            sourceCandidate = candidateRight,
                            sourceIsRight = true,
                            pairedImageBeforeMgs = candidateLeftBeforeMgsForCoupling,
                            pairedImageAfterMgs = candidateLeft,
                            rawLeftResidual = rawLeftResidualForCoupling,
                            rawRightResidual = rawRightResidualForCoupling,
                            weakestRitzPairs = currentWeakestLifted
                        )
                    )
                    if (accepted) {
                        rightCorrection = candidateRight
                        leftCorrection = scale(candidateLeft, 1.0 / candidateLeftNorm)
                    }
                }
                if (leftCorrection == null && nl > INTER_RESTART_VECTOR_NORM_FLOOR && nl.isFinite()) {
                    val candidateLeft = scale(rLeft, 1.0 / nl)
                    val candidateRight = sparseMeasurementAdjoint(rows, candidateLeft, columnCount)
                    val candidateRightBeforeMgsForCoupling = candidateRight.copyOf()
                    if (retainedIndex == 0) {
                        val previousCorrection = previousAcceptedRightCorrection
                        if (previousCorrection != null && previousCorrection.size == columnCount) {
                            val previousForwardImage = sparseMeasurementApply(rows, previousCorrection)
                        val rLRaw = rawLeftResidualForDiagnostics ?: rLeft.copyOf()
                        val rLPerp = rLeft.copyOf()
                        val rLRemoved = DoubleArray(rLRaw.size) { rLRaw[it] - rLPerp[it] }
                        val rLRawNorm = stableDiagnosticNorm(rLRaw)
                        val rLRemovedNorm = stableDiagnosticNorm(rLRemoved)
                        val rLPerpNorm = stableDiagnosticNorm(rLPerp)
                        val rLReconstruction = DoubleArray(rLRaw.size) {
                            rLRaw[it] - (rLRemoved[it] + rLPerp[it])
                        }
                        val rLReconstructionError = stableDiagnosticNorm(rLReconstruction)
                        val removedEnergyFraction = if (rLRawNorm > 0.0 && rLRawNorm.isFinite())
                            (rLRemovedNorm * rLRemovedNorm) / (rLRawNorm * rLRawNorm) else null
                        val perpEnergyFraction = if (rLRawNorm > 0.0 && rLRawNorm.isFinite())
                            (rLPerpNorm * rLPerpNorm) / (rLRawNorm * rLRawNorm) else null
                        val rawRestartedLeftProjection = subspaceProjectionFraction(rLRaw, restartedLeft)
                        val rawRestartedLeftCosines = restartedLeft.mapNotNull {
                            stableDiagnosticCosine(rLRaw, it)?.let { value -> abs(value) }
                        }
                        val previousLeftCorrectionOutsideRestartedLeft =
                            previousAcceptedLeftCorrection?.takeIf { it.size == rLPerp.size }?.copyOf()?.also {
                                reorthogonalize(it, restartedLeft)
                            }
                        val previousRawLeftResidualOutsideRestartedLeft =
                            previousRawWeakestLeftResidual?.takeIf { it.size == rLPerp.size }?.copyOf()?.also {
                                reorthogonalize(it, restartedLeft)
                            }
                        val forwardPreviousCorrectionNorm = stableDiagnosticNorm(previousForwardImage)
                        val previousRightCorrectionNorm = stableDiagnosticNorm(previousCorrection)
                        val rawAdjointImage = sparseMeasurementAdjoint(rows, rLRaw, columnCount)
                        val rawAdjointImageNorm = stableDiagnosticNorm(rawAdjointImage)
                        val candidateRightBeforeMgs = candidateRight.copyOf()
                        val candidateRightBeforeMgsNorm = stableDiagnosticNorm(candidateRightBeforeMgs)
                        val candidateRightRawAdjointNormRatio =
                            if (rawAdjointImageNorm != null && rawAdjointImageNorm > 0.0 &&
                                candidateRightBeforeMgsNorm != null && candidateRightBeforeMgsNorm.isFinite())
                                candidateRightBeforeMgsNorm / rawAdjointImageNorm else null
                        val expectedCandidateRightRawAdjointNormRatio = 1.0 / nl
                        weakestRightCandidateRawAdjointDirectionCosine =
                            stableDiagnosticCosine(candidateRightBeforeMgs, rawAdjointImage)
                        weakestRightCandidateRawAdjointNormRatio = candidateRightRawAdjointNormRatio
                        weakestRightCandidateExpectedNormRatioFromLeftNormalization =
                            expectedCandidateRightRawAdjointNormRatio
                        weakestRightCandidateRawAdjointNormRatioRelativeError =
                            candidateRightRawAdjointNormRatio?.let { ratio ->
                                if (expectedCandidateRightRawAdjointNormRatio.isFinite() &&
                                    expectedCandidateRightRawAdjointNormRatio > 0.0)
                                    abs(ratio / expectedCandidateRightRawAdjointNormRatio - 1.0) else null
                            }
                        val projectionBasis = cleanedProjectionBasisByTwoPassMgs(restartedRight)
                        weakestRightProjectionBasisValid = projectionBasis != null
                        weakestRightProjectionBasisSize = projectionBasis?.size
                        if (projectionBasis != null && previousCorrection.size == columnCount) {
                            val vParallel = DoubleArray(columnCount)
                            val cParallel = DoubleArray(columnCount)
                            for (basisVector in projectionBasis) {
                                axpy(vParallel, dot(basisVector, previousCorrection), basisVector)
                                axpy(cParallel, dot(basisVector, candidateRightBeforeMgs), basisVector)
                            }
                            val vPerp = DoubleArray(columnCount) { previousCorrection[it] - vParallel[it] }
                            val cPerp = DoubleArray(columnCount) { candidateRightBeforeMgs[it] - cParallel[it] }
                            val vNorm = stableDiagnosticNorm(previousCorrection)
                            val vParallelNorm = stableDiagnosticNorm(vParallel)
                            val vPerpNorm = stableDiagnosticNorm(vPerp)
                            val cNorm = stableDiagnosticNorm(candidateRightBeforeMgs)
                            val cParallelNorm = stableDiagnosticNorm(cParallel)
                            val cPerpNorm = stableDiagnosticNorm(cPerp)
                            val vEnergy = vNorm?.let { it * it }
                            val vPerpEnergy = vPerpNorm?.let { it * it }
                            val cEnergy = cNorm?.let { it * it }
                            val cPerpEnergy = cPerpNorm?.let { it * it }
                            weakestRightPreviousCorrectionParallelNorm = vParallelNorm
                            weakestRightPreviousCorrectionPerpendicularNorm = vPerpNorm
                            weakestRightPreviousCorrectionPerpendicularEnergyFraction =
                                if (vEnergy != null && vPerpEnergy != null && vEnergy > 0.0)
                                    vPerpEnergy / vEnergy else null
                            weakestRightCandidateParallelNorm = cParallelNorm
                            weakestRightCandidatePerpendicularNorm = cPerpNorm
                            weakestRightCandidatePerpendicularEnergyFraction =
                                if (cEnergy != null && cPerpEnergy != null && cEnergy > 0.0)
                                    cPerpEnergy / cEnergy else null
                            weakestVParallelDotCPerp = dot(vParallel, cPerp)
                            weakestVPerpDotCPerp = dot(vPerp, cPerp)
                            weakestVPrevDotCPerp = dot(previousCorrection, cPerp)
                            weakestVParallelDotCPerpCosine = stableDiagnosticCosine(vParallel, cPerp)
                            weakestVPerpDotCPerpCosine = stableDiagnosticCosine(vPerp, cPerp)
                            weakestVPrevDotCPerpCosine = stableDiagnosticCosine(previousCorrection, cPerp)
                            val vReconstructed = DoubleArray(columnCount) {
                                previousCorrection[it] - (vParallel[it] + vPerp[it])
                            }
                            val cReconstructed = DoubleArray(columnCount) {
                                candidateRightBeforeMgs[it] - (cParallel[it] + cPerp[it])
                            }
                            weakestRightPreviousCorrectionProjectionReconstructionError =
                                stableDiagnosticNorm(vReconstructed)
                            weakestRightCandidateProjectionReconstructionError =
                                stableDiagnosticNorm(cReconstructed)
                            weakestRightProjectionCandidatePerp = cPerp
                            weakestRightProjectionCandidateBeforeMgs = candidateRightBeforeMgs
                        }
                        val postMgsAdjointImage = sparseMeasurementAdjoint(rows, rLPerp, columnCount)
                        val postMgsAdjointImageNorm = stableDiagnosticNorm(postMgsAdjointImage)
                        val rawRatio = safeCosineDenominatorRatioR(
                            forwardPreviousCorrectionNorm, rLRawNorm, previousRightCorrectionNorm, rawAdjointImageNorm
                        )
                        val postMgsRatio = safeCosineDenominatorRatioR(
                            forwardPreviousCorrectionNorm, rLPerpNorm, previousRightCorrectionNorm, postMgsAdjointImageNorm
                        )
                        weakestForwardPreviousCorrectionNorm = forwardPreviousCorrectionNorm
                        weakestLeftResidualNorm = rLRawNorm
                        weakestPreviousRightCorrectionNorm = previousRightCorrectionNorm
                        weakestAdjointImageNorm = rawAdjointImageNorm
                        weakestCosineDenominatorRatioR = rawRatio
                        weakestCosineDenominatorRatioRInvalidReason = when {
                            listOf(forwardPreviousCorrectionNorm, rLRawNorm, previousRightCorrectionNorm, rawAdjointImageNorm)
                                .any { it == null || !it.isFinite() } -> "missing_or_non_finite_norm"
                            previousRightCorrectionNorm <= 0.0 || rawAdjointImageNorm <= 0.0 -> "zero_denominator_factor"
                            !(previousRightCorrectionNorm * rawAdjointImageNorm).isFinite() ||
                                previousRightCorrectionNorm * rawAdjointImageNorm < java.lang.Double.MIN_NORMAL ->
                                "denominator_product_overflow_or_subnormal"
                            else -> null
                        }
                        weakestRawForwardLeftResidualCosine = stableDiagnosticCosine(previousForwardImage, rLRaw)
                        weakestRawAdjointImagePreviousCorrectionCosine =
                            stableDiagnosticCosine(previousCorrection, rawAdjointImage)
                        weakestPostMgsLeftResidualNorm = rLPerpNorm
                        weakestPostMgsAdjointImageNorm = postMgsAdjointImageNorm
                        weakestPostMgsCosineDenominatorRatioR = postMgsRatio
                        weakestLeftResidualRemovedNorm = rLRemovedNorm
                        weakestLeftResidualOrthogonalizedNorm = rLPerpNorm
                        weakestLeftResidualRemovedEnergyFraction = removedEnergyFraction
                        weakestLeftResidualOrthogonalizedEnergyFraction = perpEnergyFraction
                        weakestLeftResidualDecompositionReconstructionError = rLReconstructionError
                        weakestLeftResidualRawRestartedLeftProjectionNormFraction = rawRestartedLeftProjection
                        weakestLeftResidualRawMaximumRestartedLeftCosine = rawRestartedLeftCosines.maxOrNull()
                        weakestLeftResidualRawPreviousAcceptedLeftCorrectionCosine =
                            stableDiagnosticCosine(rLRaw, previousAcceptedLeftCorrection)
                        weakestLeftResidualRawPreviousRawWeakestLeftResidualCosine =
                            stableDiagnosticCosine(rLRaw, previousRawWeakestLeftResidual)
                        weakestLeftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine =
                            stableDiagnosticCosine(rLPerp, previousLeftCorrectionOutsideRestartedLeft)
                        weakestLeftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine =
                            stableDiagnosticCosine(rLPerp, previousRawLeftResidualOutsideRestartedLeft)
                        weakestCandidateLeftNorm = stableDiagnosticNorm(candidateLeft)
                        weakestCandidateLeftOrthogonalizedResidualDirectionCosine =
                            stableDiagnosticCosine(candidateLeft, rLPerp)
                        weakestCandidateLeftNormalizationScale = 1.0 / nl
                            val forwardDotRaw = dot(previousForwardImage, rLeft)
                            val adjointDotNormalized = dot(previousCorrection, candidateRight)
                            val adjointDotRescaled = adjointDotNormalized * nl
                            weakestFallbackForwardImagePreviousCorrectionRawDot = forwardDotRaw
                            weakestFallbackAdjointImagePreviousCorrectionNormalizedDot = adjointDotNormalized
                            weakestFallbackLeftResidualNormalizationScale = 1.0 / nl
                            weakestFallbackAdjointIdentityRescaledDot = adjointDotRescaled
                            weakestFallbackAdjointIdentityAbsoluteError = abs(forwardDotRaw - adjointDotRescaled)
                            weakestFallbackForwardImageLeftResidualCosine =
                                stableDiagnosticCosine(previousForwardImage, rLeft)
                        }
                        weakestFallbackAdjointImagePreviousCorrectionCosine =
                            stableDiagnosticCosine(previousAcceptedRightCorrection, candidateRight)
                    }
                    val pairedImageNorm = norm(candidateRight)
                    val pairedLeakage = reorthogonalize(candidateRight, restartedRight)
                    if (retainedIndex == 0) {
                        weakestFallbackPostMgsPreviousCorrectionCosine =
                            stableDiagnosticCosine(previousAcceptedRightCorrection, candidateRight)
                        weakestRightActualPostMgsPreviousCorrectionCosine =
                            stableDiagnosticCosine(previousAcceptedRightCorrection, candidateRight)
                        val replayedPostMgs = weakestRightProjectionCandidateBeforeMgs?.copyOf()
                        if (replayedPostMgs != null) {
                            reorthogonalize(replayedPostMgs, restartedRight)
                            val replayDifference = DoubleArray(candidateRight.size) {
                                candidateRight[it] - replayedPostMgs[it]
                            }
                            weakestRightActualPostMgsReplayError = stableDiagnosticNorm(replayDifference)
                        }
                        val projectedCandidatePerp = weakestRightProjectionCandidatePerp
                        if (projectedCandidatePerp != null) {
                            val projectionDifference = DoubleArray(candidateRight.size) {
                                projectedCandidatePerp[it] - candidateRight[it]
                            }
                            weakestRightCandidatePerpVsActualPostMgsNorm =
                                stableDiagnosticNorm(projectionDifference)
                            weakestRightCandidatePerpVsActualPostMgsDirectionCosine =
                                stableDiagnosticCosine(projectedCandidatePerp, candidateRight)
                        }
                    }
                    maximumLeakage = max(maximumLeakage, pairedLeakage)
                    val candidateRightNorm = norm(candidateRight)
                    val pairedImageFraction =
                        if (pairedImageNorm > 0.0) candidateRightNorm / pairedImageNorm else 0.0
                    val accepted = candidateRightNorm > INTER_RESTART_VECTOR_NORM_FLOOR && candidateRightNorm.isFinite()
                    attempts += CorrectionExpansionAttempt(
                        "LEFT_RESIDUAL_A_C_TRANSPOSE", nl, pairedImageNorm, candidateRightNorm,
                        pairedImageFraction, pairedLeakage, accepted,
                        candidateRitzCoupling = candidateRitzCouplingAudit(
                            sourceSide = "LEFT_RESIDUAL_A_C_TRANSPOSE",
                            sourceCandidate = candidateLeft,
                            sourceIsRight = false,
                            pairedImageBeforeMgs = candidateRightBeforeMgsForCoupling,
                            pairedImageAfterMgs = candidateRight,
                            rawLeftResidual = rawLeftResidualForCoupling,
                            rawRightResidual = rawRightResidualForCoupling,
                            weakestRitzPairs = currentWeakestLifted
                        )
                    )
                    if (accepted) {
                        leftCorrection = candidateLeft
                        rightCorrection = scale(candidateRight, 1.0 / candidateRightNorm)
                        if (retainedIndex == 0) {
                            weakestFallbackAcceptedCorrectionPreviousCorrectionCosine =
                                stableDiagnosticCosine(previousAcceptedRightCorrection, rightCorrection)
                        }
                    }
                }
                if (leftCorrection != null && rightCorrection != null) {
                    restartedLeft += leftCorrection; restartedRight += rightCorrection; appended++
                    if (retainedIndex == 0) {
                        weakestLeftCorrection = leftCorrection.copyOf(); weakestRightCorrection = rightCorrection.copyOf()
                        weakestRightCorrectionSourceSide = attempts.lastOrNull()?.sourceSide
                    }
                }
                expansionTrace += CorrectionExpansionTrace(
                    retainedIndex, sigma,
                    rawLeftResidualNorm,
                    frozenTrace.frozenLeftInnovationNorm, frozenTrace.frozenLeftInnovationFraction,
                    nl, leftInnovationFraction,
                    rawRightResidualNorm,
                    frozenTrace.frozenRightInnovationNorm, frozenTrace.frozenRightInnovationFraction,
                    nr, rightInnovationFraction, attempts
                )
            }
            val candidateAttemptCount = expansionTrace.sumOf { it.attempts.size }
            val acceptedCandidateAttemptCount =
                expansionTrace.sumOf { trace -> trace.attempts.count { it.accepted } }
            val rejectedCandidateAttemptCount = candidateAttemptCount - acceptedCandidateAttemptCount
            val retainedPairsWithoutCandidateAttempt = expansionTrace.count { it.attempts.isEmpty() }
            val expansionOutcome = when {
                appended > 0 -> "ACCEPTED_PAIRED_EXPANSION"
                candidateAttemptCount == 0 -> "NO_VALID_SOURCE_RESIDUAL_CANDIDATES"
                acceptedCandidateAttemptCount == 0 -> "ALL_PAIRED_IMAGE_ATTEMPTS_REJECTED"
                else -> "ACCEPTED_ATTEMPT_WITHOUT_PAIRED_APPEND"
            }
            val terminationReason = if (appended == 0)
                "ZERO_ACCEPTED_EXPANSION_PAIRS" else "CONTINUE_AFTER_ACCEPTED_EXPANSION"
            if (appended > 0) {
                basisCheckpointAudits += basisCheckpointAudit(
                    "NEXT_RESTART_SUBSPACE_RECONSTRUCTION",
                    restartedLeft, restartedRight, rows.size, columnCount
                )
            }
            val successiveLeftAudit = vectorPairAudit(previousAcceptedLeftCorrection, weakestLeftCorrection, true)
            val successiveRightAudit = vectorPairAudit(previousAcceptedRightCorrection, weakestRightCorrection, true)
            val tracking = InterRestartTracking(crossAudit.cosine, previousCorrectionAudit.dot, previousCorrectionAudit.cosine,
                successiveLeftAudit.cosine, successiveRightAudit.cosine, norm(currentRawWeakestRightResidual).takeIf { it.isFinite() },
                weakestRightResidualInnovationNorm, weakestRightCorrection?.let { norm(it).takeIf { v -> v.isFinite() } }, weakestRightCorrectionSourceSide)
            val invariantAudits = listOf(
                "previousLeftCorrectionResidualCosine" to previousCorrectionAudit.cosine,
                "successiveLeftCorrectionCosine" to successiveLeftAudit.cosine,
                "successiveRightCorrectionCosine" to successiveRightAudit.cosine
            )
            val failedInvariants = invariantAudits.filter { (_, audit) -> audit.valid && audit.passed != true }
            if (failedInvariants.isNotEmpty()) {
                val failureMessage = "Inter-restart orthogonality invariant failure; " +
                    invariantAudits.joinToString("; ") { (name, audit) ->
                        scalarAuditDiagnostic(name, audit)
                    }
                val previousRightTracking = history.lastOrNull()?.interRestartTracking
                val retainedProjectionFraction = subspaceProjectionFraction(
                    previousAcceptedRightCorrection, retained.map { it.rightVector }
                )
                val retainedEnergyFraction = retainedProjectionFraction?.let { it * it }
                val discardedEnergyFraction = retainedEnergyFraction?.let { (1.0 - it).coerceAtLeast(0.0) }
                val failureContext = InterRestartFailureContext(
                    restart = restart,
                    previousRightCorrectionSourceSide = previousRightTracking?.rightCorrectionSourceSide,
                    currentRightCorrectionSourceSide = weakestRightCorrectionSourceSide,
                    previousRawRightResidualNorm = previousRightTracking?.rawRightResidualNorm,
                    currentRawRightResidualNorm = norm(currentRawWeakestRightResidual),
                    previousRightResidualInnovationNorm = previousRightTracking?.rightResidualInnovationNorm,
                    currentRightResidualInnovationNorm = weakestRightResidualInnovationNorm,
                    previousAppendedRightCorrectionNorm = previousRightTracking?.appendedRightCorrectionNorm,
                    currentAppendedRightCorrectionNorm = weakestRightCorrection?.let { norm(it) },
                    previousCorrectionActiveBasisProjectionFraction =
                        subspaceProjectionFraction(previousAcceptedRightCorrection, rightBasis),
                    previousCorrectionRetainedSubspaceProjectionFraction = retainedProjectionFraction,
                    previousCorrectionRetainedSubspaceEnergyFraction = retainedEnergyFraction,
                    previousCorrectionDiscardedSubspaceNormFraction = discardedEnergyFraction?.let { sqrt(it) },
                    previousCorrectionDiscardedSubspaceEnergyFraction = discardedEnergyFraction,
                    fallbackForwardImagePreviousCorrectionRawDot = weakestFallbackForwardImagePreviousCorrectionRawDot,
                    fallbackAdjointImagePreviousCorrectionNormalizedDot = weakestFallbackAdjointImagePreviousCorrectionNormalizedDot,
                    fallbackLeftResidualNormalizationScale = weakestFallbackLeftResidualNormalizationScale,
                    fallbackAdjointIdentityRescaledDot = weakestFallbackAdjointIdentityRescaledDot,
                    fallbackAdjointIdentityAbsoluteError = weakestFallbackAdjointIdentityAbsoluteError,
                    fallbackForwardImageLeftResidualCosine = weakestFallbackForwardImageLeftResidualCosine,
                    currentRawRightResidualPreviousCorrectionCosine =
                        weakestRawRightResidualPreviousCorrectionCosine,
                    currentRightInnovationPreviousCorrectionCosine =
                        weakestInnovationRightResidualPreviousCorrectionCosine,
                    fallbackAdjointImagePreviousCorrectionCosine =
                        weakestFallbackAdjointImagePreviousCorrectionCosine,
                    fallbackPostMgsPreviousCorrectionCosine =
                        weakestFallbackPostMgsPreviousCorrectionCosine,
                    fallbackAcceptedCorrectionPreviousCorrectionCosine =
                        weakestFallbackAcceptedCorrectionPreviousCorrectionCosine,
                    previousAcceptedRightCorrectionRestart = previousAcceptedRightCorrectionRestart,
                    previousAcceptedRightCorrectionRetainedIndex =
                        previousAcceptedRightCorrectionRetainedIndex,
                    currentCorrectionRestart = restart,
                    currentCorrectionRetainedIndex = 0,
                    previousCorrectionPairingValid = weakestPreviousCorrectionPairingValid,
                    previousCorrectionDimensionMatches = weakestPreviousCorrectionDimensionMatches,
                    rightBasisPreOrthogonalityDefectFrobenius =
                        krylovBasisAudit.right.preOrthogonalityDefectFrobenius,
                    rightBasisPostOrthogonalityDefectFrobenius =
                        krylovBasisAudit.right.postOrthogonalityDefectFrobenius,
                    forwardPreviousCorrectionNorm = weakestForwardPreviousCorrectionNorm,
                    leftResidualNorm = weakestLeftResidualNorm,
                    previousRightCorrectionNorm = weakestPreviousRightCorrectionNorm,
                    adjointImageNorm = weakestAdjointImageNorm,
                    cosineDenominatorRatioR = weakestCosineDenominatorRatioR,
                    cosineDenominatorRatioRInvalidReason = weakestCosineDenominatorRatioRInvalidReason,
                    rawForwardLeftResidualCosine = weakestRawForwardLeftResidualCosine,
                    rawAdjointImagePreviousCorrectionCosine = weakestRawAdjointImagePreviousCorrectionCosine,
                    postMgsLeftResidualNorm = weakestPostMgsLeftResidualNorm,
                    postMgsAdjointImageNorm = weakestPostMgsAdjointImageNorm,
                    postMgsCosineDenominatorRatioR = weakestPostMgsCosineDenominatorRatioR,
                    leftResidualRemovedNorm = weakestLeftResidualRemovedNorm,
                    leftResidualOrthogonalizedNorm = weakestLeftResidualOrthogonalizedNorm,
                    leftResidualRemovedEnergyFraction = weakestLeftResidualRemovedEnergyFraction,
                    leftResidualOrthogonalizedEnergyFraction = weakestLeftResidualOrthogonalizedEnergyFraction,
                    leftResidualDecompositionReconstructionError = weakestLeftResidualDecompositionReconstructionError,
                    leftResidualRawRestartedLeftProjectionNormFraction = weakestLeftResidualRawRestartedLeftProjectionNormFraction,
                    leftResidualRawMaximumRestartedLeftCosine = weakestLeftResidualRawMaximumRestartedLeftCosine,
                    leftResidualRawPreviousAcceptedLeftCorrectionCosine = weakestLeftResidualRawPreviousAcceptedLeftCorrectionCosine,
                    leftResidualRawPreviousRawWeakestLeftResidualCosine = weakestLeftResidualRawPreviousRawWeakestLeftResidualCosine,
                    leftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine =
                        weakestLeftResidualOrthogonalizedPreviousAcceptedLeftCorrectionOutsideRestartedLeftCosine,
                    leftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine =
                        weakestLeftResidualOrthogonalizedPreviousRawWeakestLeftResidualOutsideRestartedLeftCosine,
                    candidateLeftNorm = weakestCandidateLeftNorm,
                    candidateLeftOrthogonalizedResidualDirectionCosine = weakestCandidateLeftOrthogonalizedResidualDirectionCosine,
                    candidateLeftNormalizationScale = weakestCandidateLeftNormalizationScale,
                    rightProjectionBasisValid = weakestRightProjectionBasisValid,
                    rightProjectionBasisSize = weakestRightProjectionBasisSize,
                    rightPreviousCorrectionParallelNorm = weakestRightPreviousCorrectionParallelNorm,
                    rightPreviousCorrectionPerpendicularNorm = weakestRightPreviousCorrectionPerpendicularNorm,
                    rightPreviousCorrectionPerpendicularEnergyFraction = weakestRightPreviousCorrectionPerpendicularEnergyFraction,
                    rightCandidateParallelNorm = weakestRightCandidateParallelNorm,
                    rightCandidatePerpendicularNorm = weakestRightCandidatePerpendicularNorm,
                    rightCandidatePerpendicularEnergyFraction = weakestRightCandidatePerpendicularEnergyFraction,
                    vParallelDotCPerp = weakestVParallelDotCPerp,
                    vPerpDotCPerp = weakestVPerpDotCPerp,
                    vPrevDotCPerp = weakestVPrevDotCPerp,
                    vParallelDotCPerpCosine = weakestVParallelDotCPerpCosine,
                    vPerpDotCPerpCosine = weakestVPerpDotCPerpCosine,
                    vPrevDotCPerpCosine = weakestVPrevDotCPerpCosine,
                    rightPreviousCorrectionProjectionReconstructionError = weakestRightPreviousCorrectionProjectionReconstructionError,
                    rightCandidateProjectionReconstructionError = weakestRightCandidateProjectionReconstructionError,
                    rightCandidateRawAdjointDirectionCosine = weakestRightCandidateRawAdjointDirectionCosine,
                    rightCandidateRawAdjointNormRatio = weakestRightCandidateRawAdjointNormRatio,
                    rightCandidateExpectedNormRatioFromLeftNormalization = weakestRightCandidateExpectedNormRatioFromLeftNormalization,
                    rightCandidateRawAdjointNormRatioRelativeError = weakestRightCandidateRawAdjointNormRatioRelativeError,
                    rightCandidatePerpVsActualPostMgsNorm = weakestRightCandidatePerpVsActualPostMgsNorm,
                    rightCandidatePerpVsActualPostMgsDirectionCosine = weakestRightCandidatePerpVsActualPostMgsDirectionCosine,
                    rightActualPostMgsReplayError = weakestRightActualPostMgsReplayError,
                    rightActualPostMgsPreviousCorrectionCosine = weakestRightActualPostMgsPreviousCorrectionCosine,
                )
                try {
                    writeInterRestartInvariantFailureReport(invariantAudits, failureMessage, failureContext)
                } catch (reportFailure: Exception) {
                    System.err.println(
                        "Failed to persist inter-restart failure diagnostics: " +
                            "${reportFailure.javaClass.simpleName}: ${reportFailure.message}"
                    )
                }
                if (invariantFailurePolicy == RestartInvariantFailurePolicy.STRICT) {
                    throw IllegalStateException(failureMessage)
                }
                exploratoryInvariantFailures += failureMessage
            }
            val acceptedRightCorrectionRetainedProjectionFraction =
                subspaceProjectionFraction(weakestRightCorrection, retainedRightVectors)
            val acceptedRightCorrectionNormForProjection =
                weakestRightCorrection?.let { stableDiagnosticNorm(it) }
            val acceptedRightCorrectionRetainedComplementFraction =
                acceptedRightCorrectionRetainedProjectionFraction?.let {
                    sqrt((1.0 - it * it).coerceAtLeast(0.0))
                }
            val acceptedRightCorrectionRetainedComplementNorm =
                if (acceptedRightCorrectionNormForProjection != null &&
                    acceptedRightCorrectionRetainedComplementFraction != null)
                    acceptedRightCorrectionNormForProjection * acceptedRightCorrectionRetainedComplementFraction
                else null
            history += ThickRestartIteration(
                restart, rightBasis.size, weakest, appended, expansionTrace, tracking,
                frozenAudit, basisCheckpointAudits, overlapAudit, relativeChange,
                ritzContinuityAudit = continuityAudit,
                actualLeftVectorsAppended = restartedLeft.size - retained.size,
                actualRightVectorsAppended = restartedRight.size - retained.size,
                preparedLeftBasisSize = restartedLeft.size,
                preparedRightBasisSize = restartedRight.size,
                expansionAttempted = true,
                candidateAttemptCount = candidateAttemptCount,
                acceptedCandidateAttemptCount = acceptedCandidateAttemptCount,
                rejectedCandidateAttemptCount = rejectedCandidateAttemptCount,
                retainedPairsWithoutCandidateAttempt = retainedPairsWithoutCandidateAttempt,
                expansionOutcome = expansionOutcome,
                terminationReason = terminationReason,
                previousRightCorrectionRetainedProjectionFraction =
                    previousRightCorrectionRetainedProjectionFraction,
                previousRightCorrectionRetainedComplementNorm =
                    previousRightCorrectionRetainedComplementNorm,
                previousRightCorrectionRetainedComplementFraction =
                    previousRightCorrectionRetainedComplementFraction,
                acceptedRightCorrectionRetainedProjectionFraction =
                    acceptedRightCorrectionRetainedProjectionFraction,
                acceptedRightCorrectionRetainedComplementNorm =
                    acceptedRightCorrectionRetainedComplementNorm,
                acceptedRightCorrectionRetainedComplementFraction =
                    acceptedRightCorrectionRetainedComplementFraction
            )
            previousRawWeakestLeftResidual = currentRawWeakestLeftResidual.copyOf()
            previousAcceptedLeftCorrection = weakestLeftCorrection?.copyOf()
            previousAcceptedRightCorrection = weakestRightCorrection?.copyOf()
            previousAcceptedRightCorrectionRestart =
                weakestRightCorrection?.let { restart }
            previousAcceptedRightCorrectionRetainedIndex =
                weakestRightCorrection?.let { 0 }
            previousSmallest = currentValues
            previousWeakestLifted = currentWeakestLifted.map {
                LiftedSingularRitz(it.check, it.leftVector.copyOf(), it.rightVector.copyOf())
            }
            if (appended == 0) break
            leftBasis.clear()
            leftBasis.addAll(restartedLeft)
            rightBasis.clear()
            rightBasis.addAll(restartedRight)
            actualRestarts++
        }
        val finalPairs = history.last().smallestRitzPairs
        val transitions = history.drop(1).takeLast(2)
        val stable = transitions.size == 2 && transitions.all {
            val delta = it.maximumRelativeChangeFromPreviousRestart
            delta != null && delta <= stabilityTolerance
        }
        return ThickRestartedGolubKahanDiagnostic(
            rows.size, columnCount, seed, initialKrylovPairs, actualInitialPairs,
            restartCount, actualRestarts, retainedPairs, maximumLeakage, compatibleLeftNorm,
            true, history, finalPairs.all { it.relativeTwoSidedResidual <= residualTolerance },
            stable, residualTolerance, stabilityTolerance,
            executionMode = if (invariantFailurePolicy == RestartInvariantFailurePolicy.STRICT)
                "STRICT_GATE_3" else "EXPLORATORY_NOT_GATE_3",
            exploratoryInvariantFailures = exploratoryInvariantFailures.toList()
        )
    }


    /** Deterministic maximum matching plus a Konig minimum-vertex-cover certificate. */
    private fun structuralRankCheck(
        rowsByFrame: List<List<MeasurementRow>>,
        columnCount: Int,
        model: SystemModel
    ): StructuralRankCheck {
        val rows = rowsByFrame.flatten()
        val rowCount = rows.size
        val adjacency = Array(rowCount) { rows[it].indices.copyOf() }
        val columnDegree = IntArray(columnCount)
        var nonzeroEntries = 0
        for (row in adjacency) {
            nonzeroEntries += row.size
            for (column in row) {
                require(column in 0 until columnCount)
                columnDegree[column]++
            }
        }
        val pairLeft = IntArray(rowCount) { -1 }
        val pairRight = IntArray(columnCount) { -1 }
        val distance = IntArray(rowCount)
        val infinity = Int.MAX_VALUE
        var shortestDepth = infinity

        fun buildLayers(): Boolean {
            val queue = java.util.ArrayDeque<Int>()
            for (left in 0 until rowCount) {
                if (pairLeft[left] == -1) {
                    distance[left] = 0
                    queue.addLast(left)
                } else distance[left] = infinity
            }
            shortestDepth = infinity
            while (queue.isNotEmpty()) {
                val left = queue.removeFirst()
                if (distance[left] >= shortestDepth) continue
                for (right in adjacency[left]) {
                    val matchedLeft = pairRight[right]
                    if (matchedLeft == -1) shortestDepth = distance[left] + 1
                    else if (distance[matchedLeft] == infinity) {
                        distance[matchedLeft] = distance[left] + 1
                        queue.addLast(matchedLeft)
                    }
                }
            }
            return shortestDepth != infinity
        }

        fun augment(left: Int): Boolean {
            for (right in adjacency[left]) {
                val matchedLeft = pairRight[right]
                if (matchedLeft == -1) {
                    if (distance[left] + 1 == shortestDepth) {
                        pairLeft[left] = right
                        pairRight[right] = left
                        return true
                    }
                } else if (
                    distance[matchedLeft] == distance[left] + 1 && augment(matchedLeft)
                ) {
                    pairLeft[left] = right
                    pairRight[right] = left
                    return true
                }
            }
            distance[left] = infinity
            return false
        }

        var matchingSize = 0
        while (buildLayers()) {
            for (left in 0 until rowCount) {
                if (pairLeft[left] == -1 && augment(left)) matchingSize++
            }
        }

        // Alternating reachability from unmatched left vertices gives
        // minimum cover (Left minus Z_Left) union Z_Right.
        val reachableLeft = BooleanArray(rowCount)
        val reachableRight = BooleanArray(columnCount)
        val queue = java.util.ArrayDeque<Int>()
        for (left in 0 until rowCount) if (pairLeft[left] == -1) {
            reachableLeft[left] = true
            queue.addLast(left)
        }
        while (queue.isNotEmpty()) {
            val left = queue.removeFirst()
            for (right in adjacency[left]) {
                if (pairLeft[left] == right || reachableRight[right]) continue
                reachableRight[right] = true
                val matchedLeft = pairRight[right]
                if (matchedLeft != -1 && !reachableLeft[matchedLeft]) {
                    reachableLeft[matchedLeft] = true
                    queue.addLast(matchedLeft)
                }
            }
        }
        val coverLeft = BooleanArray(rowCount) { !reachableLeft[it] }
        val coverRight = reachableRight
        val coverRows = coverLeft.count { it }
        val coverColumns = coverRight.count { it }
        val coverSize = coverRows + coverColumns
        var coversEveryEdge = true
        for (left in adjacency.indices) {
            if (coverLeft[left]) continue
            for (right in adjacency[left]) if (!coverRight[right]) {
                coversEveryEdge = false
                break
            }
            if (!coversEveryEdge) break
        }
        check(coverSize == matchingSize && coversEveryEdge) {
            "Matching/vertex-cover certificate failed: matching=$matchingSize cover=$coverSize"
        }

        val matchedRows = IntArray(matchingSize)
        val matchedColumns = IntArray(matchingSize)
        var matchedIndex = 0
        for (rowIndex in 0 until rowCount) {
            if (pairLeft[rowIndex] >= 0) {
                matchedRows[matchedIndex] = rowIndex
                matchedColumns[matchedIndex] = pairLeft[rowIndex]
                matchedIndex++
            }
        }
        check(matchedIndex == matchingSize)
        val modularPrimeResults = listOf(
            modularRankOfMatchedMinor(rows, matchedRows, matchedColumns, columnCount, 2147483647L),
            modularRankOfMatchedMinor(rows, matchedRows, matchedColumns, columnCount, 1000000007L)
        )
        val exactRankLowerBound = modularPrimeResults.maxOf { it.rank }
        val modularRankCertificate = ModularRankCertificate(
            minorDimension = matchingSize,
            minorNonzeroEntries = modularPrimeResults.first().nonzeroEntries,
            primeResults = modularPrimeResults,
            exactRankLowerBound = exactRankLowerBound,
            exactRankCertified = exactRankLowerBound == matchingSize
        )
        check(modularRankCertificate.exactRankCertified) {
            "Matched-minor modular rank did not reach the structural ceiling: " +
                "rankLowerBound=$exactRankLowerBound structuralRank=$matchingSize"
        }

        // Compare sparse A^T A assembled from measurement stencils with the
        // independent frame-forward/adjoint matrix-free implementation.
        var maximumNormalParityError = 0.0
        val random = Random(SEED + 12001)
        repeat(3) {
            val probe = DoubleArray(columnCount) { random.nextDouble(-1.0, 1.0) }
            val sparseNormal = DoubleArray(columnCount)
            for (frameRows in rowsByFrame) for (row in frameRows) {
                var predicted = 0.0
                for (index in row.indices.indices) {
                    predicted += row.weights[index] * probe[row.indices[index]]
                }
                for (index in row.indices.indices) {
                    sparseNormal[row.indices[index]] += row.weights[index] * predicted
                }
            }
            val matrixFree = model.normal(probe)
            val difference = DoubleArray(columnCount) { sparseNormal[it] - matrixFree[it] }
            maximumNormalParityError = max(
                maximumNormalParityError, norm(difference) / max(1.0, norm(matrixFree))
            )
        }
        return StructuralRankCheck(
            rows=rowCount, columns=columnCount, nonzeroEntries=nonzeroEntries,
            zeroColumns=columnDegree.count { it == 0 }, structuralRank=matchingSize,
            structuralNullityLowerBound=columnCount-matchingSize,
            minimumVertexCoverRows=coverRows, minimumVertexCoverColumns=coverColumns,
            minimumVertexCoverSize=coverSize, vertexCoverCoversEveryEdge=coversEveryEdge,
            sparseNormalParityMaximumRelativeError=maximumNormalParityError,
            modularRankCertificate=modularRankCertificate
        )
    }

    private data class EigenBasisVector(
        val vector: DoubleArray,
        val normal: DoubleArray
    )

    private data class RitzBlock(
        val values: DoubleArray,
        val basis: List<EigenBasisVector>,
        /** Row = search-space vector; column = Ritz pair. */
        val coefficients: Array<DoubleArray>
    )

    private data class Weak(
        val values: DoubleArray,
        val residuals: DoubleArray,
        val relativeResiduals: DoubleArray,
        val operatorScaledResiduals: DoubleArray,
        val vectors: Array<DoubleArray>,
        val lowerGap: Double,
        val upperGap: Double,
        val iterations: Int,
        val termination: String,
        val ritzResidualCriteriaMetKPlusOne: Boolean,
        val nonzeroEigenvalueRelativeResidualsMetKPlusOne: Boolean,
        val nearZeroRitzPairCount: Int,
        val targetSubspaceResidualFrobenius: Double,
        val targetSubspaceGapLowerBound: Double,
        val targetSubspaceResidualToGapRatio: Double,
        val targetSubspaceSeparated: Boolean,
        val preconditionerShift: Double,
        val blockSize: Int,
        val tileSize: Int,
        val rowParityMaximumError: Double
    )

    /**
     * Block-Jacobi approximation to H=A^T A. Each local block is the exact
     * principal block of H for an 8x8 HR tile, assembled from the same
     * measurement stencils used by the forward operator. A positive shift is
     * used only in this preconditioner; the Rayleigh-Ritz operator remains H.
     */
    private class BlockTilePreconditioner(
        private val width: Int,
        private val height: Int,
        private val tileSize: Int,
        private val lowerFactors: Array<DoubleArray>,
        val shift: Double
    ) {
        private val tilesX = width / tileSize
        private val tilesY = height / tileSize
        private val blockElements = tileSize * tileSize
        private val blockSquares = blockElements * blockElements

        fun apply(input: DoubleArray): DoubleArray {
            require(input.size == width * height)
            val output = DoubleArray(input.size)
            val forward = DoubleArray(blockElements)
            val solved = DoubleArray(blockElements)

            for (tileY in 0 until tilesY) {
                for (tileX in 0 until tilesX) {
                    val tileIndex = tileY * tilesX + tileX
                    val lower = lowerFactors[tileIndex]
                    for (i in 0 until blockElements) {
                        val localY = i / tileSize
                        val localX = i % tileSize
                        val globalIndex = (tileY * tileSize + localY) * width +
                            tileX * tileSize + localX
                        var value = input[globalIndex]
                        val rowOffset = i * blockElements
                        for (j in 0 until i) value -= lower[rowOffset + j] * forward[j]
                        forward[i] = value / lower[rowOffset + i]
                    }

                    for (i in blockElements - 1 downTo 0) {
                        var value = forward[i]
                        for (j in i + 1 until blockElements) {
                            value -= lower[j * blockElements + i] * solved[j]
                        }
                        solved[i] = value / lower[i * blockElements + i]
                    }

                    for (i in 0 until blockElements) {
                        val localY = i / tileSize
                        val localX = i % tileSize
                        val globalIndex = (tileY * tileSize + localY) * width +
                            tileX * tileSize + localX
                        output[globalIndex] = solved[i]
                    }
                }
            }
            return output
        }
    }

    /**
     * Reconstruct the exact sparse rows of A from the repository's backward
     * warp coordinates and area-integration stencil. This is used only to
     * assemble the block preconditioner, never as a replacement forward model.
     */
    private fun measurementRows(
        mode: Mode,
        fields: List<MotionSetup>
    ): List<List<MeasurementRow>> {
        val result = ArrayList<List<MeasurementRow>>(fields.size)
        val areaWeight = 1.0 / (SCALE.toDouble() * SCALE.toDouble())

        for (setup in fields) {
            val grid = SrMotionWarpGrid.fromMotionField(setup.field, SCALE)
            val frameRows = ArrayList<MeasurementRow>(LR_W * LR_H)
            for (lowY in 0 until LR_H) {
                for (lowX in 0 until LR_W) {
                    if (mode == Mode.C_INTERIOR &&
                        (lowX == 0 || lowX == LR_W - 1 || lowY == 0 || lowY == LR_H - 1)
                    ) continue

                    val accumulated = LinkedHashMap<Int, Double>()
                    for (subY in 0 until SCALE) {
                        for (subX in 0 until SCALE) {
                            val highY = lowY * SCALE + subY
                            val highX = lowX * SCALE + subX
                            val outputIndex = highY * HR_W + highX
                            val sourceX = grid.sourceX[outputIndex]
                            val sourceY = grid.sourceY[outputIndex]
                            val x0 = kotlin.math.floor(sourceX).toInt()
                            val y0 = kotlin.math.floor(sourceY).toInt()
                            val fx = sourceX - x0.toDouble()
                            val fy = sourceY - y0.toDouble()

                            for (tapY in 0..1) {
                                val rawY = y0 + tapY
                                val wy = if (tapY == 0) 1.0 - fy else fy
                                for (tapX in 0..1) {
                                    val rawX = x0 + tapX
                                    val wx = if (tapX == 0) 1.0 - fx else fx
                                    val sourceIndex = if (mode == Mode.B_CLAMPED) {
                                        rawY.coerceIn(0, HR_H - 1) * HR_W +
                                            rawX.coerceIn(0, HR_W - 1)
                                    } else {
                                        if (rawY !in 0 until HR_H || rawX !in 0 until HR_W) {
                                            continue
                                        }
                                        rawY * HR_W + rawX
                                    }
                                    val weight = areaWeight * wy * wx
                                    accumulated[sourceIndex] =
                                        (accumulated[sourceIndex] ?: 0.0) + weight
                                }
                            }
                        }
                    }

                    val nonzero = accumulated.entries.filter { it.value != 0.0 }
                    frameRows += MeasurementRow(
                        outputIndex = lowY * LR_W + lowX,
                        indices = IntArray(nonzero.size) { nonzero[it].key },
                        weights = DoubleArray(nonzero.size) { nonzero[it].value }
                    )
                }
            }
            result += frameRows
        }
        return result
    }

    private fun buildBlockPreconditioner(
        model: SystemModel,
        fields: List<MotionSetup>,
        lambdaMaxEstimate: Double,
        probe: DoubleArray
    ): Pair<BlockTilePreconditioner, Double> {
        val rowsByFrame = measurementRows(model.mode, fields)
        assertEquals(model.measurements, rowsByFrame.sumOf { it.size })

        // Prove that the row stencils used for preconditioning reproduce the
        // actual repository forward operators on a deterministic probe.
        var maximumRowError = 0.0
        for (frameIndex in model.frames.indices) {
            val predicted = model.frames[frameIndex].apply(probe)
            for (row in rowsByFrame[frameIndex]) {
                var reconstructed = 0.0
                for (i in row.indices.indices) {
                    reconstructed += row.weights[i] * probe[row.indices[i]]
                }
                maximumRowError = max(maximumRowError, abs(reconstructed - predicted[row.outputIndex]))
            }
        }
        assertTrue("Sparse row / forward operator parity error=$maximumRowError",
            maximumRowError < 5e-11)

        val tileSize = PRECONDITIONER_TILE_SIZE
        require(HR_W % tileSize == 0 && HR_H % tileSize == 0)
        val tilesX = HR_W / tileSize
        val tilesY = HR_H / tileSize
        val tileCount = tilesX * tilesY
        val tileElements = tileSize * tileSize
        val tileMatrices = Array(tileCount) { DoubleArray(tileElements * tileElements) }

        for (frameRows in rowsByFrame) {
            for (row in frameRows) {
                for (i in row.indices.indices) {
                    val columnI = row.indices[i]
                    val yI = columnI / HR_W
                    val xI = columnI % HR_W
                    val tileI = (yI / tileSize) * tilesX + xI / tileSize
                    val localI = (yI % tileSize) * tileSize + xI % tileSize
                    val rowOffset = localI * tileElements
                    val weightI = row.weights[i]
                    val matrix = tileMatrices[tileI]

                    for (j in row.indices.indices) {
                        val columnJ = row.indices[j]
                        val yJ = columnJ / HR_W
                        val xJ = columnJ % HR_W
                        val tileJ = (yJ / tileSize) * tilesX + xJ / tileSize
                        if (tileJ != tileI) continue
                        val localJ = (yJ % tileSize) * tileSize + xJ % tileSize
                        matrix[rowOffset + localJ] += weightI * row.weights[j]
                    }
                }
            }
        }

        val shift = max(1e-12, lambdaMaxEstimate * PRECONDITIONER_SHIFT_FACTOR)
        val lowerFactors = Array(tileCount) { tileIndex ->
            val matrix = tileMatrices[tileIndex]
            val lower = DoubleArray(tileElements * tileElements)
            for (i in 0 until tileElements) {
                matrix[i * tileElements + i] += shift
                for (j in 0..i) {
                    var value = matrix[i * tileElements + j]
                    for (k in 0 until j) {
                        value -= lower[i * tileElements + k] * lower[j * tileElements + k]
                    }
                    if (i == j) {
                        check(value.isFinite() && value > 0.0) {
                            "Block-Jacobi Cholesky failed at tile=$tileIndex, pivot=$i, value=$value"
                        }
                        lower[i * tileElements + i] = sqrt(value)
                    } else {
                        lower[i * tileElements + j] = value / lower[j * tileElements + j]
                    }
                }
            }
            lower
        }
        return BlockTilePreconditioner(HR_W, HR_H, tileSize, lowerFactors, shift) to maximumRowError
    }

    private fun orthonormalizeVector(
        raw: DoubleArray,
        against: List<EigenBasisVector>
    ): DoubleArray? {
        val vector = raw.copyOf()
        val originalNorm = norm(vector)
        if (!originalNorm.isFinite() || originalNorm <= 1e-30) return null
        repeat(2) {
            for (basis in against) axpy(vector, -dot(basis.vector, vector), basis.vector)
        }
        val length = norm(vector)
        if (!length.isFinite() || length <= max(1e-14, originalNorm * 1e-10)) return null
        for (i in vector.indices) vector[i] /= length
        return vector
    }

    private fun orthonormalizePair(
        rawVector: DoubleArray,
        rawNormal: DoubleArray,
        against: List<EigenBasisVector>
    ): EigenBasisVector? {
        val vector = rawVector.copyOf()
        val normal = rawNormal.copyOf()
        val originalNorm = norm(vector)
        if (!originalNorm.isFinite() || originalNorm <= 1e-30) return null
        repeat(2) {
            for (basis in against) {
                val coefficient = dot(basis.vector, vector)
                axpy(vector, -coefficient, basis.vector)
                axpy(normal, -coefficient, basis.normal)
            }
        }
        val length = norm(vector)
        if (!length.isFinite() || length <= max(1e-14, originalNorm * 1e-10)) return null
        for (i in vector.indices) {
            vector[i] /= length
            normal[i] /= length
        }
        return EigenBasisVector(vector, normal)
    }

    private fun rayleighRitz(
        searchBasis: List<EigenBasisVector>,
        requestedCount: Int
    ): RitzBlock {
        require(searchBasis.size >= requestedCount)
        val dimension = searchBasis.size
        val projected = Array(dimension) { row ->
            DoubleArray(dimension) { column ->
                0.5 * (
                    dot(searchBasis[row].vector, searchBasis[column].normal) +
                        dot(searchBasis[column].vector, searchBasis[row].normal)
                    )
            }
        }
        val eigen = symmetricEigen(projected)
        val resultBasis = ArrayList<EigenBasisVector>(requestedCount)
        val values = DoubleArray(requestedCount)
        for (column in 0 until requestedCount) {
            val vector = DoubleArray(N)
            val normal = DoubleArray(N)
            for (row in searchBasis.indices) {
                val coefficient = eigen.vectors[row][column]
                axpy(vector, coefficient, searchBasis[row].vector)
                axpy(normal, coefficient, searchBasis[row].normal)
            }
            val length = norm(vector)
            check(length.isFinite() && length > 1e-20)
            for (i in vector.indices) {
                vector[i] /= length
                normal[i] /= length
            }
            values[column] = eigen.values[column]
            resultBasis += EigenBasisVector(vector, normal)
        }
        return RitzBlock(values, resultBasis, eigen.vectors)
    }

    private fun eigenResidual(basis: EigenBasisVector, value: Double): Double {
        return norm(DoubleArray(N) { i -> basis.normal[i] - value * basis.vector[i] })
    }

    /** Block locally-optimal preconditioned conjugate-gradient eigensolver (LOBPCG). */
    private fun blockLobpcgWeakSubspace(
        model: SystemModel,
        fields: List<MotionSetup>,
        lambdaMaxEstimate: Double,
        lockedVectors: Array<DoubleArray> = emptyArray(),
        seedSalt: Int = 0
    ): Weak {
        val operator: (DoubleArray) -> DoubleArray = { input ->
            if (lockedVectors.isEmpty()) model.normal(input)
            else projectOut(model.normal(projectOut(input, lockedVectors)), lockedVectors)
        }
        val lockedBasis = lockedVectors.map { EigenBasisVector(it, operator(it)) }
        val probeRandom = Random(SEED + 7000 + model.mode.ordinal + seedSalt)
        val probe = DoubleArray(N) { probeRandom.nextDouble(-1.0, 1.0) }
        val (preconditioner, rowParityError) =
            buildBlockPreconditioner(model, fields, lambdaMaxEstimate, probe)

        val random = Random(SEED + 4000 + model.mode.ordinal + seedSalt)
        val initialVectors = ArrayList<DoubleArray>(EIGEN_BLOCK_SIZE)
        while (initialVectors.size < EIGEN_BLOCK_SIZE) {
            val raw = DoubleArray(N) { random.nextDouble(-1.0, 1.0) }
            val normalized = orthonormalizeVector(
                raw,
                lockedBasis + initialVectors.map { EigenBasisVector(it, DoubleArray(N)) }
            )
            if (normalized != null) initialVectors += normalized
        }

        var current = rayleighRitz(
            initialVectors.map { EigenBasisVector(it, operator(it)) },
            EIGEN_BLOCK_SIZE
        )
        var previousDirections = emptyList<EigenBasisVector>()
        var iterations = 0
        var termination = "MAX_ITERATIONS"

        fun targetPairsConverged(block: RitzBlock): Boolean {
            for (index in 0..K) {
                val residual = eigenResidual(block.basis[index], block.values[index])
                val value = abs(block.values[index])
                val operatorScaledResidual = residual / max(1e-30, lambdaMaxEstimate)
                val nearZero = value <= lambdaMaxEstimate * EIGEN_NEAR_ZERO_RELATIVE_OPERATOR_THRESHOLD
                if (!residual.isFinite() ||
                    operatorScaledResidual > EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE
                ) return false
                if (nearZero && residual > EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE) {
                    return false
                }
                if (!nearZero && residual / max(1e-30, value) > EIGEN_RELATIVE_RESIDUAL_TOLERANCE) {
                    return false
                }
            }
            return true
        }

        for (iteration in 1..EIGEN_MAX_ITERATIONS) {
            if (targetPairsConverged(current)) {
                termination = "OPERATOR_SCALE_RESIDUAL_TARGET_MET_K_PLUS_ONE"
                iterations = iteration - 1
                break
            }

            val correctionDirections = ArrayList<EigenBasisVector>(EIGEN_BLOCK_SIZE)
            val againstCorrections = lockedBasis + current.basis + previousDirections
            for (column in current.basis.indices) {
                val residual = DoubleArray(N) {
                    current.basis[column].normal[it] -
                        current.values[column] * current.basis[column].vector[it]
                }
                val preconditioned = preconditioner.apply(residual)
                val normalized = orthonormalizeVector(preconditioned, againstCorrections + correctionDirections)
                    ?: continue
                correctionDirections += EigenBasisVector(normalized, operator(normalized))
            }

            if (correctionDirections.isEmpty()) {
                termination = "PRECONDITIONED_RESIDUAL_BREAKDOWN"
                iterations = iteration - 1
                break
            }

            val searchBasis = current.basis + correctionDirections + previousDirections
            val next = rayleighRitz(searchBasis, EIGEN_BLOCK_SIZE)

            val nextDirections = ArrayList<EigenBasisVector>(EIGEN_BLOCK_SIZE)
            for (column in 0 until EIGEN_BLOCK_SIZE) {
                val vector = DoubleArray(N)
                val normal = DoubleArray(N)
                val correctionStart = current.basis.size
                for (i in correctionDirections.indices) {
                    val coefficient = next.coefficients[correctionStart + i][column]
                    axpy(vector, coefficient, correctionDirections[i].vector)
                    axpy(normal, coefficient, correctionDirections[i].normal)
                }
                val previousStart = correctionStart + correctionDirections.size
                for (i in previousDirections.indices) {
                    val coefficient = next.coefficients[previousStart + i][column]
                    axpy(vector, coefficient, previousDirections[i].vector)
                    axpy(normal, coefficient, previousDirections[i].normal)
                }
                val normalized = orthonormalizePair(vector, normal, lockedBasis + next.basis + nextDirections)
                    ?: continue
                nextDirections += normalized
            }

            current = next
            previousDirections = nextDirections
            iterations = iteration
        }

        if (targetPairsConverged(current)) termination = "CONVERGED_K_PLUS_ONE"
        val values = DoubleArray(K + 1) { current.values[it] }
        val residuals = DoubleArray(K + 1) { eigenResidual(current.basis[it], values[it]) }
        val relativeResiduals = DoubleArray(K + 1) {
            residuals[it] / max(1e-30, abs(values[it]))
        }
        val operatorScaledResiduals = DoubleArray(K + 1) {
            residuals[it] / max(1e-30, lambdaMaxEstimate)
        }
        val vectors = Array(K + 1) { current.basis[it].vector }
        val nearZeroLimit = lambdaMaxEstimate * EIGEN_NEAR_ZERO_RELATIVE_OPERATOR_THRESHOLD
        val nearZeroRitzPairCount = (0..K).count { abs(values[it]) <= nearZeroLimit }
        val ritzResidualCriteriaMet = (0..K).all { index ->
            operatorScaledResiduals[index] <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE &&
                if (abs(values[index]) <= nearZeroLimit) {
                    residuals[index] <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE
                } else {
                    relativeResiduals[index] <= EIGEN_RELATIVE_RESIDUAL_TOLERANCE
                }
        }
        val nonzeroEigenvalueRelativeResidualsMet = (0..K).all { index ->
            abs(values[index]) <= nearZeroLimit ||
                relativeResiduals[index] <= EIGEN_RELATIVE_RESIDUAL_TOLERANCE
        }
        val targetSubspaceResidualFrobenius = sqrt((0 until K).sumOf { residuals[it] * residuals[it] })
        val targetSubspaceGapLowerBound =
            values[K] - residuals[K] - values[K - 1] - residuals[K - 1]
        val targetSubspaceResidualToGapRatio =
            if (targetSubspaceGapLowerBound > 0.0) targetSubspaceResidualFrobenius / targetSubspaceGapLowerBound
            else Double.POSITIVE_INFINITY
        val targetSubspaceSeparated = targetSubspaceGapLowerBound > 0.0 &&
            targetSubspaceResidualFrobenius < targetSubspaceGapLowerBound
        return Weak(
            values = values,
            residuals = residuals,
            relativeResiduals = relativeResiduals,
            operatorScaledResiduals = operatorScaledResiduals,
            vectors = vectors,
            lowerGap = values[K - 1] - values[K - 2],
            upperGap = values[K] - values[K - 1],
            iterations = iterations,
            termination = termination,
            ritzResidualCriteriaMetKPlusOne = ritzResidualCriteriaMet,
            nonzeroEigenvalueRelativeResidualsMetKPlusOne = nonzeroEigenvalueRelativeResidualsMet,
            nearZeroRitzPairCount = nearZeroRitzPairCount,
            targetSubspaceResidualFrobenius = targetSubspaceResidualFrobenius,
            targetSubspaceGapLowerBound = targetSubspaceGapLowerBound,
            targetSubspaceResidualToGapRatio = targetSubspaceResidualToGapRatio,
            targetSubspaceSeparated = targetSubspaceSeparated,
            preconditionerShift = preconditioner.shift,
            blockSize = EIGEN_BLOCK_SIZE,
            tileSize = PRECONDITIONER_TILE_SIZE,
            rowParityMaximumError = rowParityError
        )
    }

    private data class Node(val value: Double,val weight: Double,val residual: Double)
    private fun nodes(run: Lanczos, normSquared: Double): List<Node> {
        val eig=tridiagonalEigen(run.diagonal,run.off)
        val last=run.diagonal.size-1
        return eig.values.indices.map{i->Node(eig.values[i],normSquared*eig.vectors[0][i]*eig.vectors[0][i],run.terminalBeta*abs(eig.vectors[last][i]))}
    }
    private data class Probe(val coarse: List<Node>,val fine: List<Node>)
    private data class RitzInterval(
        val probeIndex: Int,
        val ritzIndex: Int,
        val lower: Double,
        val upper: Double
    )
    private data class RankLine(
        val factor: Double,val threshold: Double,val below: Double,val ci95: Double,
        val effectiveRank: Double,val delta: Double,val straddling: Int,
        val unresolvedIntervals: List<RitzInterval>,
        val envelopeLow: Double,val envelopeHigh: Double,val status: String
    )
    private data class RankResult(val lambdaMax: Double,val lines: List<RankLine>)

    /** SLQ broadens spectral coverage; counts remain estimates, never rank certificates. */
    private fun rankSweep(model: SystemModel): RankResult {
        val probes=(0 until SLQ_PROBES).map { index->
            val random=Random(SEED+3000+index)
            val start=DoubleArray(N){if(random.nextBoolean())1.0 else -1.0}
            val n2=dot(start,start)
            Probe(nodes(lanczos(model::normal,start,SLQ_COARSE),n2),nodes(lanczos(model::normal,start,SLQ_FINE),n2))
        }
        val lambdaMax=probes.maxOf{it.fine.maxOf{node->node.value+node.residual}}
        val lines=RANK_FACTORS.map{factor->
            val threshold=lambdaMax*factor
            val coarse=probes.map{p->p.coarse.filter{it.value<=threshold}.sumOf{it.weight}}
            val fine=probes.map{p->p.fine.filter{it.value<=threshold}.sumOf{it.weight}}
            val mean=fine.average()
            val variance=fine.sumOf{(it-mean)*(it-mean)}/max(1,fine.size-1).toDouble()
            val ci=2.365*sqrt(variance/fine.size)
            val delta=abs(coarse.average()-mean)
            val crossing=mutableListOf<RitzInterval>()
            for (probeIndex in probes.indices) {
                for ((ritzIndex,node) in probes[probeIndex].fine.withIndex()) {
                    val lower=node.value-node.residual
                    val upper=node.value+node.residual
                    if (lower<=threshold && upper>=threshold) {
                        crossing += RitzInterval(probeIndex,ritzIndex,max(0.0,lower),upper)
                    }
                }
            }
            val nearest=probes.map{p->p.fine.minBy{abs(it.value-threshold)}}
            val low=max(0.0,nearest.minOf{it.value-it.residual})
            val high=nearest.maxOf{it.value+it.residual}
            val unresolved=crossing.isNotEmpty() || delta>max(1.0,ci)
            RankLine(factor,threshold,mean,ci,N.toDouble()-mean,delta,crossing.size,crossing,low,high,
                if(unresolved)"UNRESOLVED" else "STOCHASTIC_ESTIMATE_ONLY")
        }
        return RankResult(lambdaMax,lines)
    }


    private data class DeflatedCandidate(
        val eigenvalue: Double,
        val residual: Double,
        val operatorScaledResidual: Double,
        val independenceFraction: Double,
        val status: String
    )
    private data class DeflatedThresholdLine(
        val factor: Double,
        val threshold: Double,
        val estimatedAdditionalEigenvaluesBelow: Double,
        val confidence95HalfWidth: Double,
        val straddlingIntervals: Int,
        val status: String
    )

private data class Combined54Check(
        val basisCount: Int,
        val gramMaximumDiagonalError: Double,
        val gramMaximumOffDiagonal: Double,
        val gramMinimumEigenvalue: Double,
        val gramMaximumEigenvalue: Double,
        val compressionEigenvalues: DoubleArray,
        val residualFrobenius: Double,
        val residualMaximumColumnNorm: Double,
        val residualRelativeToOperatorScale: Double,
        val nextComplement: Weak,
        val nextComplementLambdaMax: Double,
        val nextComplementMaximumLockedLeakage: Double,
        val nextComplementGramMaximumOffDiagonal: Double,
        val nextComplementGramMaximumDiagonalError: Double,
        val nextComplementFullHChecks: List<DeflatedCandidate>,
        val nextComplementConfirmedCount: Int,
        val nextComplementBorderlineCount: Int
    )
    private data class DeflatedNullspace(
        val lockedModeCount: Int,
        val lockedConfirmedLowerBound: Int,
        val additionalConfirmedCount: Int,
        val additionalBorderlineCount: Int,
        val candidateCountLowerBound: Int,
        val observedCandidateCountUpperBound: Int,
        val globalNullityUpperBoundCertified: Boolean,
        val k8BoundaryInsideLockedNearZeroCluster: Boolean,
        val structuralRankCheck: StructuralRankCheck,
        val maxLockedDiagonalError: Double,
        val maxLockedOffDiagonal: Double,
        val lockedGramMinimumEigenvalue: Double,
        val lockedGramMaximumEigenvalue: Double,
        val lockedSubspaceResidualFrobenius: Double,
        val projectionIdempotenceRelativeError: Double,
        val projectedSymmetryRelativeError: Double,
        val projectedPsdRayleigh: Double,
        val maxDeflatedBasisLeakage: Double,
        val minimumAdditionalRitzValue: Double,
        val minimumAdditionalRitzResidual: Double,
        val deflatedLanczosProbes: Int,
        val deflatedLanczosSteps: Int,
        val deflatedLobpcg: Weak,
        val deflatedLobpcgLambdaMax: Double,
        val deflatedLobpcgConfirmedCount: Int,
        val deflatedLobpcgBorderlineCount: Int,
        val deflatedLobpcgMaximumLockedLeakage: Double,
        val deflatedComplementGramMaximumOffDiagonal: Double,
        val deflatedComplementGramMaximumDiagonalError: Double,
        val deflatedLobpcgFullHChecks: List<DeflatedCandidate>,
        val cumulativeLockedModeCount: Int,
        val cumulativeLockedGramMaximumOffDiagonal: Double,
        val cumulativeLockedGramMaximumDiagonalError: Double,
        val cumulativeLockedSubspaceResidualFrobenius: Double,
        val secondDeflatedLobpcg: Weak,
        val secondDeflatedLobpcgLambdaMax: Double,
        val secondDeflatedLobpcgConfirmedCount: Int,
        val secondDeflatedLobpcgBorderlineCount: Int,
        val secondDeflatedLobpcgMaximumLockedLeakage: Double,
        val secondComplementGramMaximumOffDiagonal: Double,
        val secondComplementGramMaximumDiagonalError: Double,
        val secondDeflatedLobpcgFullHChecks: List<DeflatedCandidate>,
        val secondDeflatedSlqProbes: Int,
        val secondDeflatedSlqSteps: Int,
        val secondDeflatedSlqMaximumLockedLeakage: Double,
        val secondDeflatedSlqThresholds: List<DeflatedThresholdLine>,
        val thirdCumulativeLockedModeCount: Int,
        val thirdCumulativeLockedGramMaximumOffDiagonal: Double,
        val thirdCumulativeLockedGramMaximumDiagonalError: Double,
        val thirdCumulativeLockedSubspaceResidualFrobenius: Double,
        val thirdDeflatedLobpcg: Weak,
        val thirdDeflatedLobpcgLambdaMax: Double,
        val thirdDeflatedLobpcgConfirmedCount: Int,
        val thirdDeflatedLobpcgBorderlineCount: Int,
        val thirdDeflatedLobpcgMaximumLockedLeakage: Double,
        val thirdComplementGramMaximumOffDiagonal: Double,
        val thirdComplementGramMaximumDiagonalError: Double,
        val thirdDeflatedLobpcgFullHChecks: List<DeflatedCandidate>,
        val fourthCumulativeLockedModeCount: Int,
        val fourthCumulativeLockedGramMaximumOffDiagonal: Double,
        val fourthCumulativeLockedGramMaximumDiagonalError: Double,
        val fourthCumulativeLockedSubspaceResidualFrobenius: Double,
        val fourthDeflatedLobpcg: Weak,
        val fourthDeflatedLobpcgLambdaMax: Double,
        val fourthDeflatedLobpcgConfirmedCount: Int,
        val fourthDeflatedLobpcgBorderlineCount: Int,
        val fourthDeflatedLobpcgMaximumLockedLeakage: Double,
        val fourthComplementGramMaximumOffDiagonal: Double,
        val fourthComplementGramMaximumDiagonalError: Double,
        val fourthDeflatedLobpcgFullHChecks: List<DeflatedCandidate>,
        val fifthCumulativeLockedModeCount: Int,
        val fifthCumulativeLockedGramMaximumOffDiagonal: Double,
        val fifthCumulativeLockedGramMaximumDiagonalError: Double,
        val fifthCumulativeLockedSubspaceResidualFrobenius: Double,
        val fifthDeflatedLobpcg: Weak,
        val fifthDeflatedLobpcgLambdaMax: Double,
        val fifthDeflatedLobpcgConfirmedCount: Int,
        val fifthDeflatedLobpcgBorderlineCount: Int,
        val fifthDeflatedLobpcgMaximumLockedLeakage: Double,
        val fifthComplementGramMaximumOffDiagonal: Double,
        val fifthComplementGramMaximumDiagonalError: Double,
        val fifthDeflatedLobpcgFullHChecks: List<DeflatedCandidate>,
        val combined54Check: Combined54Check,
        val fourthDeflatedSlqProbes: Int,
        val fourthDeflatedSlqSteps: Int,
        val fourthDeflatedSlqMaximumLockedLeakage: Double,
        val fourthDeflatedSlqThresholds: List<DeflatedThresholdLine>,
        val thirdDeflatedSlqProbes: Int,
        val thirdDeflatedSlqSteps: Int,
        val thirdDeflatedSlqMaximumLockedLeakage: Double,
        val thirdDeflatedSlqThresholds: List<DeflatedThresholdLine>,
        val additionalCandidates: List<DeflatedCandidate>,
        val slqThresholds: List<DeflatedThresholdLine>
    )


    /** Orthogonal projector onto the complement of the locked Ritz vectors. */
    private fun projectOut(input: DoubleArray, locked: Array<DoubleArray>): DoubleArray {
        val projected = input.copyOf()
        repeat(3) {
            for (vector in locked) axpy(projected, -dot(vector, projected), vector)
        }
        return projected
    }

    /**
     * C-only complement-space diagnostic. It locks all nine computed near-zero
     * Ritz vectors, applies P H P matrix-free, and uses independent Lanczos
     * probes to search for additional low modes. Candidate-count bounds are
     * explicitly observational; this routine cannot certify global nullity.
     */
    private fun deflatedNullspaceDiagnostic(
        model: SystemModel,
        fields: List<MotionSetup>,
        locked: Array<DoubleArray>,
        lockedValues: DoubleArray,
        lockedResiduals: DoubleArray,
        lambdaMaxEstimate: Double
    ): DeflatedNullspace {
        require(model.mode == Mode.C_INTERIOR)
        require(locked.size == K + 1 && lockedValues.size == locked.size)
        require(lockedResiduals.size == locked.size)

        val gram = Array(locked.size) { i ->
            DoubleArray(locked.size) { j -> dot(locked[i], locked[j]) }
        }
        val gramEigen = symmetricEigen(gram)
        var maxDiagonalError = 0.0
        var maxOffDiagonal = 0.0
        for (i in locked.indices) for (j in locked.indices) {
            if (i == j) maxDiagonalError = max(maxDiagonalError, abs(gram[i][i] - 1.0))
            else maxOffDiagonal = max(maxOffDiagonal, abs(gram[i][j]))
        }

        val hLocked = Array(locked.size) { model.normal(locked[it]) }
        var lockedSubspaceResidualSquared = 0.0
        for (column in locked.indices) {
            val residual = hLocked[column].copyOf()
            for (row in locked.indices) {
                axpy(residual, -dot(locked[row], hLocked[column]), locked[row])
            }
            val residualNorm = norm(residual)
            lockedSubspaceResidualSquared += residualNorm * residualNorm
        }
        val lockedSubspaceResidual = sqrt(lockedSubspaceResidualSquared)

        val threshold = lambdaMaxEstimate * EIGEN_NEAR_ZERO_RELATIVE_OPERATOR_THRESHOLD
        val lockedConfirmed = locked.indices.count { index ->
            val value = lockedValues[index]
            val residual = lockedResiduals[index]
            value + residual <= threshold &&
                residual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                residual / max(1e-30, lambdaMaxEstimate) <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE
        }
        val lockedBorderline = locked.indices.count { index ->
            val value = lockedValues[index]
            val residual = lockedResiduals[index]
            value - residual <= threshold && value + residual > threshold &&
                residual / max(1e-30, lambdaMaxEstimate) <= 1e-6
        }
        val k8BoundaryInsideCluster =
            lockedValues[K - 1] + lockedResiduals[K - 1] <= threshold &&
                lockedValues[K] + lockedResiduals[K] <= threshold

        val structuralRows = measurementRows(model.mode, fields)
        assertEquals("C sparse pattern must retain all masked observations",
            model.measurements, structuralRows.sumOf { it.size })
        val structuralCheck = structuralRankCheck(structuralRows, N, model)

        val deflatedOperator: (DoubleArray) -> DoubleArray = { input ->
            val projectedInput = projectOut(input, locked)
            projectOut(model.normal(projectedInput), locked)
        }

        // Verify projector idempotence and the symmetry/PSD properties of P H P.
        val checkRandom = Random(SEED + 9750)
        val rawX = DoubleArray(N) { checkRandom.nextDouble(-1.0, 1.0) }
        val rawY = DoubleArray(N) { checkRandom.nextDouble(-1.0, 1.0) }
        val projectedX = projectOut(rawX, locked)
        val projectedY = projectOut(rawY, locked)
        val projectedTwice = projectOut(projectedX, locked)
        val projectionIdempotenceError =
            norm(DoubleArray(N) { projectedTwice[it] - projectedX[it] }) /
                max(1.0, norm(projectedX))
        val hProjectedX = deflatedOperator(projectedX)
        val hProjectedY = deflatedOperator(projectedY)
        val symmetryLeft = dot(projectedX, hProjectedY)
        val symmetryRight = dot(hProjectedX, projectedY)
        val projectedSymmetryError =
            abs(symmetryLeft - symmetryRight) /
                max(1.0, max(abs(symmetryLeft), abs(symmetryRight)))
        val projectedPsdRayleigh = dot(projectedX, hProjectedX) /
            max(1e-30, dot(projectedX, projectedX))

        val deflatedLobpcg = blockLobpcgWeakSubspace(
            model = model,
            fields = fields,
            lambdaMaxEstimate = lambdaMaxEstimate,
            lockedVectors = locked,
            seedSalt = 9700
        )
        val deflatedLobpcgLeakage = deflatedLobpcg.vectors.maxOf { vector ->
            locked.maxOf { lockedVector -> abs(dot(vector, lockedVector)) }
        }
        val complementGram = Array(K + 1) { i ->
            DoubleArray(K + 1) { j -> dot(deflatedLobpcg.vectors[i], deflatedLobpcg.vectors[j]) }
        }
        var complementGramMaxOffDiagonal = 0.0
        var complementGramMaxDiagonalError = 0.0
        for (i in 0..K) for (j in 0..K) {
            if (i == j) complementGramMaxDiagonalError =
                max(complementGramMaxDiagonalError, abs(complementGram[i][j] - 1.0))
            else complementGramMaxOffDiagonal =
                max(complementGramMaxOffDiagonal, abs(complementGram[i][j]))
        }

        // Re-evaluate every complementary Ritz vector against the original H,
        // not only PHP. This catches coupling back into the locked subspace.
        val deflatedLobpcgFullHChecks = deflatedLobpcg.vectors.map { vector ->
            val fullNormal = model.normal(vector)
            val fullEigenvalue = dot(vector, fullNormal)
            val fullResidual = norm(DoubleArray(N) { i ->
                fullNormal[i] - fullEigenvalue * vector[i]
            })
            val fullScaledResidual = fullResidual / max(1e-30, lambdaMaxEstimate)
            val fullLower = fullEigenvalue - fullResidual
            val fullUpper = fullEigenvalue + fullResidual
            val status = when {
                fullUpper <= threshold &&
                    fullResidual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                    fullScaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                    "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                fullLower <= threshold && fullScaledResidual <= 1e-6 ->
                    "BORDERLINE_ADDITIONAL_CANDIDATE"
                else -> "ABOVE_NEAR_ZERO_ENVELOPE"
            }
            DeflatedCandidate(
                fullEigenvalue, fullResidual, fullScaledResidual,
                norm(projectOut(vector, locked)) / max(1e-30, norm(vector)), status
            )
        }
        val deflatedLobpcgConfirmed =
            deflatedLobpcgFullHChecks.count { it.status == "CONFIRMED_ADDITIONAL_NEAR_ZERO" }
        val deflatedLobpcgBorderline =
            deflatedLobpcgFullHChecks.count { it.status == "BORDERLINE_ADDITIONAL_CANDIDATE" }

        // Lock the original nine plus the nine independently verified
        // complementary candidates, then search the remaining space again.
        val cumulativeLocked = ArrayList<DoubleArray>(2 * (K + 1)).apply {
            addAll(locked.toList())
            addAll(deflatedLobpcg.vectors.toList())
        }.toTypedArray()
        val cumulativeGram = Array(cumulativeLocked.size) { i ->
            DoubleArray(cumulativeLocked.size) { j -> dot(cumulativeLocked[i], cumulativeLocked[j]) }
        }
        var cumulativeGramMaxOffDiagonal = 0.0
        var cumulativeGramMaxDiagonalError = 0.0
        for (i in cumulativeLocked.indices) for (j in cumulativeLocked.indices) {
            if (i == j) cumulativeGramMaxDiagonalError =
                max(cumulativeGramMaxDiagonalError, abs(cumulativeGram[i][j] - 1.0))
            else cumulativeGramMaxOffDiagonal =
                max(cumulativeGramMaxOffDiagonal, abs(cumulativeGram[i][j]))
        }
        val cumulativeH = Array(cumulativeLocked.size) { model.normal(cumulativeLocked[it]) }
        var cumulativeSubspaceResidualSquared = 0.0
        for (column in cumulativeLocked.indices) {
            val residual = cumulativeH[column].copyOf()
            for (row in cumulativeLocked.indices) {
                axpy(residual, -dot(cumulativeLocked[row], cumulativeH[column]), cumulativeLocked[row])
            }
            val residualNorm = norm(residual)
            cumulativeSubspaceResidualSquared += residualNorm * residualNorm
        }
        val cumulativeSubspaceResidual = sqrt(cumulativeSubspaceResidualSquared)

        val secondDeflatedLobpcg = blockLobpcgWeakSubspace(
            model = model,
            fields = fields,
            lambdaMaxEstimate = lambdaMaxEstimate,
            lockedVectors = cumulativeLocked,
            seedSalt = 9701
        )
        val secondDeflatedLeakage = secondDeflatedLobpcg.vectors.maxOf { vector ->
            cumulativeLocked.maxOf { lockedVector -> abs(dot(vector, lockedVector)) }
        }
        val secondComplementGram = Array(K + 1) { i ->
            DoubleArray(K + 1) { j ->
                dot(secondDeflatedLobpcg.vectors[i], secondDeflatedLobpcg.vectors[j])
            }
        }
        var secondGramMaxOffDiagonal = 0.0
        var secondGramMaxDiagonalError = 0.0
        for (i in 0..K) for (j in 0..K) {
            if (i == j) secondGramMaxDiagonalError =
                max(secondGramMaxDiagonalError, abs(secondComplementGram[i][j] - 1.0))
            else secondGramMaxOffDiagonal =
                max(secondGramMaxOffDiagonal, abs(secondComplementGram[i][j]))
        }
        val secondDeflatedFullHChecks = secondDeflatedLobpcg.vectors.map { vector ->
            val fullNormal = model.normal(vector)
            val fullEigenvalue = dot(vector, fullNormal)
            val fullResidual = norm(DoubleArray(N) { i ->
                fullNormal[i] - fullEigenvalue * vector[i]
            })
            val fullScaledResidual = fullResidual / max(1e-30, lambdaMaxEstimate)
            val fullLower = fullEigenvalue - fullResidual
            val fullUpper = fullEigenvalue + fullResidual
            val status = when {
                fullUpper <= threshold &&
                    fullResidual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                    fullScaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                    "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                fullLower <= threshold && fullScaledResidual <= 1e-6 ->
                    "BORDERLINE_ADDITIONAL_CANDIDATE"
                else -> "ABOVE_NEAR_ZERO_ENVELOPE"
            }
            DeflatedCandidate(
                fullEigenvalue, fullResidual, fullScaledResidual,
                norm(projectOut(vector, cumulativeLocked)) / max(1e-30, norm(vector)), status
            )
        }
        val secondDeflatedConfirmed =
            secondDeflatedFullHChecks.count { it.status == "CONFIRMED_ADDITIONAL_NEAR_ZERO" }
        val secondDeflatedBorderline =
            secondDeflatedFullHChecks.count { it.status == "BORDERLINE_ADDITIONAL_CANDIDATE" }

        // Extend the verified basis to 27 vectors and look for the next block.
        val thirdCumulativeLocked = ArrayList<DoubleArray>(3 * (K + 1)).apply {
            addAll(cumulativeLocked.toList())
            addAll(secondDeflatedLobpcg.vectors.toList())
        }.toTypedArray()
        val thirdCumulativeGram = Array(thirdCumulativeLocked.size) { i ->
            DoubleArray(thirdCumulativeLocked.size) { j ->
                dot(thirdCumulativeLocked[i], thirdCumulativeLocked[j])
            }
        }
        var thirdCumulativeGramMaxOffDiagonal = 0.0
        var thirdCumulativeGramMaxDiagonalError = 0.0
        for (i in thirdCumulativeLocked.indices) for (j in thirdCumulativeLocked.indices) {
            if (i == j) thirdCumulativeGramMaxDiagonalError =
                max(thirdCumulativeGramMaxDiagonalError, abs(thirdCumulativeGram[i][j] - 1.0))
            else thirdCumulativeGramMaxOffDiagonal =
                max(thirdCumulativeGramMaxOffDiagonal, abs(thirdCumulativeGram[i][j]))
        }
        val thirdCumulativeH = Array(thirdCumulativeLocked.size) {
            model.normal(thirdCumulativeLocked[it])
        }
        var thirdCumulativeSubspaceResidualSquared = 0.0
        for (column in thirdCumulativeLocked.indices) {
            val residual = thirdCumulativeH[column].copyOf()
            for (row in thirdCumulativeLocked.indices) {
                axpy(residual, -dot(thirdCumulativeLocked[row], thirdCumulativeH[column]),
                    thirdCumulativeLocked[row])
            }
            val residualNorm = norm(residual)
            thirdCumulativeSubspaceResidualSquared += residualNorm * residualNorm
        }
        val thirdCumulativeSubspaceResidual = sqrt(thirdCumulativeSubspaceResidualSquared)

        val thirdDeflatedLobpcg = blockLobpcgWeakSubspace(
            model = model,
            fields = fields,
            lambdaMaxEstimate = lambdaMaxEstimate,
            lockedVectors = thirdCumulativeLocked,
            seedSalt = 9702
        )
        val thirdDeflatedLeakage = thirdDeflatedLobpcg.vectors.maxOf { vector ->
            thirdCumulativeLocked.maxOf { lockedVector -> abs(dot(vector, lockedVector)) }
        }
        val thirdComplementGram = Array(K + 1) { i ->
            DoubleArray(K + 1) { j ->
                dot(thirdDeflatedLobpcg.vectors[i], thirdDeflatedLobpcg.vectors[j])
            }
        }
        var thirdGramMaxOffDiagonal = 0.0
        var thirdGramMaxDiagonalError = 0.0
        for (i in 0..K) for (j in 0..K) {
            if (i == j) thirdGramMaxDiagonalError =
                max(thirdGramMaxDiagonalError, abs(thirdComplementGram[i][j] - 1.0))
            else thirdGramMaxOffDiagonal =
                max(thirdGramMaxOffDiagonal, abs(thirdComplementGram[i][j]))
        }
        val thirdDeflatedFullHChecks = thirdDeflatedLobpcg.vectors.map { vector ->
            val fullNormal = model.normal(vector)
            val fullEigenvalue = dot(vector, fullNormal)
            val fullResidual = norm(DoubleArray(N) { i ->
                fullNormal[i] - fullEigenvalue * vector[i]
            })
            val fullScaledResidual = fullResidual / max(1e-30, lambdaMaxEstimate)
            val fullLower = fullEigenvalue - fullResidual
            val fullUpper = fullEigenvalue + fullResidual
            val status = when {
                fullUpper <= threshold &&
                    fullResidual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                    fullScaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                    "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                fullLower <= threshold && fullScaledResidual <= 1e-6 ->
                    "BORDERLINE_ADDITIONAL_CANDIDATE"
                else -> "ABOVE_NEAR_ZERO_ENVELOPE"
            }
            DeflatedCandidate(
                fullEigenvalue, fullResidual, fullScaledResidual,
                norm(projectOut(vector, thirdCumulativeLocked)) / max(1e-30, norm(vector)),
                status
            )
        }
        val thirdDeflatedConfirmed =
            thirdDeflatedFullHChecks.count { it.status == "CONFIRMED_ADDITIONAL_NEAR_ZERO" }
        val thirdDeflatedBorderline =
            thirdDeflatedFullHChecks.count { it.status == "BORDERLINE_ADDITIONAL_CANDIDATE" }

        // Extend the verified basis to 36 and search for the first modes above it.
        val fourthCumulativeLocked = ArrayList<DoubleArray>(4 * (K + 1)).apply {
            addAll(thirdCumulativeLocked.toList())
            addAll(thirdDeflatedLobpcg.vectors.toList())
        }.toTypedArray()
        val fourthCumulativeGram = Array(fourthCumulativeLocked.size) { i ->
            DoubleArray(fourthCumulativeLocked.size) { j ->
                dot(fourthCumulativeLocked[i], fourthCumulativeLocked[j])
            }
        }
        var fourthCumulativeGramMaxOffDiagonal = 0.0
        var fourthCumulativeGramMaxDiagonalError = 0.0
        for (i in fourthCumulativeLocked.indices) for (j in fourthCumulativeLocked.indices) {
            if (i == j) fourthCumulativeGramMaxDiagonalError =
                max(fourthCumulativeGramMaxDiagonalError, abs(fourthCumulativeGram[i][j] - 1.0))
            else fourthCumulativeGramMaxOffDiagonal =
                max(fourthCumulativeGramMaxOffDiagonal, abs(fourthCumulativeGram[i][j]))
        }
        val fourthCumulativeH = Array(fourthCumulativeLocked.size) {
            model.normal(fourthCumulativeLocked[it])
        }
        var fourthCumulativeSubspaceResidualSquared = 0.0
        for (column in fourthCumulativeLocked.indices) {
            val residual = fourthCumulativeH[column].copyOf()
            for (row in fourthCumulativeLocked.indices) {
                axpy(residual, -dot(fourthCumulativeLocked[row], fourthCumulativeH[column]),
                    fourthCumulativeLocked[row])
            }
            val residualNorm = norm(residual)
            fourthCumulativeSubspaceResidualSquared += residualNorm * residualNorm
        }
        val fourthCumulativeSubspaceResidual = sqrt(fourthCumulativeSubspaceResidualSquared)

        val fourthDeflatedLobpcg = blockLobpcgWeakSubspace(
            model = model,
            fields = fields,
            lambdaMaxEstimate = lambdaMaxEstimate,
            lockedVectors = fourthCumulativeLocked,
            seedSalt = 9703
        )
        val fourthDeflatedLeakage = fourthDeflatedLobpcg.vectors.maxOf { vector ->
            fourthCumulativeLocked.maxOf { lockedVector -> abs(dot(vector, lockedVector)) }
        }
        val fourthComplementGram = Array(K + 1) { i ->
            DoubleArray(K + 1) { j ->
                dot(fourthDeflatedLobpcg.vectors[i], fourthDeflatedLobpcg.vectors[j])
            }
        }
        var fourthGramMaxOffDiagonal = 0.0
        var fourthGramMaxDiagonalError = 0.0
        for (i in 0..K) for (j in 0..K) {
            if (i == j) fourthGramMaxDiagonalError =
                max(fourthGramMaxDiagonalError, abs(fourthComplementGram[i][j] - 1.0))
            else fourthGramMaxOffDiagonal =
                max(fourthGramMaxOffDiagonal, abs(fourthComplementGram[i][j]))
        }
        val fourthDeflatedFullHChecks = fourthDeflatedLobpcg.vectors.map { vector ->
            val fullNormal = model.normal(vector)
            val fullEigenvalue = dot(vector, fullNormal)
            val fullResidual = norm(DoubleArray(N) { i ->
                fullNormal[i] - fullEigenvalue * vector[i]
            })
            val fullScaledResidual = fullResidual / max(1e-30, lambdaMaxEstimate)
            val fullLower = fullEigenvalue - fullResidual
            val fullUpper = fullEigenvalue + fullResidual
            val status = when {
                fullUpper <= threshold &&
                    fullResidual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                    fullScaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                    "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                fullLower <= threshold && fullScaledResidual <= 1e-6 ->
                    "BORDERLINE_ADDITIONAL_CANDIDATE"
                else -> "ABOVE_NEAR_ZERO_ENVELOPE"
            }
            DeflatedCandidate(
                fullEigenvalue, fullResidual, fullScaledResidual,
                norm(projectOut(vector, fourthCumulativeLocked)) / max(1e-30, norm(vector)),
                status
            )
        }
        val fourthDeflatedConfirmed =
            fourthDeflatedFullHChecks.count { it.status == "CONFIRMED_ADDITIONAL_NEAR_ZERO" }
        val fourthDeflatedBorderline =
            fourthDeflatedFullHChecks.count { it.status == "BORDERLINE_ADDITIONAL_CANDIDATE" }

        // Lock all 45 independently checked directions and inspect the next block.
        val fifthCumulativeLocked = ArrayList<DoubleArray>(5 * (K + 1)).apply {
            addAll(fourthCumulativeLocked.toList())
            addAll(fourthDeflatedLobpcg.vectors.toList())
        }.toTypedArray()
        val fifthCumulativeGram = Array(fifthCumulativeLocked.size) { i ->
            DoubleArray(fifthCumulativeLocked.size) { j ->
                dot(fifthCumulativeLocked[i], fifthCumulativeLocked[j])
            }
        }
        var fifthCumulativeGramMaxOffDiagonal = 0.0
        var fifthCumulativeGramMaxDiagonalError = 0.0
        for (i in fifthCumulativeLocked.indices) for (j in fifthCumulativeLocked.indices) {
            if (i == j) fifthCumulativeGramMaxDiagonalError =
                max(fifthCumulativeGramMaxDiagonalError, abs(fifthCumulativeGram[i][j] - 1.0))
            else fifthCumulativeGramMaxOffDiagonal =
                max(fifthCumulativeGramMaxOffDiagonal, abs(fifthCumulativeGram[i][j]))
        }
        val fifthCumulativeH = Array(fifthCumulativeLocked.size) {
            model.normal(fifthCumulativeLocked[it])
        }
        var fifthCumulativeSubspaceResidualSquared = 0.0
        for (column in fifthCumulativeLocked.indices) {
            val residual = fifthCumulativeH[column].copyOf()
            for (row in fifthCumulativeLocked.indices) {
                axpy(residual, -dot(fifthCumulativeLocked[row], fifthCumulativeH[column]),
                    fifthCumulativeLocked[row])
            }
            val residualNorm = norm(residual)
            fifthCumulativeSubspaceResidualSquared += residualNorm * residualNorm
        }
        val fifthCumulativeSubspaceResidual = sqrt(fifthCumulativeSubspaceResidualSquared)

        val fifthDeflatedLobpcg = blockLobpcgWeakSubspace(
            model = model,
            fields = fields,
            lambdaMaxEstimate = lambdaMaxEstimate,
            lockedVectors = fifthCumulativeLocked,
            seedSalt = 9704
        )
        val fifthDeflatedLeakage = fifthDeflatedLobpcg.vectors.maxOf { vector ->
            fifthCumulativeLocked.maxOf { lockedVector -> abs(dot(vector, lockedVector)) }
        }
        val fifthComplementGram = Array(K + 1) { i ->
            DoubleArray(K + 1) { j ->
                dot(fifthDeflatedLobpcg.vectors[i], fifthDeflatedLobpcg.vectors[j])
            }
        }
        var fifthGramMaxOffDiagonal = 0.0
        var fifthGramMaxDiagonalError = 0.0
        for (i in 0..K) for (j in 0..K) {
            if (i == j) fifthGramMaxDiagonalError =
                max(fifthGramMaxDiagonalError, abs(fifthComplementGram[i][j] - 1.0))
            else fifthGramMaxOffDiagonal =
                max(fifthGramMaxOffDiagonal, abs(fifthComplementGram[i][j]))
        }
        val fifthDeflatedFullHChecks = fifthDeflatedLobpcg.vectors.map { vector ->
            val fullNormal = model.normal(vector)
            val fullEigenvalue = dot(vector, fullNormal)
            val fullResidual = norm(DoubleArray(N) { i ->
                fullNormal[i] - fullEigenvalue * vector[i]
            })
            val fullScaledResidual = fullResidual / max(1e-30, lambdaMaxEstimate)
            val fullLower = fullEigenvalue - fullResidual
            val fullUpper = fullEigenvalue + fullResidual
            val status = when {
                fullUpper <= threshold &&
                    fullResidual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                    fullScaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                    "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                fullLower <= threshold && fullScaledResidual <= 1e-6 ->
                    "BORDERLINE_ADDITIONAL_CANDIDATE"
                else -> "ABOVE_NEAR_ZERO_ENVELOPE"
            }
            DeflatedCandidate(
                fullEigenvalue, fullResidual, fullScaledResidual,
                norm(projectOut(vector, fifthCumulativeLocked)) / max(1e-30, norm(vector)),
                status
            )
        }
        val fifthDeflatedConfirmed =
            fifthDeflatedFullHChecks.count { it.status == "CONFIRMED_ADDITIONAL_NEAR_ZERO" }
        val fifthDeflatedBorderline =
            fifthDeflatedFullHChecks.count { it.status == "BORDERLINE_ADDITIONAL_CANDIDATE" }


        // Combine the 45-vector cumulative lock and the independently converged
        // ninth block. Verify the full 54-D basis together before relying on it.
        val combined54 = ArrayList<DoubleArray>(6 * (K + 1)).apply {
            addAll(fifthCumulativeLocked.toList())
            addAll(fifthDeflatedLobpcg.vectors.toList())
        }.toTypedArray()
        val combined54Gram = Array(combined54.size) { i ->
            DoubleArray(combined54.size) { j -> dot(combined54[i], combined54[j]) }
        }
        val combined54GramEigen = symmetricEigen(combined54Gram)
        var combined54GramMaxDiagonalError = 0.0
        var combined54GramMaxOffDiagonal = 0.0
        for (i in combined54.indices) for (j in combined54.indices) {
            if (i == j) combined54GramMaxDiagonalError =
                max(combined54GramMaxDiagonalError, abs(combined54Gram[i][j] - 1.0))
            else combined54GramMaxOffDiagonal =
                max(combined54GramMaxOffDiagonal, abs(combined54Gram[i][j]))
        }

        // Deterministic Rayleigh-Ritz compression T=Q^T H Q. The residual
        // H Q-Q T measures invariance of the entire combined space, including
        // cross-coupling between the five earlier locks and the final block.
        val combined54Normals = Array(combined54.size) { model.normal(combined54[it]) }
        val combined54Compression = Array(combined54.size) { row ->
            DoubleArray(combined54.size) { column ->
                0.5 * (
                    dot(combined54[row], combined54Normals[column]) +
                        dot(combined54[column], combined54Normals[row])
                    )
            }
        }
        val combined54CompressionEigen = symmetricEigen(combined54Compression)
        var combined54ResidualSquared = 0.0
        var combined54ResidualMaximumColumn = 0.0
        for (column in combined54.indices) {
            val residual = combined54Normals[column].copyOf()
            for (row in combined54.indices) {
                axpy(residual, -combined54Compression[row][column], combined54[row])
            }
            val residualNorm = norm(residual)
            combined54ResidualSquared += residualNorm * residualNorm
            combined54ResidualMaximumColumn = max(combined54ResidualMaximumColumn, residualNorm)
        }
        val combined54ResidualFrobenius = sqrt(combined54ResidualSquared)

        // Search the complete 54-D orthogonal complement. This is another
        // independent low-mode search, not a certificate of global nullity.
        val sixthDeflatedLobpcg = blockLobpcgWeakSubspace(
            model = model,
            fields = fields,
            lambdaMaxEstimate = lambdaMaxEstimate,
            lockedVectors = combined54,
            seedSalt = 9705
        )
        val sixthDeflatedLeakage = sixthDeflatedLobpcg.vectors.maxOf { vector ->
            combined54.maxOf { lockedVector -> abs(dot(vector, lockedVector)) }
        }
        val sixthComplementGram = Array(K + 1) { i ->
            DoubleArray(K + 1) { j ->
                dot(sixthDeflatedLobpcg.vectors[i], sixthDeflatedLobpcg.vectors[j])
            }
        }
        var sixthGramMaxOffDiagonal = 0.0
        var sixthGramMaxDiagonalError = 0.0
        for (i in 0..K) for (j in 0..K) {
            if (i == j) sixthGramMaxDiagonalError =
                max(sixthGramMaxDiagonalError, abs(sixthComplementGram[i][j] - 1.0))
            else sixthGramMaxOffDiagonal =
                max(sixthGramMaxOffDiagonal, abs(sixthComplementGram[i][j]))
        }
        val sixthDeflatedFullHChecks = sixthDeflatedLobpcg.vectors.map { vector ->
            val fullNormal = model.normal(vector)
            val fullEigenvalue = dot(vector, fullNormal)
            val fullResidual = norm(DoubleArray(N) { i ->
                fullNormal[i] - fullEigenvalue * vector[i]
            })
            val fullScaledResidual = fullResidual / max(1e-30, lambdaMaxEstimate)
            val fullLower = fullEigenvalue - fullResidual
            val fullUpper = fullEigenvalue + fullResidual
            val status = when {
                fullUpper <= threshold &&
                    fullResidual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                    fullScaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                    "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                fullLower <= threshold && fullScaledResidual <= 1e-6 ->
                    "BORDERLINE_ADDITIONAL_CANDIDATE"
                else -> "ABOVE_NEAR_ZERO_ENVELOPE"
            }
            DeflatedCandidate(
                fullEigenvalue, fullResidual, fullScaledResidual,
                norm(projectOut(vector, combined54)) / max(1e-30, norm(vector)), status
            )
        }
        val sixthDeflatedConfirmed =
            sixthDeflatedFullHChecks.count { it.status == "CONFIRMED_ADDITIONAL_NEAR_ZERO" }
        val sixthDeflatedBorderline =
            sixthDeflatedFullHChecks.count { it.status == "BORDERLINE_ADDITIONAL_CANDIDATE" }
        val combined54Check = Combined54Check(
            basisCount = combined54.size,
            gramMaximumDiagonalError = combined54GramMaxDiagonalError,
            gramMaximumOffDiagonal = combined54GramMaxOffDiagonal,
            gramMinimumEigenvalue = combined54GramEigen.values.minOrNull() ?: Double.NaN,
            gramMaximumEigenvalue = combined54GramEigen.values.maxOrNull() ?: Double.NaN,
            compressionEigenvalues = combined54CompressionEigen.values,
            residualFrobenius = combined54ResidualFrobenius,
            residualMaximumColumnNorm = combined54ResidualMaximumColumn,
            residualRelativeToOperatorScale =
                combined54ResidualFrobenius / max(1e-30, lambdaMaxEstimate),
            nextComplement = sixthDeflatedLobpcg,
            nextComplementLambdaMax = lambdaMaxEstimate,
            nextComplementMaximumLockedLeakage = sixthDeflatedLeakage,
            nextComplementGramMaximumOffDiagonal = sixthGramMaxOffDiagonal,
            nextComplementGramMaximumDiagonalError = sixthGramMaxDiagonalError,
            nextComplementFullHChecks = sixthDeflatedFullHChecks,
            nextComplementConfirmedCount = sixthDeflatedConfirmed,
            nextComplementBorderlineCount = sixthDeflatedBorderline
        )

        val fourthDeflatedOperator: (DoubleArray) -> DoubleArray = { input ->
            val projectedInput = projectOut(input, fourthCumulativeLocked)
            projectOut(model.normal(projectedInput), fourthCumulativeLocked)
        }
        val fourthSlqProbeCount = 12
        val fourthSlqLanczosSteps = 160
        val fourthSlqProbeNodes = ArrayList<List<Node>>(fourthSlqProbeCount)
        var fourthSlqMaximumBasisLeakage = 0.0
        for (probeIndex in 0 until fourthSlqProbeCount) {
            val random = Random(SEED + 10100 + probeIndex)
            val raw = DoubleArray(N) { if (random.nextBoolean()) 1.0 else -1.0 }
            val start = projectOut(raw, fourthCumulativeLocked)
            check(norm(start) > 1e-12) { "Fourth-stage deflated SLQ probe collapsed" }
            val run = lanczos(fourthDeflatedOperator, start, fourthSlqLanczosSteps)
            fourthSlqProbeNodes += nodes(run, dot(start, start))
            for (basisVector in run.basis) for (lockedVector in fourthCumulativeLocked) {
                fourthSlqMaximumBasisLeakage =
                    max(fourthSlqMaximumBasisLeakage, abs(dot(basisVector, lockedVector)))
            }
        }
        val fourthSlqLines = RANK_FACTORS.map { factor ->
            val currentThreshold = lambdaMaxEstimate * factor
            val estimates = fourthSlqProbeNodes.map { probe ->
                probe.filter { it.value <= currentThreshold }.sumOf { it.weight }
            }
            val mean = estimates.average()
            val variance = estimates.sumOf { (it - mean) * (it - mean) } /
                max(1, estimates.size - 1).toDouble()
            val confidence = 2.201 * sqrt(variance / estimates.size)
            val straddling = fourthSlqProbeNodes.sumOf { probe ->
                probe.count { it.value - it.residual <= currentThreshold &&
                    it.value + it.residual >= currentThreshold }
            }
            DeflatedThresholdLine(
                factor, currentThreshold, mean, confidence, straddling,
                if (straddling > 0) "UNRESOLVED" else "STOCHASTIC_ESTIMATE_ONLY"
            )
        }

        val thirdDeflatedOperator: (DoubleArray) -> DoubleArray = { input ->
            val projectedInput = projectOut(input, thirdCumulativeLocked)
            projectOut(model.normal(projectedInput), thirdCumulativeLocked)
        }
        val thirdSlqProbeCount = 12
        val thirdSlqLanczosSteps = 160
        val thirdSlqProbeNodes = ArrayList<List<Node>>(thirdSlqProbeCount)
        var thirdSlqMaximumBasisLeakage = 0.0
        for (probeIndex in 0 until thirdSlqProbeCount) {
            val random = Random(SEED + 10000 + probeIndex)
            val raw = DoubleArray(N) { if (random.nextBoolean()) 1.0 else -1.0 }
            val start = projectOut(raw, thirdCumulativeLocked)
            check(norm(start) > 1e-12) { "Third-stage deflated SLQ probe collapsed" }
            val run = lanczos(thirdDeflatedOperator, start, thirdSlqLanczosSteps)
            thirdSlqProbeNodes += nodes(run, dot(start, start))
            for (basisVector in run.basis) for (lockedVector in thirdCumulativeLocked) {
                thirdSlqMaximumBasisLeakage =
                    max(thirdSlqMaximumBasisLeakage, abs(dot(basisVector, lockedVector)))
            }
        }
        val thirdSlqLines = RANK_FACTORS.map { factor ->
            val currentThreshold = lambdaMaxEstimate * factor
            val estimates = thirdSlqProbeNodes.map { probe ->
                probe.filter { it.value <= currentThreshold }.sumOf { it.weight }
            }
            val mean = estimates.average()
            val variance = estimates.sumOf { (it - mean) * (it - mean) } /
                max(1, estimates.size - 1).toDouble()
            val confidence = 2.201 * sqrt(variance / estimates.size)
            val straddling = thirdSlqProbeNodes.sumOf { probe ->
                probe.count { it.value - it.residual <= currentThreshold &&
                    it.value + it.residual >= currentThreshold }
            }
            DeflatedThresholdLine(
                factor, currentThreshold, mean, confidence, straddling,
                if (straddling > 0) "UNRESOLVED" else "STOCHASTIC_ESTIMATE_ONLY"
            )
        }

        val secondDeflatedOperator: (DoubleArray) -> DoubleArray = { input ->
            val projectedInput = projectOut(input, cumulativeLocked)
            projectOut(model.normal(projectedInput), cumulativeLocked)
        }
        val secondSlqProbeCount = 12
        val secondSlqLanczosSteps = 128
        val secondSlqProbeNodes = ArrayList<List<Node>>(secondSlqProbeCount)
        var secondSlqMaximumBasisLeakage = 0.0
        for (probeIndex in 0 until secondSlqProbeCount) {
            val random = Random(SEED + 9900 + probeIndex)
            val raw = DoubleArray(N) { if (random.nextBoolean()) 1.0 else -1.0 }
            val start = projectOut(raw, cumulativeLocked)
            check(norm(start) > 1e-12) { "Second-stage deflated SLQ probe collapsed" }
            val run = lanczos(secondDeflatedOperator, start, secondSlqLanczosSteps)
            secondSlqProbeNodes += nodes(run, dot(start, start))
            for (basisVector in run.basis) for (lockedVector in cumulativeLocked) {
                secondSlqMaximumBasisLeakage =
                    max(secondSlqMaximumBasisLeakage, abs(dot(basisVector, lockedVector)))
            }
        }
        val secondSlqLines = RANK_FACTORS.map { factor ->
            val currentThreshold = lambdaMaxEstimate * factor
            val estimates = secondSlqProbeNodes.map { probe ->
                probe.filter { it.value <= currentThreshold }.sumOf { it.weight }
            }
            val mean = estimates.average()
            val variance = estimates.sumOf { (it - mean) * (it - mean) } /
                max(1, estimates.size - 1).toDouble()
            val confidence = 2.201 * sqrt(variance / estimates.size)
            val straddling = secondSlqProbeNodes.sumOf { probe ->
                probe.count { it.value - it.residual <= currentThreshold &&
                    it.value + it.residual >= currentThreshold }
            }
            DeflatedThresholdLine(
                factor, currentThreshold, mean, confidence, straddling,
                if (straddling > 0) "UNRESOLVED" else "STOCHASTIC_ESTIMATE_ONLY"
            )
        }

        val probeCount = 8
        val lanczosSteps = 96
        val acceptedVectors = ArrayList<DoubleArray>()
        val additional = ArrayList<DeflatedCandidate>()
        val probeNodes = ArrayList<List<Node>>(probeCount)
        var maximumBasisLeakage = 0.0

        for (probeIndex in 0 until probeCount) {
            val random = Random(SEED + 9800 + probeIndex)
            val raw = DoubleArray(N) { if (random.nextBoolean()) 1.0 else -1.0 }
            val start = projectOut(raw, locked)
            val startNorm = norm(start)
            check(startNorm > 1e-12 && startNorm.isFinite()) {
                "Deflated Lanczos probe collapsed after projection"
            }
            val run = lanczos(deflatedOperator, start, lanczosSteps)
            probeNodes += nodes(run, dot(start, start))

            for (basisVector in run.basis) {
                for (lockedVector in locked) {
                    maximumBasisLeakage = max(maximumBasisLeakage, abs(dot(basisVector, lockedVector)))
                }
            }

            val projectedEigen = tridiagonalEigen(run.diagonal, run.off)
            val candidateLimit = minOf(16, projectedEigen.values.size)
            for (ritzIndex in 0 until candidateLimit) {
                if (acceptedVectors.size >= 24) break
                val rawRitz = DoubleArray(N)
                for (basisIndex in run.basis.indices) {
                    axpy(rawRitz, projectedEigen.vectors[basisIndex][ritzIndex], run.basis[basisIndex])
                }
                val projectedRitz = projectOut(rawRitz, locked)
                val originalNorm = norm(projectedRitz)
                if (!originalNorm.isFinite() || originalNorm <= 1e-12) continue

                val independent = projectedRitz.copyOf()
                repeat(2) {
                    for (accepted in acceptedVectors) {
                        axpy(independent, -dot(accepted, independent), accepted)
                    }
                }
                val independentNorm = norm(independent)
                val independenceFraction = independentNorm / originalNorm
                if (!independenceFraction.isFinite() || independenceFraction <= 1e-3) continue

                val vector = scale(independent, 1.0 / independentNorm)
                val normal = model.normal(vector)
                val eigenvalue = dot(vector, normal)
                val residual = norm(DoubleArray(N) { i -> normal[i] - eigenvalue * vector[i] })
                val scaledResidual = residual / max(1e-30, lambdaMaxEstimate)
                if (!eigenvalue.isFinite() || !residual.isFinite() || scaledResidual > 1e-4) continue

                val lower = eigenvalue - residual
                val upper = eigenvalue + residual
                val status = when {
                    upper <= threshold &&
                        residual <= EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE &&
                        scaledResidual <= EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE ->
                        "CONFIRMED_ADDITIONAL_NEAR_ZERO"
                    lower <= threshold && scaledResidual <= 1e-6 ->
                        "BORDERLINE_ADDITIONAL_CANDIDATE"
                    else -> "ABOVE_NEAR_ZERO_ENVELOPE"
                }
                acceptedVectors += vector
                additional += DeflatedCandidate(
                    eigenvalue, residual, scaledResidual, independenceFraction, status
                )
            }
        }

        // The candidate bracket uses the separate locked LOBPCG solve.
        // Deflated Lanczos remains an independent broad-spectrum cross-check.
        val candidateLower = lockedConfirmed + deflatedLobpcgConfirmed +
            secondDeflatedConfirmed + thirdDeflatedConfirmed + fourthDeflatedConfirmed +
            fifthDeflatedConfirmed + sixthDeflatedConfirmed
        val candidateUpper = candidateLower + lockedBorderline + deflatedLobpcgBorderline +
            secondDeflatedBorderline + thirdDeflatedBorderline + fourthDeflatedBorderline +
            fifthDeflatedBorderline + sixthDeflatedBorderline
        val minimumAdditionalIndex = deflatedLobpcg.values.indices.minByOrNull {
            deflatedLobpcg.values[it]
        }

        val slqLines = RANK_FACTORS.map { factor ->
            val currentThreshold = lambdaMaxEstimate * factor
            val estimates = probeNodes.map { probe ->
                probe.filter { it.value <= currentThreshold }.sumOf { it.weight }
            }
            val mean = estimates.average()
            val variance = estimates.sumOf { (it - mean) * (it - mean) } /
                max(1, estimates.size - 1).toDouble()
            val confidence = 2.365 * sqrt(variance / estimates.size)
            val straddling = probeNodes.sumOf { probe ->
                probe.count { it.value - it.residual <= currentThreshold &&
                    it.value + it.residual >= currentThreshold }
            }
            DeflatedThresholdLine(
                factor, currentThreshold, mean, confidence, straddling,
                if (straddling > 0) "UNRESOLVED" else "STOCHASTIC_ESTIMATE_ONLY"
            )
        }

        return DeflatedNullspace(
            lockedModeCount = locked.size,
            lockedConfirmedLowerBound = lockedConfirmed,
            additionalConfirmedCount = deflatedLobpcgConfirmed +
                secondDeflatedConfirmed + thirdDeflatedConfirmed + fourthDeflatedConfirmed +
                fifthDeflatedConfirmed,
            additionalBorderlineCount = lockedBorderline + deflatedLobpcgBorderline +
                secondDeflatedBorderline + thirdDeflatedBorderline + fourthDeflatedBorderline +
                fifthDeflatedBorderline,
            candidateCountLowerBound = candidateLower,
            observedCandidateCountUpperBound = candidateUpper,
            globalNullityUpperBoundCertified = false,
            k8BoundaryInsideLockedNearZeroCluster = k8BoundaryInsideCluster,
            structuralRankCheck = structuralCheck,
            maxLockedDiagonalError = maxDiagonalError,
            maxLockedOffDiagonal = maxOffDiagonal,
            lockedGramMinimumEigenvalue = gramEigen.values.minOrNull() ?: Double.NaN,
            lockedGramMaximumEigenvalue = gramEigen.values.maxOrNull() ?: Double.NaN,
            lockedSubspaceResidualFrobenius = lockedSubspaceResidual,
            projectionIdempotenceRelativeError = projectionIdempotenceError,
            projectedSymmetryRelativeError = projectedSymmetryError,
            projectedPsdRayleigh = projectedPsdRayleigh,
            maxDeflatedBasisLeakage = maximumBasisLeakage,
            minimumAdditionalRitzValue = minimumAdditionalIndex?.let { deflatedLobpcg.values[it] }
                ?: deflatedLobpcg.values[0],
            minimumAdditionalRitzResidual = minimumAdditionalIndex?.let { deflatedLobpcg.residuals[it] }
                ?: deflatedLobpcg.residuals[0],
            deflatedLanczosProbes = probeCount,
            deflatedLanczosSteps = lanczosSteps,
            deflatedLobpcg = deflatedLobpcg,
            deflatedLobpcgLambdaMax = lambdaMaxEstimate,
            deflatedLobpcgConfirmedCount = deflatedLobpcgConfirmed,
            deflatedLobpcgBorderlineCount = deflatedLobpcgBorderline,
            deflatedLobpcgMaximumLockedLeakage = deflatedLobpcgLeakage,
            deflatedComplementGramMaximumOffDiagonal = complementGramMaxOffDiagonal,
            deflatedComplementGramMaximumDiagonalError = complementGramMaxDiagonalError,
            deflatedLobpcgFullHChecks = deflatedLobpcgFullHChecks,
            cumulativeLockedModeCount = cumulativeLocked.size,
            cumulativeLockedGramMaximumOffDiagonal = cumulativeGramMaxOffDiagonal,
            cumulativeLockedGramMaximumDiagonalError = cumulativeGramMaxDiagonalError,
            cumulativeLockedSubspaceResidualFrobenius = cumulativeSubspaceResidual,
            secondDeflatedLobpcg = secondDeflatedLobpcg,
            secondDeflatedLobpcgLambdaMax = lambdaMaxEstimate,
            secondDeflatedLobpcgConfirmedCount = secondDeflatedConfirmed,
            secondDeflatedLobpcgBorderlineCount = secondDeflatedBorderline,
            secondDeflatedLobpcgMaximumLockedLeakage = secondDeflatedLeakage,
            secondComplementGramMaximumOffDiagonal = secondGramMaxOffDiagonal,
            secondComplementGramMaximumDiagonalError = secondGramMaxDiagonalError,
            secondDeflatedLobpcgFullHChecks = secondDeflatedFullHChecks,
            secondDeflatedSlqProbes = secondSlqProbeCount,
            secondDeflatedSlqSteps = secondSlqLanczosSteps,
            secondDeflatedSlqMaximumLockedLeakage = secondSlqMaximumBasisLeakage,
            secondDeflatedSlqThresholds = secondSlqLines,
            thirdCumulativeLockedModeCount = thirdCumulativeLocked.size,
            thirdCumulativeLockedGramMaximumOffDiagonal = thirdCumulativeGramMaxOffDiagonal,
            thirdCumulativeLockedGramMaximumDiagonalError = thirdCumulativeGramMaxDiagonalError,
            thirdCumulativeLockedSubspaceResidualFrobenius = thirdCumulativeSubspaceResidual,
            thirdDeflatedLobpcg = thirdDeflatedLobpcg,
            thirdDeflatedLobpcgLambdaMax = lambdaMaxEstimate,
            thirdDeflatedLobpcgConfirmedCount = thirdDeflatedConfirmed,
            thirdDeflatedLobpcgBorderlineCount = thirdDeflatedBorderline,
            thirdDeflatedLobpcgMaximumLockedLeakage = thirdDeflatedLeakage,
            thirdComplementGramMaximumOffDiagonal = thirdGramMaxOffDiagonal,
            thirdComplementGramMaximumDiagonalError = thirdGramMaxDiagonalError,
            thirdDeflatedLobpcgFullHChecks = thirdDeflatedFullHChecks,
            fourthCumulativeLockedModeCount = fourthCumulativeLocked.size,
            fourthCumulativeLockedGramMaximumOffDiagonal = fourthCumulativeGramMaxOffDiagonal,
            fourthCumulativeLockedGramMaximumDiagonalError = fourthCumulativeGramMaxDiagonalError,
            fourthCumulativeLockedSubspaceResidualFrobenius = fourthCumulativeSubspaceResidual,
            fourthDeflatedLobpcg = fourthDeflatedLobpcg,
            fourthDeflatedLobpcgLambdaMax = lambdaMaxEstimate,
            fourthDeflatedLobpcgConfirmedCount = fourthDeflatedConfirmed,
            fourthDeflatedLobpcgBorderlineCount = fourthDeflatedBorderline,
            fourthDeflatedLobpcgMaximumLockedLeakage = fourthDeflatedLeakage,
            fourthComplementGramMaximumOffDiagonal = fourthGramMaxOffDiagonal,
            fourthComplementGramMaximumDiagonalError = fourthGramMaxDiagonalError,
            fourthDeflatedLobpcgFullHChecks = fourthDeflatedFullHChecks,
            fifthCumulativeLockedModeCount = fifthCumulativeLocked.size,
            fifthCumulativeLockedGramMaximumOffDiagonal = fifthCumulativeGramMaxOffDiagonal,
            fifthCumulativeLockedGramMaximumDiagonalError = fifthCumulativeGramMaxDiagonalError,
            fifthCumulativeLockedSubspaceResidualFrobenius = fifthCumulativeSubspaceResidual,
            fifthDeflatedLobpcg = fifthDeflatedLobpcg,
            fifthDeflatedLobpcgLambdaMax = lambdaMaxEstimate,
            fifthDeflatedLobpcgConfirmedCount = fifthDeflatedConfirmed,
            fifthDeflatedLobpcgBorderlineCount = fifthDeflatedBorderline,
            fifthDeflatedLobpcgMaximumLockedLeakage = fifthDeflatedLeakage,
            fifthComplementGramMaximumOffDiagonal = fifthGramMaxOffDiagonal,
            fifthComplementGramMaximumDiagonalError = fifthGramMaxDiagonalError,
            fifthDeflatedLobpcgFullHChecks = fifthDeflatedFullHChecks,
            combined54Check = combined54Check,
            fourthDeflatedSlqProbes = fourthSlqProbeCount,
            fourthDeflatedSlqSteps = fourthSlqLanczosSteps,
            fourthDeflatedSlqMaximumLockedLeakage = fourthSlqMaximumBasisLeakage,
            fourthDeflatedSlqThresholds = fourthSlqLines,
            thirdDeflatedSlqProbes = thirdSlqProbeCount,
            thirdDeflatedSlqSteps = thirdSlqLanczosSteps,
            thirdDeflatedSlqMaximumLockedLeakage = thirdSlqMaximumBasisLeakage,
            thirdDeflatedSlqThresholds = thirdSlqLines,
            additionalCandidates = additional,
            slqThresholds = slqLines
        )
    }

    private data class Angles(val left: String,val right: String,val degrees: DoubleArray)
    private fun principalAngles(a:Array<DoubleArray>,b:Array<DoubleArray>,left:String,right:String):Angles {
        val cross=Array(K){i->DoubleArray(K){j->dot(a[i],b[j])}}
        val gram=Array(K){i->DoubleArray(K){j->(0 until K).sumOf{r->cross[r][i]*cross[r][j]}}}
        val eigen=symmetricEigen(gram).values
        val cosines=eigen.map{sqrt(it.coerceIn(0.0,1.0))}.sortedDescending()
        return Angles(left,right,DoubleArray(K){acos(cosines[it])*180.0/Math.PI})
    }

    private fun jnum(x:Double)=if(x.isFinite())java.lang.Double.toString(x) else "null"
    private fun jstr(s:String)="\""+s+"\""
    private fun jarr(values:Iterable<Double>)=values.joinToString(prefix="[",postfix="]"){jnum(it)}
    private fun jnullablearr(values: Iterable<Double?>) =
        values.joinToString(prefix = "[", postfix = "]") { it?.let { value -> jnum(value) } ?: "null" }
    private fun jweak(w:Weak,lambdaMax:Double):String {
        val modes=(0..K).joinToString(prefix="[",postfix="]"){i->
            val nearZero = abs(w.values[i]) <= lambdaMax * EIGEN_NEAR_ZERO_RELATIVE_OPERATOR_THRESHOLD
            val eigenvalueStatus = if (nearZero) "NEAR_ZERO_WITHIN_OPERATOR_SCALE_RESIDUAL"
                else "NONZERO_EIGENVALUE_RELATIVE_RESIDUAL_TESTED"
            "{\"index\":${i+1},\"eigenvalue\":${jnum(w.values[i])},"+
                "\"absoluteRitzResidual\":${jnum(w.residuals[i])},"+
                "\"relativeToEigenvalue\":${jnum(w.relativeResiduals[i])},"+
                "\"relativeToOperatorScale\":${jnum(w.operatorScaledResiduals[i])},"+
                "\"eigenvalueStatus\":${jstr(eigenvalueStatus)}}"
        }
        val classifications=RANK_FACTORS.joinToString(prefix="[",postfix="]"){factor->
            val threshold=lambdaMax*factor
            val pairs=(0..K).joinToString(prefix="[",postfix="]"){i->
                val lower=w.values[i]-w.residuals[i]
                val upper=w.values[i]+w.residuals[i]
                val status=when {
                    upper<threshold -> "BELOW_THRESHOLD"
                    lower>threshold -> "ABOVE_THRESHOLD"
                    else -> "UNRESOLVED"
                }
                "{\"index\":${i+1},\"status\":${jstr(status)},\"lowerResidualBound\":${jnum(lower)},\"upperResidualBound\":${jnum(upper)}}"
            }
            "{\"factor\":${jnum(factor)},\"threshold\":${jnum(threshold)},\"perRitzPairRelations\":$pairs}"
        }
        return "{\"algorithm\":\"BLOCK_LOBPCG_WITH_TILE_BLOCK_JACOBI\",\"predeclaredK\":$K,"+
            "\"reportedRitzPairs\":${K+1},\"blockSize\":${w.blockSize},\"preconditionerTileSize\":${w.tileSize},"+
            "\"preconditionerShift\":${jnum(w.preconditionerShift)},\"iterations\":${w.iterations},"+
            "\"termination\":${jstr(w.termination)},\"ritzResidualCriteriaMetKPlusOne\":${w.ritzResidualCriteriaMetKPlusOne},"+
            "\"nonzeroEigenvalueRelativeResidualsMetKPlusOne\":${w.nonzeroEigenvalueRelativeResidualsMetKPlusOne},"+
            "\"nearZeroRitzPairCount\":${w.nearZeroRitzPairCount},"+
            "\"targetKSubspaceResidualFrobenius\":${jnum(w.targetSubspaceResidualFrobenius)},"+
            "\"targetKSubspaceGapLowerBound\":${jnum(w.targetSubspaceGapLowerBound)},"+
            "\"targetKSubspaceResidualToGapRatio\":${jnum(w.targetSubspaceResidualToGapRatio)},"+
            "\"targetKSubspaceSeparatedByResidualIntervals\":${w.targetSubspaceSeparated},"+
            "\"rowStencilParityMaximumError\":${jnum(w.rowParityMaximumError)},\"lowestRitzPairs\":$modes,"+
            "\"gapBelowLambdaK\":${jnum(w.lowerGap)},\"gapAboveLambdaK\":${jnum(w.upperGap)},"+
            "\"thresholdRelationsForLowestRitzPairs\":$classifications}"
    }
    private fun jrank(lines:List<RankLine>)=lines.joinToString(prefix="[",postfix="]"){r->
        val intervals=r.unresolvedIntervals.joinToString(prefix="[",postfix="]"){x->
            """{"probe":${x.probeIndex},"ritzIndex":${x.ritzIndex},"lower":${jnum(x.lower)},"upper":${jnum(x.upper)}}"""
        }
        "{\"factor\":${jnum(r.factor)},\"threshold\":${jnum(r.threshold)},"+
            "\"estimatedEigenvaluesBelow\":${jnum(r.below)},\"countConfidence95HalfWidth\":${jnum(r.ci95)},"+
            "\"effectiveRankEstimate\":${jnum(r.effectiveRank)},\"coarseFineCountDelta\":${jnum(r.delta)},"+
            "\"straddlingRitzIntervalCount\":${r.straddling},\"unresolvedRitzIntervals\":${intervals},"+
            "\"unresolvedSpectralEnvelopeFromNearestRitz\":[${jnum(r.envelopeLow)},${jnum(r.envelopeHigh)}],"+
            "\"status\":${jstr(r.status)}}"
    }

private fun jgolubKahan(d: GolubKahanDiagnostic): String {
    val pairs = d.smallestRitzPairs.joinToString(prefix = "[", postfix = "]") { p ->
        """{"singularValueRitz":${jnum(p.singularValueRitz)},"leftResidualNorm":${jnum(p.leftResidualNorm)},"rightResidualNorm":${jnum(p.rightResidualNorm)},"relativeTwoSidedResidual":${jnum(p.relativeTwoSidedResidual)}}"""
    }
    return """{"rows":${d.rows},"columns":${d.columns},"steps":${d.steps},"startingSeed":${d.startingSeed},"method":"FULLY_REORTHOGONALIZED_GOLUB_KAHAN_ON_A_C","reorthogonalization":"two-pass modified Gram-Schmidt on left and right bases","maximumBasisOrthogonalityLeakage":${jnum(d.maximumBasisOrthogonalityLeakage)},"projectedCoreShape":[${d.steps + 1},${d.steps}],"projectedCoreOffBidiagonalRelativeFrobenius":${jnum(d.projectedCoreOffBidiagonalRelativeFrobenius)},"projectedCoreSvd":"one-sided Jacobi rotations directly on the rectangular projected core; A_C^T A_C is never formed","oneSidedJacobiSweeps":${d.oneSidedJacobiSweeps},"oneSidedJacobiConverged":${d.oneSidedJacobiConverged},"projectedSingularValueMaximum":${jnum(d.projectedSingularValueMaximum)},"smallestRitzPairs":$pairs,"weakestRitzPairsConverged":${d.weakestRitzPairsConverged},"relativeResidualTolerance":${d.relativeResidualTolerance},"interpretation":"These are 256-step projected singular-value Ritz estimates with direct two-sided residual checks. If weakestRitzPairsConverged is false, the truncated bidiagonalization has not resolved the smallest nonzero singular values; its smallest projected Ritz value is not a certified estimate or bound for sigma_min(A_C), and it does not change the exact rank certificate."}"""
}


    private fun jmatrix(matrix: Array<DoubleArray>): String =
        matrix.joinToString(prefix = "[", postfix = "]") { row -> jarr(row.asIterable()) }

    private fun jresidualColumnSpectrum(audit: ResidualColumnSpectrumAudit): String {
        val ranks = audit.rankSensitivityNumericalRanks?.joinToString(
            prefix = "[", postfix = "]"
        ) ?: "null"
        val sensitivity = if (audit.rankSensitivityNumericalRanks == null) {
            "null"
        } else {
            audit.rankSensitivityRelativeThresholds.indices.joinToString(
                prefix = "[", postfix = "]"
            ) { index ->
                """{"relativeThreshold":${jnum(audit.rankSensitivityRelativeThresholds[index])},"numericalRank":${audit.rankSensitivityNumericalRanks[index]}}"""
            }
        }
        return """{"rowCount":${audit.rowCount},"columnCount":${audit.columnCount},"singularValuesDescending":${jarr(audit.singularValuesDescending.asIterable())},"svdConverged":${audit.svdConverged},"svdSweeps":${audit.svdSweeps},"rankRule":"sigma_i > max(rowCount,columnCount) * ulp(1.0) * sigma_max","roundoffRelativeThreshold":${jnum(audit.roundoffRelativeThreshold)},"roundoffAbsoluteThreshold":${jnum(audit.roundoffAbsoluteThreshold)},"effectiveNumericalRank":${audit.effectiveNumericalRank?.toString() ?: "null"},"rankSensitivity":$sensitivity,"rankSensitivityNumericalRanks":$ranks}"""
    }

    private fun jSubspaceOverlapSide(a: SubspaceOverlapSideAudit): String =
        """{"retainedRank":${a.retainedRank},"discardedRank":${a.discardedRank},"crossGram":${jmatrix(a.crossGram)},"alignmentSingularValuesRaw":${jarr(a.alignmentSingularValues.asIterable())},"etaAlignmentSpectralNorm":${jnum(a.etaAlignment)},"etaResidualSpectralNorm":${jnum(a.etaResidual)},"principalAnglesRadians":${jarr(a.principalAnglesRadians.asIterable())},"referenceNormSquared":${a.referenceNormSquared?.let { jnum(it) } ?: "null"},"retainedReferenceEnergy":${a.retainedReferenceEnergy?.let { jnum(it) } ?: "null"},"discardedReferenceEnergy":${a.discardedReferenceEnergy?.let { jnum(it) } ?: "null"},"retainedReferenceEnergyFraction":${a.retainedReferenceEnergyFraction?.let { jnum(it) } ?: "null"},"discardedReferenceEnergyFraction":${a.discardedReferenceEnergyFraction?.let { jnum(it) } ?: "null"},"energyInterpretation":"Retained and discarded energies are separate projections and are not an additive partition; overlapping subspaces can count shared reference energy in both."}"""

    private fun jRetainedDiscardedOverlap(a: RetainedDiscardedOverlapAudit): String =
        """{"leftReference":${jSubspaceOverlapSide(a.left)},"rightReference":${jSubspaceOverlapSide(a.right)},"energiesAreAdditive":${a.energiesAreAdditive}}"""

    private fun jBasisRankAudit(a: BasisRankAudit): String =
        """{"originalRowCount":${a.originalRowCount},"originalColumnCount":${a.originalColumnCount},"postCleaningColumnCount":${a.postCleaningColumnCount},"sigmaMax":${jnum(a.sigmaMax)},"fixedTolerance":${jnum(a.fixedTolerance)},"preSingularValues":${jarr(a.preSingularValues.asIterable())},"postSingularValues":${jarr(a.postSingularValues.asIterable())},"preCleaningRank":${a.preCleaningRank},"postCleaningRank":${a.postCleaningRank},"preSmallestKeptSingularValue":${a.preSmallestKeptSingularValue?.let { jnum(it) } ?: "null"},"preLargestDroppedSingularValue":${a.preLargestDroppedSingularValue?.let { jnum(it) } ?: "null"},"postSmallestKeptSingularValue":${a.postSmallestKeptSingularValue?.let { jnum(it) } ?: "null"},"postLargestDroppedSingularValue":${a.postLargestDroppedSingularValue?.let { jnum(it) } ?: "null"},"rankDropCount":${a.rankDropCount},"rankCollapsedToZero":${a.rankCollapsedToZero},"rankIncreaseAnomaly":${a.rankIncreaseAnomaly},"preEmptyInputBasis":${a.preEmptyInputBasis},"postEmptyInputBasis":${a.postEmptyInputBasis},"preNumericalRankZeroFromSpectrum":${a.preNumericalRankZeroFromSpectrum},"postNumericalRankZeroFromSpectrum":${a.postNumericalRankZeroFromSpectrum},"preOrthogonalityDefectFrobenius":${jnum(a.preOrthogonalityDefectFrobenius)},"postOrthogonalityDefectFrobenius":${jnum(a.postOrthogonalityDefectFrobenius)},"toleranceFormula":${jstr(a.toleranceFormula)},"rankBoundarySemantics":${jstr(a.rankBoundarySemantics)}}"""

    private fun jBasisCheckpointAudits(audits: List<BasisCheckpointAudit>): String =
        audits.joinToString(prefix = "[", postfix = "]") { audit ->
            """{"checkpoint":${jstr(audit.checkpoint)},"left":${jBasisRankAudit(audit.left)},"right":${jBasisRankAudit(audit.right)}}"""
        }

    private fun jthickRestartedGolubKahan(d: ThickRestartedGolubKahanDiagnostic): String {
        val history = d.iterations.joinToString(prefix = "[", postfix = "]") { step ->
            val pairs = step.smallestRitzPairs.joinToString(prefix = "[", postfix = "]") { p ->
                """{"singularValueRitz":${jnum(p.singularValueRitz)},"leftResidualNorm":${jnum(p.leftResidualNorm)},"rightResidualNorm":${jnum(p.rightResidualNorm)},"relativeTwoSidedResidual":${jnum(p.relativeTwoSidedResidual)}}"""
            }
            val expansionTrace = step.correctionExpansionTrace.joinToString(prefix = "[", postfix = "]") { trace ->
                val attempts = trace.attempts.joinToString(prefix = "[", postfix = "]") { attempt ->
                    """{"sourceSide":${jstr(attempt.sourceSide)},"sourceResidualInnovationNorm":${jnum(attempt.sourceResidualInnovationNorm)},"pairedImageNormBeforeOrthogonalization":${jnum(attempt.pairedImageNormBeforeOrthogonalization)},"pairedImageInnovationNormAfterOrthogonalization":${jnum(attempt.pairedImageInnovationNormAfterOrthogonalization)},"pairedImageInnovationFraction":${jnum(attempt.pairedImageInnovationFraction)},"pairedBasisOrthogonalityLeakage":${jnum(attempt.pairedBasisOrthogonalityLeakage)},"accepted":${attempt.accepted}}"""
                }
                """{"retainedPairIndex":${trace.retainedPairIndex},"singularValueRitz":${jnum(trace.singularValueRitz)},"rawLeftResidualNorm":${jnum(trace.rawLeftResidualNorm)},"frozenLeftInnovationNorm":${jnum(trace.frozenLeftInnovationNorm)},"frozenLeftInnovationFraction":${jnum(trace.frozenLeftInnovationFraction)},"sequentialLeftInnovationNorm":${jnum(trace.leftResidualInnovationNorm)},"sequentialLeftInnovationFraction":${jnum(trace.leftResidualInnovationFraction)},"rawRightResidualNorm":${jnum(trace.rawRightResidualNorm)},"frozenRightInnovationNorm":${jnum(trace.frozenRightInnovationNorm)},"frozenRightInnovationFraction":${jnum(trace.frozenRightInnovationFraction)},"sequentialRightInnovationNorm":${jnum(trace.rightResidualInnovationNorm)},"sequentialRightInnovationFraction":${jnum(trace.rightResidualInnovationFraction)},"attempts":$attempts}"""
            }
            val frozenPairs = step.frozenBasisInnovationAudit.pairTraces.joinToString(prefix = "[", postfix = "]") { trace ->
                """{"retainedPairIndex":${trace.retainedPairIndex},"singularValueRitz":${jnum(trace.singularValueRitz)},"rawLeftResidualNorm":${jnum(trace.rawLeftResidualNorm)},"frozenLeftInnovationNorm":${jnum(trace.frozenLeftInnovationNorm)},"frozenLeftInnovationFraction":${jnum(trace.frozenLeftInnovationFraction)},"rawRightResidualNorm":${jnum(trace.rawRightResidualNorm)},"frozenRightInnovationNorm":${jnum(trace.frozenRightInnovationNorm)},"frozenRightInnovationFraction":${jnum(trace.frozenRightInnovationFraction)}}"""
            }
            val frozenAudit = step.frozenBasisInnovationAudit
            val joint = frozenAudit.jointResidualSvdReference
            val pairedRight = joint.pairedRightReference?.let { jarr(it.asIterable()) } ?: "null"
            val change = step.maximumRelativeChangeFromPreviousRestart?.let { jnum(it) } ?: "null"
            val t = step.interRestartTracking
            val rightRaw = t.rawRightResidualNorm?.let { jnum(it) } ?: "null"
            val rightInnovation = t.rightResidualInnovationNorm?.let { jnum(it) } ?: "null"
            val rightAppended = t.appendedRightCorrectionNorm?.let { jnum(it) } ?: "null"
            val rightSource = t.rightCorrectionSourceSide?.let { jstr(it) } ?: "null"
            fun jritzContinuitySide(side: RitzContinuitySideAudit): String {
                val indices = side.bestMatchPreviousIndices.joinToString(prefix = "[", postfix = "]")
                val reason = side.unavailableReason?.let { jstr(it) } ?: "null"
                return """{"available":${side.available},"unavailableReason":$reason,"bestMatchPreviousIndices":$indices,"bestMatchAbsoluteOverlaps":${jarr(side.bestMatchAbsoluteOverlaps.asIterable())},"principalAngleCosines":${jarr(side.principalAngleCosines.asIterable())},"principalAnglesRadians":${jarr(side.principalAnglesRadians.asIterable())},"pairSubspaceDelta":${jarr(side.pairSubspaceDelta.asIterable())}}"""
            }
            val continuity = step.ritzContinuityAudit?.let { audit ->
                """{"previousRestart":${audit.previousRestart},"currentRestart":${audit.currentRestart},"fixedSubspaceDimension":${audit.fixedSubspaceDimension},"valueMovementLabel":${jstr(audit.valueMovementLabel)},"left":${jritzContinuitySide(audit.left)},"right":${jritzContinuitySide(audit.right)}}"""
            } ?: "null"
            val previousProjection = step.previousRightCorrectionRetainedProjectionFraction?.let { jnum(it) } ?: "null"
            val previousComplementNorm = step.previousRightCorrectionRetainedComplementNorm?.let { jnum(it) } ?: "null"
            val previousComplementFraction = step.previousRightCorrectionRetainedComplementFraction?.let { jnum(it) } ?: "null"
            val acceptedProjection = step.acceptedRightCorrectionRetainedProjectionFraction?.let { jnum(it) } ?: "null"
            val acceptedComplementNorm = step.acceptedRightCorrectionRetainedComplementNorm?.let { jnum(it) } ?: "null"
            val acceptedComplementFraction = step.acceptedRightCorrectionRetainedComplementFraction?.let { jnum(it) } ?: "null"
            """{"restart":${step.restart},"projectedDimension":${step.projectedDimension},"appendedCorrectionPairs":${step.appendedCorrectionPairs},"maximumRelativeChangeFromPreviousRestart":$change,"expansionAttempted":${step.expansionAttempted},"candidateAttemptCount":${step.candidateAttemptCount},"acceptedCandidateAttemptCount":${step.acceptedCandidateAttemptCount},"rejectedCandidateAttemptCount":${step.rejectedCandidateAttemptCount},"retainedPairsWithoutCandidateAttempt":${step.retainedPairsWithoutCandidateAttempt},"expansionOutcome":${jstr(step.expansionOutcome)},"terminationReason":${jstr(step.terminationReason)},"previousRightCorrectionRetainedProjectionFraction":$previousProjection,"previousRightCorrectionRetainedComplementNorm":$previousComplementNorm,"previousRightCorrectionRetainedComplementFraction":$previousComplementFraction,"ritzContinuity":$continuity,"acceptedRightCorrectionRetainedProjectionFraction":$acceptedProjection,"acceptedRightCorrectionRetainedComplementNorm":$acceptedComplementNorm,"acceptedRightCorrectionRetainedComplementFraction":$acceptedComplementFraction,"interRestartTracking":{"crossSubspaceCosine":${scalarAuditJson(t.crossSubspaceCosine)},"previousLeftCorrectionResidualDot":${scalarAuditJson(t.previousLeftCorrectionResidualDot)},"previousLeftCorrectionResidualCosine":${scalarAuditJson(t.previousLeftCorrectionResidualCosine)},"successiveLeftCorrectionCosine":${scalarAuditJson(t.successiveLeftCorrectionCosine)},"successiveRightCorrectionCosine":${scalarAuditJson(t.successiveRightCorrectionCosine)},"rawRightResidualNorm":$rightRaw,"rightResidualInnovationNorm":$rightInnovation,"appendedRightCorrectionNorm":$rightAppended,"rightCorrectionSourceSide":$rightSource},"basisCheckpointAudits":${jBasisCheckpointAudits(step.basisCheckpointAudits)},"retainedDiscardedOverlapAudit":${jRetainedDiscardedOverlap(step.retainedDiscardedOverlapAudit)},"frozenBasisInnovation":{"basisDefinition":"each residual independently reorthogonalized against immutable copies of the same retained 12 left/right Ritz vectors; no residual correction is appended during this pass","correlationNormFloor":${jnum(frozenAudit.correlationNormFloor)},"maximumFrozenLeftProjectionLeakage":${jnum(frozenAudit.maximumFrozenLeftProjectionLeakage)},"maximumFrozenRightProjectionLeakage":${jnum(frozenAudit.maximumFrozenRightProjectionLeakage)},"columnAlignmentVerified":${frozenAudit.columnAlignmentVerified},"jointResidualSvdReference":{"svdConverged":${joint.svdConverged},"svdSweeps":${joint.svdSweeps},"leadingSingularValue":${jnum(joint.leadingSingularValue)},"secondSingularValue":${joint.secondSingularValue?.let { jnum(it) } ?: "null"},"leadingSingularValueGap":${joint.leadingSingularValueGap?.let { jnum(it) } ?: "null"},"leadingModeExplainedEnergyShare":${jnum(joint.leadingModeExplainedEnergyShare)},"uniquenessTolerance":${jnum(joint.uniquenessTolerance)},"dominantModeUnique":${joint.dominantModeUnique},"leftReference":${jarr(joint.leftReference.asIterable())},"sharedCoefficients":${jarr(joint.sharedCoefficients.asIterable())},"signLockPivotIndex":${joint.signLockPivotIndex},"signLockApplied":${joint.signLockApplied},"reconstructionResidualFrobenius":${jnum(joint.reconstructionResidualFrobenius)},"pairedRightImageNorm":${jnum(joint.pairedRightImageNorm)},"pairedRightGuardNorm":${jnum(joint.pairedRightGuardNorm)},"rightReferenceAboveSignalFloor":${joint.rightReferenceAboveSignalFloor},"pairedRightPhaseAlignment":${joint.pairedRightPhaseAlignment?.let { jnum(it) } ?: "null"},"pairedRightDimensionVerified":${joint.pairedRightDimensionVerified},"pairedRightDegenerateNorm":${joint.pairedRightDegenerateNorm},"pairedRightReference":$pairedRight},"pairs":$frozenPairs,"rawLeftResidualGramMatrix":${jmatrix(frozenAudit.rawLeftResidualGramMatrix)},"rawLeftResidualNormalizedCorrelationMatrix":${jmatrix(frozenAudit.rawLeftResidualCorrelationMatrix)},"rawLeftMaximumAbsoluteOffDiagonalCorrelation":${jnum(frozenAudit.rawLeftMaximumAbsoluteOffDiagonalCorrelation)},"rawLeftResidualSpectrum":${jresidualColumnSpectrum(frozenAudit.rawLeftResidualSpectrum)},"frozenLeftInnovationGramMatrix":${jmatrix(frozenAudit.leftResidualGramMatrix)},"frozenLeftInnovationNormalizedCorrelationMatrix":${jmatrix(frozenAudit.leftResidualCorrelationMatrix)},"frozenLeftInnovationMaximumAbsoluteOffDiagonalCorrelation":${jnum(frozenAudit.leftMaximumAbsoluteOffDiagonalCorrelation)},"frozenLeftInnovationSpectrum":${jresidualColumnSpectrum(frozenAudit.frozenLeftInnovationSpectrum)},"leftResidualGramMatrix":${jmatrix(frozenAudit.leftResidualGramMatrix)},"leftResidualNormalizedCorrelationMatrix":${jmatrix(frozenAudit.leftResidualCorrelationMatrix)},"leftMaximumAbsoluteOffDiagonalCorrelation":${jnum(frozenAudit.leftMaximumAbsoluteOffDiagonalCorrelation)},"rightResidualGramMatrix":${jmatrix(frozenAudit.rightResidualGramMatrix)},"rightResidualNormalizedCorrelationMatrix":${jmatrix(frozenAudit.rightResidualCorrelationMatrix)},"rightMaximumAbsoluteOffDiagonalCorrelation":${jnum(frozenAudit.rightMaximumAbsoluteOffDiagonalCorrelation)}},"sequentialCorrectionExpansionTrace":$expansionTrace,"smallestRitzPairs":$pairs}"""
        }
        return """{"interRestartTrackingConfiguration":{"vectorNormFloor":$INTER_RESTART_VECTOR_NORM_FLOOR,"orthogonalityTolerance":$INTER_RESTART_ORTHOGONALITY_TOLERANCE,"cosineDivision":"dot / normA / normB"},"rows":${d.rows},"columns":${d.columns},"startingSeed":${d.startingSeed},"requestedInitialKrylovPairs":${d.requestedInitialKrylovPairs},"actualInitialKrylovPairs":${d.actualInitialKrylovPairs},"requestedRestarts":${d.requestedRestarts},"actualRestarts":${d.actualRestarts},"retainedRitzPairs":${d.retainedRitzPairs},"maximumBasisOrthogonalityLeakage":${jnum(d.maximumBasisOrthogonalityLeakage)},"initialCompatibleLeftVectorNorm":${jnum(d.initialCompatibleLeftVectorNorm)},"rowSpacePreservedByConstruction":${d.rowSpacePreservedByConstruction},"initialization":"u0=normalize(A_C z); v1=normalize(A_C^T u0), u0 in range(A_C)","rightSpaceInvariant":"right vectors are A_C^T images or row-space combinations and A_C^T residuals; no numerical nullspace projector is assembled","method":"THICK_RESTARTED_TWO_SIDED_RESIDUAL_EXPANSION_WITH_FROZEN_BASIS_GRAM_AUDIT","operatorApplication":"direct A_C and A_C^T; no global A_C^T A_C formation","relativeResidualTolerance":${d.relativeResidualTolerance},"relativeStabilityTolerance":${d.relativeStabilityTolerance},"weakestRitzPairsConverged":${d.weakestRitzPairsConverged},"stableAcrossLastRestarts":${d.stableAcrossLastRestarts},"iterations":$history,"interpretation":"Frozen-basis innovation is measured independently for each retained pair against the same immutable retained bases before sequential corrections; Gram and normalized-correlation matrices show dependence among these innovations. Sequential expansion is reported separately. Correlations for innovations below correlationNormFloor are null. Existing two-sided residual and cross-restart stability gates are unchanged; no smallest-nonzero singular value is inferred unless both gates pass."}"""
    }

    private fun jstructuralRank(s: StructuralRankCheck): String {
    val primeResults = s.modularRankCertificate.primeResults.joinToString(
        prefix = "[", postfix = "]"
    ) { r ->
        """{"prime":${r.prime},"rank":${r.rank},"dimension":${r.dimension},"nonzeroEntries":${r.nonzeroEntries},"eliminationUpdates":${r.eliminationUpdates},"fullRank":${r.rank == r.dimension}}"""
    }
    return """{"rows":${s.rows},"columns":${s.columns},"nonzeroEntries":${s.nonzeroEntries},"zeroColumns":${s.zeroColumns},"structuralRankUpperBoundOnNumericRank":${s.structuralRank},"structuralNullityLowerBound":${s.structuralNullityLowerBound},"maximumMatchingCardinality":${s.structuralRank},"minimumVertexCoverRows":${s.minimumVertexCoverRows},"minimumVertexCoverColumns":${s.minimumVertexCoverColumns},"minimumVertexCoverSize":${s.minimumVertexCoverSize},"vertexCoverCoversEveryEdge":${s.vertexCoverCoversEveryEdge},"sparseAtAParityMaximumRelativeError":${jnum(s.sparseNormalParityMaximumRelativeError)},"matchedMinorModularRankCertificate":{"minorDimension":${s.modularRankCertificate.minorDimension},"minorNonzeroEntries":${s.modularRankCertificate.minorNonzeroEntries},"primeResults":$primeResults,"exactRankLowerBound":${s.modularRankCertificate.exactRankLowerBound},"exactRankCertifiedAgainstStructuralUpperBound":${s.modularRankCertificate.exactRankCertified},"coefficientInterpretation":"Each finite binary64 stencil coefficient is treated as its exact dyadic rational. Its denominator is a power of two, hence invertible in either listed odd prime field. Full rank of the matched square minor over a prime field proves its exact rational determinant is nonzero; together with the structural upper bound this certifies the exact algebraic rank of the assembled coefficient matrix, not a tolerance-based effective rank."},"interpretation":"Maximum matching and equal-size minimum vertex cover certify the structural rank ceiling. The modular matched-minor check proves that the ceiling is attained by the represented binary64 coefficients."}"""
}

private fun jcombined54(d: Combined54Check): String {
        val checks = d.nextComplementFullHChecks.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        return """{"basisCount":${d.basisCount},"gramMaximumDiagonalError":${jnum(d.gramMaximumDiagonalError)},"gramMaximumOffDiagonal":${jnum(d.gramMaximumOffDiagonal)},"gramEigenvalueBounds":[${jnum(d.gramMinimumEigenvalue)},${jnum(d.gramMaximumEigenvalue)}],"rayleighCompressionEigenvalues":${jarr(d.compressionEigenvalues.asIterable())},"rayleighCompressionEigenvalueRange":[${jnum(d.compressionEigenvalues.minOrNull() ?: Double.NaN)},${jnum(d.compressionEigenvalues.maxOrNull() ?: Double.NaN)}],"invariantSubspaceResidualFrobenius":${jnum(d.residualFrobenius)},"invariantSubspaceResidualMaximumColumnNorm":${jnum(d.residualMaximumColumnNorm)},"invariantSubspaceResidualRelativeToOperatorScale":${jnum(d.residualRelativeToOperatorScale)},"nextComplementLobpcg":${jweak(d.nextComplement, d.nextComplementLambdaMax)},"nextComplementMaximumLockedLeakage":${jnum(d.nextComplementMaximumLockedLeakage)},"nextComplementGramMaximumOffDiagonal":${jnum(d.nextComplementGramMaximumOffDiagonal)},"nextComplementGramMaximumDiagonalError":${jnum(d.nextComplementGramMaximumDiagonalError)},"nextComplementFullHChecks":$checks,"nextComplementConfirmedNearZeroCount":${d.nextComplementConfirmedCount},"nextComplementBorderlineCount":${d.nextComplementBorderlineCount},"interpretation":"The 54-D Rayleigh compression and residual verify this computed subspace and the complement search; neither provides a global nullity upper bound or a certified lower bound for the 55th eigenvalue."}"""
    }

    private fun jdeflated(d: DeflatedNullspace): String {
        val candidates = d.additionalCandidates.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        val thresholds = d.slqThresholds.joinToString(prefix = "[", postfix = "]") { r ->
            """{"factor":${jnum(r.factor)},"threshold":${jnum(r.threshold)},"estimatedAdditionalEigenvaluesBelow":${jnum(r.estimatedAdditionalEigenvaluesBelow)},"confidence95HalfWidth":${jnum(r.confidence95HalfWidth)},"straddlingRitzIntervalCount":${r.straddlingIntervals},"status":${jstr(r.status)}}"""
        }
        val fullHChecks = d.deflatedLobpcgFullHChecks.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        val secondFullHChecks = d.secondDeflatedLobpcgFullHChecks.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        val secondSlqThresholds = d.secondDeflatedSlqThresholds.joinToString(prefix = "[", postfix = "]") { r ->
            """{"factor":${jnum(r.factor)},"threshold":${jnum(r.threshold)},"estimatedAdditionalEigenvaluesBelow":${jnum(r.estimatedAdditionalEigenvaluesBelow)},"confidence95HalfWidth":${jnum(r.confidence95HalfWidth)},"straddlingRitzIntervalCount":${r.straddlingIntervals},"status":${jstr(r.status)}}"""
        }
        val thirdFullHChecks = d.thirdDeflatedLobpcgFullHChecks.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        val thirdSlqThresholds = d.thirdDeflatedSlqThresholds.joinToString(prefix = "[", postfix = "]") { r ->
            """{"factor":${jnum(r.factor)},"threshold":${jnum(r.threshold)},"estimatedAdditionalEigenvaluesBelow":${jnum(r.estimatedAdditionalEigenvaluesBelow)},"confidence95HalfWidth":${jnum(r.confidence95HalfWidth)},"straddlingRitzIntervalCount":${r.straddlingIntervals},"status":${jstr(r.status)}}"""
        }
        val fourthFullHChecks = d.fourthDeflatedLobpcgFullHChecks.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        val fourthSlqThresholds = d.fourthDeflatedSlqThresholds.joinToString(prefix = "[", postfix = "]") { r ->
            """{"factor":${jnum(r.factor)},"threshold":${jnum(r.threshold)},"estimatedAdditionalEigenvaluesBelow":${jnum(r.estimatedAdditionalEigenvaluesBelow)},"confidence95HalfWidth":${jnum(r.confidence95HalfWidth)},"straddlingRitzIntervalCount":${r.straddlingIntervals},"status":${jstr(r.status)}}"""
        }
        val fifthFullHChecks = d.fifthDeflatedLobpcgFullHChecks.joinToString(prefix = "[", postfix = "]") { c ->
            """{"eigenvalue":${jnum(c.eigenvalue)},"absoluteResidual":${jnum(c.residual)},"operatorScaledResidual":${jnum(c.operatorScaledResidual)},"independenceFraction":${jnum(c.independenceFraction)},"status":${jstr(c.status)}}"""
        }
        return """{"lockedModeCount":${d.lockedModeCount},"lockedConfirmedLowerBound":${d.lockedConfirmedLowerBound},"additionalConfirmedNearZeroCandidates":${d.additionalConfirmedCount},"additionalBorderlineCandidates":${d.additionalBorderlineCount},"observedCandidateCountLowerBound":${d.candidateCountLowerBound},"observedCandidateCountUpperBound":${d.observedCandidateCountUpperBound},"globalNullityUpperBoundCertified":${d.globalNullityUpperBoundCertified},"k8BoundaryInsideLockedNearZeroCluster":${d.k8BoundaryInsideLockedNearZeroCluster},"maxLockedDiagonalError":${jnum(d.maxLockedDiagonalError)},"maxLockedOffDiagonal":${jnum(d.maxLockedOffDiagonal)},"lockedGramEigenvalueBounds":[${jnum(d.lockedGramMinimumEigenvalue)},${jnum(d.lockedGramMaximumEigenvalue)}],"lockedSubspaceResidualFrobenius":${jnum(d.lockedSubspaceResidualFrobenius)},"projectionIdempotenceRelativeError":${jnum(d.projectionIdempotenceRelativeError)},"projectedSymmetryRelativeError":${jnum(d.projectedSymmetryRelativeError)},"projectedPsdRayleigh":${jnum(d.projectedPsdRayleigh)},"maxDeflatedLanczosBasisLeakage":${jnum(d.maxDeflatedBasisLeakage)},"deflatedComplementLobpcg":${jweak(d.deflatedLobpcg,d.deflatedLobpcgLambdaMax)},"deflatedLobpcgMaximumLockedLeakage":${jnum(d.deflatedLobpcgMaximumLockedLeakage)},"deflatedComplementGramMaximumOffDiagonal":${jnum(d.deflatedComplementGramMaximumOffDiagonal)},"deflatedComplementGramMaximumDiagonalError":${jnum(d.deflatedComplementGramMaximumDiagonalError)},"deflatedLobpcgFullHChecks":$fullHChecks,"deflatedLobpcgConfirmedCount":${d.deflatedLobpcgConfirmedCount},"deflatedLobpcgBorderlineCount":${d.deflatedLobpcgBorderlineCount},"cumulativeLockedModeCount":${d.cumulativeLockedModeCount},"cumulativeLockedGramMaximumOffDiagonal":${jnum(d.cumulativeLockedGramMaximumOffDiagonal)},"cumulativeLockedGramMaximumDiagonalError":${jnum(d.cumulativeLockedGramMaximumDiagonalError)},"cumulativeLockedSubspaceResidualFrobenius":${jnum(d.cumulativeLockedSubspaceResidualFrobenius)},"secondDeflatedComplementLobpcg":${jweak(d.secondDeflatedLobpcg,d.secondDeflatedLobpcgLambdaMax)},"secondDeflatedLobpcgConfirmedCount":${d.secondDeflatedLobpcgConfirmedCount},"secondDeflatedLobpcgBorderlineCount":${d.secondDeflatedLobpcgBorderlineCount},"secondDeflatedLobpcgMaximumLockedLeakage":${jnum(d.secondDeflatedLobpcgMaximumLockedLeakage)},"secondComplementGramMaximumOffDiagonal":${jnum(d.secondComplementGramMaximumOffDiagonal)},"secondComplementGramMaximumDiagonalError":${jnum(d.secondComplementGramMaximumDiagonalError)},"secondDeflatedLobpcgFullHChecks":$secondFullHChecks,"secondDeflatedLanczos":{"probes":${d.secondDeflatedSlqProbes},"steps":${d.secondDeflatedSlqSteps},"maximumLockedBasisLeakage":${jnum(d.secondDeflatedSlqMaximumLockedLeakage)}},"secondDeflatedSlqCrossCheck":$secondSlqThresholds,"thirdCumulativeLockedModeCount":${d.thirdCumulativeLockedModeCount},"thirdCumulativeLockedGramMaximumOffDiagonal":${jnum(d.thirdCumulativeLockedGramMaximumOffDiagonal)},"thirdCumulativeLockedGramMaximumDiagonalError":${jnum(d.thirdCumulativeLockedGramMaximumDiagonalError)},"thirdCumulativeLockedSubspaceResidualFrobenius":${jnum(d.thirdCumulativeLockedSubspaceResidualFrobenius)},"thirdDeflatedComplementLobpcg":${jweak(d.thirdDeflatedLobpcg,d.thirdDeflatedLobpcgLambdaMax)},"thirdDeflatedLobpcgConfirmedCount":${d.thirdDeflatedLobpcgConfirmedCount},"thirdDeflatedLobpcgBorderlineCount":${d.thirdDeflatedLobpcgBorderlineCount},"thirdDeflatedLobpcgMaximumLockedLeakage":${jnum(d.thirdDeflatedLobpcgMaximumLockedLeakage)},"thirdComplementGramMaximumOffDiagonal":${jnum(d.thirdComplementGramMaximumOffDiagonal)},"thirdComplementGramMaximumDiagonalError":${jnum(d.thirdComplementGramMaximumDiagonalError)},"thirdDeflatedLobpcgFullHChecks":$thirdFullHChecks,"fourthCumulativeLockedModeCount":${d.fourthCumulativeLockedModeCount},"fourthCumulativeLockedGramMaximumOffDiagonal":${jnum(d.fourthCumulativeLockedGramMaximumOffDiagonal)},"fourthCumulativeLockedGramMaximumDiagonalError":${jnum(d.fourthCumulativeLockedGramMaximumDiagonalError)},"fourthCumulativeLockedSubspaceResidualFrobenius":${jnum(d.fourthCumulativeLockedSubspaceResidualFrobenius)},"fourthDeflatedComplementLobpcg":${jweak(d.fourthDeflatedLobpcg,d.fourthDeflatedLobpcgLambdaMax)},"fourthDeflatedLobpcgConfirmedCount":${d.fourthDeflatedLobpcgConfirmedCount},"fourthDeflatedLobpcgBorderlineCount":${d.fourthDeflatedLobpcgBorderlineCount},"fourthDeflatedLobpcgMaximumLockedLeakage":${jnum(d.fourthDeflatedLobpcgMaximumLockedLeakage)},"fourthComplementGramMaximumOffDiagonal":${jnum(d.fourthComplementGramMaximumOffDiagonal)},"fourthComplementGramMaximumDiagonalError":${jnum(d.fourthComplementGramMaximumDiagonalError)},"fourthDeflatedLobpcgFullHChecks":$fourthFullHChecks,"fifthCumulativeLockedModeCount":${d.fifthCumulativeLockedModeCount},"fifthCumulativeLockedGramMaximumOffDiagonal":${jnum(d.fifthCumulativeLockedGramMaximumOffDiagonal)},"fifthCumulativeLockedGramMaximumDiagonalError":${jnum(d.fifthCumulativeLockedGramMaximumDiagonalError)},"fifthCumulativeLockedSubspaceResidualFrobenius":${jnum(d.fifthCumulativeLockedSubspaceResidualFrobenius)},"fifthDeflatedComplementLobpcg":${jweak(d.fifthDeflatedLobpcg,d.fifthDeflatedLobpcgLambdaMax)},"fifthDeflatedLobpcgConfirmedCount":${d.fifthDeflatedLobpcgConfirmedCount},"fifthDeflatedLobpcgBorderlineCount":${d.fifthDeflatedLobpcgBorderlineCount},"fifthDeflatedLobpcgMaximumLockedLeakage":${jnum(d.fifthDeflatedLobpcgMaximumLockedLeakage)},"fifthComplementGramMaximumOffDiagonal":${jnum(d.fifthComplementGramMaximumOffDiagonal)},"fifthComplementGramMaximumDiagonalError":${jnum(d.fifthComplementGramMaximumDiagonalError)},"fifthDeflatedLobpcgFullHChecks":$fifthFullHChecks,"fourthDeflatedLanczos":{"probes":${d.fourthDeflatedSlqProbes},"steps":${d.fourthDeflatedSlqSteps},"maximumLockedBasisLeakage":${jnum(d.fourthDeflatedSlqMaximumLockedLeakage)}},"fourthDeflatedSlqCrossCheck":$fourthSlqThresholds,"thirdDeflatedLanczos":{"probes":${d.thirdDeflatedSlqProbes},"steps":${d.thirdDeflatedSlqSteps},"maximumLockedBasisLeakage":${jnum(d.thirdDeflatedSlqMaximumLockedLeakage)}},"thirdDeflatedSlqCrossCheck":$thirdSlqThresholds,"minimumAdditionalRitzValue":${jnum(d.minimumAdditionalRitzValue)},"minimumAdditionalRitzResidual":${jnum(d.minimumAdditionalRitzResidual)},"deflatedLanczos":{"probes":${d.deflatedLanczosProbes},"steps":${d.deflatedLanczosSteps}},"structuralRankCheck":${jstructuralRank(d.structuralRankCheck)},"combined54Subspace":${jcombined54(d.combined54Check)},"additionalCandidates":$candidates,"deflatedSlqCrossCheck":$thresholds}"""
    }

    private fun jcg(c:CgResult)=c.history.joinToString(prefix="{\"termination\":${jstr(c.termination)},\"iterations\":${c.history.last().iteration},\"trajectory\":[",postfix="]}"){p->
        "{\"iteration\":${p.iteration},\"objective\":${jnum(p.objective)},"+
            "\"objectivePerMeasurement\":${jnum(p.normalizedObjective)},\"gradientNorm\":${jnum(p.gradientNorm)},"+
            "\"gradientNormPerSqrtMeasurement\":${jnum(p.normalizedGradientNorm)},\"stepSize\":${jnum(p.step)}}"
    }
    private fun jangles(a:List<Angles>)=a.joinToString(prefix="[",postfix="]"){
        "{\"left\":${jstr(it.left)},\"right\":${jstr(it.right)},\"principalAnglesDegrees\":${jarr(it.degrees.asIterable())}}"
    }
    private fun jmotion(fields:List<MotionSetup>)=fields.mapIndexed{i,f->
        "{\"frame\":$i,\"phase\":${jnum(f.phase)},\"columns\":17,\"rows\":13,"+
            "\"dxPreview\":${jarr(f.dxPreview.map{it.toDouble()})},\"dyPreview\":${jarr(f.dyPreview.map{it.toDouble()})}}"
    }.joinToString(prefix="[",postfix="]")

    @Test
    fun `basis auditor distinguishes empty raw basis from numerical zero spectrum`() {
        val empty = auditBasisPair(emptyList(), emptyList(), 4, 0)
        assertTrue(empty.preEmptyInputBasis)
        assertTrue(empty.postEmptyInputBasis)
        assertEquals(0, empty.preCleaningRank)
        assertEquals(0, empty.postCleaningRank)
        assertTrue(!empty.preNumericalRankZeroFromSpectrum)
        assertTrue(!empty.postNumericalRankZeroFromSpectrum)

        val zeroColumns = listOf(DoubleArray(4), DoubleArray(4))
        val zeroSpectrum = auditBasisPair(zeroColumns, zeroColumns, 4, 2)
        assertTrue(!zeroSpectrum.preEmptyInputBasis)
        assertTrue(!zeroSpectrum.postEmptyInputBasis)
        assertTrue(zeroSpectrum.preNumericalRankZeroFromSpectrum)
        assertTrue(zeroSpectrum.postNumericalRankZeroFromSpectrum)
        assertEquals(0, zeroSpectrum.preCleaningRank)
        assertEquals(0, zeroSpectrum.postCleaningRank)
    }

    @Test
    fun `basis auditor reports positive-rank collapse after cleaning`() {
        val raw = listOf(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1e-18, 0.0, 0.0)
        )
        val cleanedZeroColumns = listOf(DoubleArray(4), DoubleArray(4))
        val audit = auditBasisPair(raw, cleanedZeroColumns, 4, 2)
        assertEquals(1, audit.preCleaningRank)
        assertEquals(0, audit.postCleaningRank)
        assertEquals(1, audit.rankDropCount)
        assertTrue(audit.rankCollapsedToZero)
        assertTrue(!audit.rankIncreaseAnomaly)
        assertTrue(!audit.postEmptyInputBasis)
        assertTrue(audit.postNumericalRankZeroFromSpectrum)
        assertEquals(0.0, audit.postLargestDroppedSingularValue!!, 0.0)
        assertTrue(audit.postSmallestKeptSingularValue == null)
    }

    @Test
    fun `basis auditor reports rank increase without clamping signed drop`() {
        val raw = listOf(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1e-18, 0.0, 0.0)
        )
        // Deliberately adversarial: the synthetic cleaned spectrum has two
        // singular values above the raw fixed tau, although raw rank is one.
        val syntheticCleaned = listOf(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1e-14, 0.0, 0.0)
        )
        val audit = auditBasisPair(raw, syntheticCleaned, 4, 2)
        assertEquals(1, audit.preCleaningRank)
        assertEquals(2, audit.postCleaningRank)
        assertEquals(-1, audit.rankDropCount)
        assertTrue(audit.rankIncreaseAnomaly)
        assertTrue(!audit.rankCollapsedToZero)
        assertEquals(Math.ulp(1.0) * 4.0 * 1.0, audit.fixedTolerance, 0.0)
        assertEquals(1.0, audit.preSmallestKeptSingularValue!!, 0.0)
        assertEquals(1e-18, audit.preLargestDroppedSingularValue!!, 1e-30)
        assertEquals(1e-14, audit.postSmallestKeptSingularValue!!, 1e-28)
        assertTrue(audit.postLargestDroppedSingularValue == null)
    }

    @Test
    fun `basis auditor reuses original dimensions and tolerance after column count changes`() {
        val raw = listOf(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1e-18, 0.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1e-18, 0.0)
        )
        val cleaned = listOf(doubleArrayOf(1.0, 0.0, 0.0, 0.0))
        val audit = auditBasisPair(raw, cleaned, 4, 3)
        assertEquals(4, audit.originalRowCount)
        assertEquals(3, audit.originalColumnCount)
        assertEquals(1, audit.postCleaningColumnCount)
        assertEquals(Math.ulp(1.0) * 4.0, audit.fixedTolerance, 0.0)
        assertEquals(1, audit.preCleaningRank)
        assertEquals(1, audit.postCleaningRank)
        assertEquals(0, audit.rankDropCount)
        assertTrue(audit.preOrthogonalityDefectFrobenius.isFinite())
        assertTrue(audit.postOrthogonalityDefectFrobenius.isFinite())
    }

    @Test
    fun `retained discarded overlap distinguishes alignment residual and excess principal angles`() {
        val e1 = doubleArrayOf(1.0, 0.0, 0.0, 0.0)
        val e2 = doubleArrayOf(0.0, 1.0, 0.0, 0.0)
        val audit = subspaceOverlapSideAudit(
            retainedColumns = listOf(e1, e2),
            discardedColumns = listOf(e1.copyOf()),
            reference = e1.copyOf(),
            rowCount = 4
        )
        assertEquals(2, audit.retainedRank)
        assertEquals(1.0, audit.etaAlignment, 1e-12)
        assertEquals(1.0, audit.etaResidual, 1e-12)
        assertEquals(2, audit.principalAnglesRadians.size)
        assertEquals(0.0, audit.principalAnglesRadians[0], 1e-12)
        assertEquals(Math.PI / 2.0, audit.principalAnglesRadians[1], 1e-12)
        assertEquals(1.0, audit.retainedReferenceEnergy!!, 1e-12)
        assertEquals(1.0, audit.discardedReferenceEnergy!!, 1e-12)
    }

    @Test
    fun `retained discarded overlap handles empty subspaces without projector construction`() {
        val e1 = doubleArrayOf(1.0, 0.0, 0.0)
        val e2 = doubleArrayOf(0.0, 1.0, 0.0)
        val noDiscarded = subspaceOverlapSideAudit(
            retainedColumns = listOf(e1, e2), discardedColumns = emptyList(),
            reference = null, rowCount = 3
        )
        assertEquals(0, noDiscarded.discardedRank)
        assertEquals(0.0, noDiscarded.etaAlignment, 0.0)
        assertEquals(1.0, noDiscarded.etaResidual, 1e-12)
        assertEquals(2, noDiscarded.principalAnglesRadians.size)
        assertTrue(noDiscarded.principalAnglesRadians.all { abs(it - Math.PI / 2.0) < 1e-12 })
        assertTrue(noDiscarded.referenceNormSquared == null)

        val noRetained = subspaceOverlapSideAudit(
            retainedColumns = emptyList(), discardedColumns = listOf(e1),
            reference = null, rowCount = 3
        )
        assertEquals(0, noRetained.retainedRank)
        assertEquals(0.0, noRetained.etaAlignment, 0.0)
        assertEquals(0.0, noRetained.etaResidual, 0.0)
        assertEquals(0, noRetained.principalAnglesRadians.size)
    }

    @Test
    fun `joint residual SVD returns null right reference for zero paired image`() {
        // Match the live diagnostic's ambient dimensions while keeping the
        // synthetic two-column case small in rank and deterministic.
        val left0 = DoubleArray(3300).also { it[0] = 1.0 }
        val left1 = DoubleArray(3300).also { it[1] = 0.5 }
        val rightZero0 = DoubleArray(3072)
        val rightZero1 = DoubleArray(3072)
        val audit = jointResidualSvdReference(
            leftColumns = listOf(left0, left1),
            rightColumns = listOf(rightZero0, rightZero1),
            rightSignalNormFloor = 1e-12
        )

        assertTrue("right dimensions must be verified before multiplication",
            audit.pairedRightDimensionVerified)
        assertTrue("zero paired image must be below the floating-point guard",
            audit.pairedRightDegenerateNorm)
        assertEquals(0.0, audit.pairedRightImageNorm, 0.0)
        assertTrue("degenerate right reference must be null",
            audit.pairedRightReference == null)
        assertTrue("phase alignment must be null when no right reference exists",
            audit.pairedRightPhaseAlignment == null)
        assertTrue("zero right signal must not clear the absolute signal floor",
            !audit.rightReferenceAboveSignalFloor)
    }
    @Test
    fun `3072 variable ABC spatial motion spectrum and CG diagnostic`() {
        val fields=sharedFields()
        val tr=Random(SEED)
        val truth=DoubleArray(N){tr.nextDouble(-0.8,0.8)}
        val ir=Random(SEED+1)
        val initial=DoubleArray(N){ir.nextDouble(-0.2,0.2)}
        val aFrames=buildFrames(Mode.A_ZERO,fields)
        val raw=aFrames.map{it.apply(truth)}
        val models=listOf(
            SystemModel(Mode.A_ZERO,aFrames,raw),
            SystemModel(Mode.B_CLAMPED,buildFrames(Mode.B_CLAMPED,fields),raw),
            SystemModel(Mode.C_INTERIOR,buildFrames(Mode.C_INTERIOR,fields),raw)
        )
        assertEquals(3840,models[0].measurements)
        assertEquals(3840,models[1].measurements)
        assertEquals(3300,models[2].measurements)

        val pr=Random(SEED+2)
        val px=DoubleArray(N){pr.nextDouble(-1.0,1.0)}
        val py=DoubleArray(LR_W*LR_H){pr.nextDouble(-1.0,1.0)}
        val parity=mutableMapOf<Mode,List<Double>>()
        for(m in models){
            val errors=m.frames.indices.map{m.parityError(it,px,py)}
            assertTrue("${m.mode} frame adjoint errors=$errors",errors.maxOrNull()!!<5e-11)
            val other=DoubleArray(N){pr.nextDouble(-1.0,1.0)}
            val hx=m.normal(px); val hy=m.normal(other)
            val lhs=dot(px,hy); val rhs=dot(hx,other)
            assertTrue("${m.mode} H symmetry",abs(lhs-rhs)/max(1.0,max(abs(lhs),abs(rhs)))<1e-10)
            assertTrue("${m.mode} H PSD",dot(px,hx)>=-1e-9)
            assertTrue("${m.mode} deterministic normal",m.normal(px).contentEquals(hx))
            parity[m.mode]=errors
        }

        val ranks=mutableMapOf<Mode,RankResult>()
        val weaks=mutableMapOf<Mode,Weak>()
        for(m in models){
            val rank=rankSweep(m)
            val weak=blockLobpcgWeakSubspace(m,fields,rank.lambdaMax)
            assertTrue("${m.mode} finite low eigenvalues",weak.values.all{it.isFinite()})
            assertTrue("${m.mode} finite Ritz residuals",weak.residuals.all{it.isFinite()})
            assertTrue("${m.mode} finite relative Ritz residuals",weak.relativeResiduals.all{it.isFinite()})
            assertTrue("${m.mode} finite operator-scale residuals",weak.operatorScaledResiduals.all{it.isFinite()})
            assertTrue("${m.mode} operator-scaled Ritz residual criterion",weak.ritzResidualCriteriaMetKPlusOne)
            assertTrue("${m.mode} residual/gap ratio is not NaN",!weak.targetSubspaceResidualToGapRatio.isNaN())
            assertTrue("${m.mode} finite eigengaps",weak.lowerGap.isFinite()&&weak.upperGap.isFinite())
            ranks[m.mode]=rank
            weaks[m.mode]=weak
        }


        val cModel = models.single { it.mode == Mode.C_INTERIOR }
        val cWeak = weaks.getValue(Mode.C_INTERIOR)
        val cDeflated = deflatedNullspaceDiagnostic(
            cModel, fields, cWeak.vectors, cWeak.values, cWeak.residuals,
            ranks.getValue(Mode.C_INTERIOR).lambdaMax
        )
        val cMeasurementRows = measurementRows(Mode.C_INTERIOR, fields).flatten()
        val cGolubKahan = golubKahanDiagnostic(cMeasurementRows, N, steps = 256)
        val cThickRestartedGolubKahanExploratory = thickRestartedGolubKahanDiagnosticCore(
            cMeasurementRows, N, initialKrylovPairs = 72, restartCount = 5,
            retainedPairs = 12, reportedWeakPairs = 8,
            invariantFailurePolicy = RestartInvariantFailurePolicy.EXPLORATORY_NON_FATAL
        )
        assertEquals("exploratory telemetry must be explicitly non-gating",
            "EXPLORATORY_NOT_GATE_3", cThickRestartedGolubKahanExploratory.executionMode)
        assertTrue("exploratory run must retain observed invariant failures as telemetry",
            cThickRestartedGolubKahanExploratory.exploratoryInvariantFailures.isNotEmpty())
        assertTrue("exploratory weakest Ritz pairs must retain both residual sides",
            cThickRestartedGolubKahanExploratory.iterations.all { step ->
                step.smallestRitzPairs.size == 8 && step.smallestRitzPairs.all { pair ->
                    pair.leftResidualNorm.isFinite() && pair.rightResidualNorm.isFinite() &&
                        pair.relativeTwoSidedResidual.isFinite()
                }
            })
        assertTrue("all six projections must retain frozen innovation data for exactly twelve pairs",
            cThickRestartedGolubKahanExploratory.iterations.all { step ->
                val frozen = step.frozenBasisInnovationAudit.pairTraces
                frozen.size == 12 &&
                    frozen.map { it.retainedPairIndex } == (0 until 12).toList() &&
                    frozen.all { pair ->
                        pair.frozenLeftInnovationFraction.isFinite() &&
                            pair.frozenRightInnovationFraction.isFinite()
                    }
            })
        assertTrue("raw and projected left residual Gram/correlation matrices and spectra must cover all twelve columns",
            cThickRestartedGolubKahanExploratory.iterations.all { step ->
                val audit = step.frozenBasisInnovationAudit
                val matrices = listOf(
                    audit.rawLeftResidualGramMatrix,
                    audit.rawLeftResidualCorrelationMatrix,
                    audit.leftResidualGramMatrix,
                    audit.leftResidualCorrelationMatrix
                )
                val matricesValid = matrices.all { matrix ->
                    matrix.size == 12 && matrix.all { row -> row.size == 12 && row.all { it.isFinite() } } &&
                        matrix.indices.all { i ->
                            matrix.indices.all { j ->
                                abs(matrix[i][j] - matrix[j][i]) <=
                                    1e-10 * max(1.0, max(abs(matrix[i][j]), abs(matrix[j][i])))
                            }
                        }
                }
                val spectra = listOf(audit.rawLeftResidualSpectrum, audit.frozenLeftInnovationSpectrum)
                val spectraValid = spectra.all { spectrum ->
                    spectrum.rowCount == audit.leftResidualRowCount &&
                        spectrum.columnCount == 12 &&
                        spectrum.singularValuesDescending.size == 12 &&
                        spectrum.singularValuesDescending.all { it.isFinite() && it >= 0.0 } &&
                        (1 until spectrum.singularValuesDescending.size).all { index ->
                            spectrum.singularValuesDescending[index - 1] >= spectrum.singularValuesDescending[index]
                        } &&
                        (spectrum.effectiveNumericalRank == null ||
                            spectrum.effectiveNumericalRank in 0..12) &&
                        (spectrum.rankSensitivityNumericalRanks == null ||
                            spectrum.rankSensitivityNumericalRanks.size == RANK_FACTORS.size)
                }
                matricesValid && spectraValid
            })
        assertTrue("five expansion restarts must align sequential innovation and paired-image survival by retained pair",
            cThickRestartedGolubKahanExploratory.iterations.dropLast(1).all { step ->
                step.correctionExpansionTrace.size == 12 &&
                    step.correctionExpansionTrace.map { it.retainedPairIndex } == (0 until 12).toList() &&
                    step.correctionExpansionTrace.all { trace ->
                        trace.frozenLeftInnovationFraction.isFinite() &&
                            trace.leftResidualInnovationFraction.isFinite() &&
                            trace.frozenRightInnovationFraction.isFinite() &&
                            trace.rightResidualInnovationFraction.isFinite() &&
                            trace.attempts.all { attempt ->
                                attempt.pairedImageNormBeforeOrthogonalization.isFinite() &&
                                    attempt.pairedImageInnovationNormAfterOrthogonalization.isFinite() &&
                                    attempt.pairedImageInnovationFraction.isFinite()
                            }
                    }
            })
        assertTrue("final projection must expose frozen innovations without inventing sequential expansion data",
            cThickRestartedGolubKahanExploratory.iterations.last().let { step ->
                step.frozenBasisInnovationAudit.pairTraces.size == 12 &&
                    step.correctionExpansionTrace.isEmpty() && !step.expansionAttempted
            })
        assertTrue("every candidate attempt must report signed coupling to all eight weakest Ritz pairs",
            cThickRestartedGolubKahanExploratory.iterations
                .flatMap { step -> step.correctionExpansionTrace.flatMap { it.attempts } }
                .all { attempt ->
                    val audit = attempt.candidateRitzCoupling
                    audit != null &&
                        audit.weakestRitzPairIndices.contentEquals(IntArray(8) { it }) &&
                        audit.rawLeftResidualCosines.size == 8 &&
                        audit.rawRightResidualCosines.size == 8 &&
                        audit.sourceCandidateCosines.size == 8 &&
                        audit.pairedImageBeforeMgsCosines.size == 8 &&
                        audit.pairedImageAfterMgsCosines.size == 8 &&
                        listOf(
                            audit.rawLeftResidualCosines, audit.rawRightResidualCosines,
                            audit.sourceCandidateCosines, audit.pairedImageBeforeMgsCosines,
                            audit.pairedImageAfterMgsCosines
                        ).all { values -> values.all { it == null || it.isFinite() } }
                })
        assertTrue("exploratory expansion counts must describe actual appended basis vectors",
            cThickRestartedGolubKahanExploratory.iterations.all { step ->
                step.actualLeftVectorsAppended >= 0 && step.actualRightVectorsAppended >= 0 &&
                    step.preparedLeftBasisSize >= 0 && step.preparedRightBasisSize >= 0 &&
                    step.actualLeftVectorsAppended == step.appendedCorrectionPairs &&
                    step.actualRightVectorsAppended == step.appendedCorrectionPairs
            })
        assertTrue("final restart must be a projection-only pass, not a failed candidate expansion",
            cThickRestartedGolubKahanExploratory.iterations.last().let { step ->
                !step.expansionAttempted && step.candidateAttemptCount == 0 &&
                    step.terminationReason == "FINAL_PROJECTION_NO_EXPANSION_ATTEMPT" &&
                    step.expansionOutcome == "NOT_RUN_FINAL_PROJECTION"
            })
        assertTrue("non-final restarts must classify candidate attempts and termination",
            cThickRestartedGolubKahanExploratory.iterations.dropLast(1).all { step ->
                step.expansionAttempted && step.candidateAttemptCount ==
                    step.acceptedCandidateAttemptCount + step.rejectedCandidateAttemptCount &&
                    step.terminationReason in setOf(
                        "ZERO_ACCEPTED_EXPANSION_PAIRS", "CONTINUE_AFTER_ACCEPTED_EXPANSION"
                    )
            })
        val exploratoryRestartJson = cThickRestartedGolubKahanExploratory.iterations.joinToString(
            prefix = "[", postfix = "]"
        ) { step ->
            val weakest = step.smallestRitzPairs.joinToString(prefix = "[", postfix = "]") { pair ->
                "{\"singularValueRitz\":${jnum(pair.singularValueRitz)}," +
                    "\"leftResidualNorm\":${jnum(pair.leftResidualNorm)}," +
                    "\"rightResidualNorm\":${jnum(pair.rightResidualNorm)}," +
                    "\"relativeTwoSidedResidual\":${jnum(pair.relativeTwoSidedResidual)}}"
            }
            val retainedPairInnovationDiagnostics =
                step.frozenBasisInnovationAudit.pairTraces.joinToString(
                    prefix = "[", postfix = "]"
                ) { frozen ->
                    val sequential = step.correctionExpansionTrace.singleOrNull {
                        it.retainedPairIndex == frozen.retainedPairIndex
                    }
                    val attempts = sequential?.attempts?.joinToString(
                        prefix = "[", postfix = "]"
                    ) { attempt ->
                        "{\"sourceSide\":${jstr(attempt.sourceSide)}," +
                            "\"pairedImageNormBeforeOrthogonalization\":" +
                                "${jnum(attempt.pairedImageNormBeforeOrthogonalization)}," +
                            "\"pairedImageInnovationNormAfterOrthogonalization\":" +
                                "${jnum(attempt.pairedImageInnovationNormAfterOrthogonalization)}," +
                            "\"pairedImageInnovationFraction\":" +
                                "${jnum(attempt.pairedImageInnovationFraction)}," +
                            "\"pairedBasisOrthogonalityLeakage\":" +
                                "${jnum(attempt.pairedBasisOrthogonalityLeakage)}," +
                            "\"accepted\":${attempt.accepted}}"
                    } ?: "[]"
                    "{\"retainedPairIndex\":${frozen.retainedPairIndex}," +
                        "\"singularValueRitz\":${jnum(frozen.singularValueRitz)}," +
                        "\"rawLeftResidualNorm\":${jnum(frozen.rawLeftResidualNorm)}," +
                        "\"frozenLeftInnovationNorm\":${jnum(frozen.frozenLeftInnovationNorm)}," +
                        "\"frozenLeftInnovationFraction\":${jnum(frozen.frozenLeftInnovationFraction)}," +
                        "\"sequentialLeftInnovationNorm\":" +
                            (sequential?.leftResidualInnovationNorm?.let { jnum(it) } ?: "null") + "," +
                        "\"sequentialLeftInnovationFraction\":" +
                            (sequential?.leftResidualInnovationFraction?.let { jnum(it) } ?: "null") + "," +
                        "\"rawRightResidualNorm\":${jnum(frozen.rawRightResidualNorm)}," +
                        "\"frozenRightInnovationNorm\":${jnum(frozen.frozenRightInnovationNorm)}," +
                        "\"frozenRightInnovationFraction\":${jnum(frozen.frozenRightInnovationFraction)}," +
                        "\"sequentialRightInnovationNorm\":" +
                            (sequential?.rightResidualInnovationNorm?.let { jnum(it) } ?: "null") + "," +
                        "\"sequentialRightInnovationFraction\":" +
                            (sequential?.rightResidualInnovationFraction?.let { jnum(it) } ?: "null") + "," +
                        "\"sequentialExpansionAvailable\":${sequential != null}," +
                        "\"candidateAttempts\":$attempts}"
                }
            val candidateCouplings = step.correctionExpansionTrace.flatMap { trace ->
                trace.attempts.map { attempt ->
                    val auditJson = attempt.candidateRitzCoupling?.let { audit ->
                        val indices = audit.weakestRitzPairIndices.joinToString(prefix = "[", postfix = "]")
                        "{\"weakestRitzPairIndices\":$indices," +
                            "\"sourceCandidateSide\":${jstr(audit.sourceCandidateSide)}," +
                            "\"pairedImageSide\":${jstr(audit.pairedImageSide)}," +
                            "\"rawLeftResidualCosines\":${jnullablearr(audit.rawLeftResidualCosines)}," +
                            "\"rawRightResidualCosines\":${jnullablearr(audit.rawRightResidualCosines)}," +
                            "\"sourceCandidateCosines\":${jnullablearr(audit.sourceCandidateCosines)}," +
                            "\"pairedImageBeforeMgsCosines\":${jnullablearr(audit.pairedImageBeforeMgsCosines)}," +
                            "\"pairedImageAfterMgsCosines\":${jnullablearr(audit.pairedImageAfterMgsCosines)}}"
                    } ?: "null"
                    "{\"retainedPairIndex\":${trace.retainedPairIndex}," +
                        "\"sourceSide\":${jstr(attempt.sourceSide)}," +
                        "\"accepted\":${attempt.accepted}," +
                        "\"ritzCoupling\":$auditJson}"
                }
            }.joinToString(prefix = "[", postfix = "]")
            "{\"restart\":${step.restart},\"projectedDimension\":${step.projectedDimension}," +
                "\"actualLeftVectorsAppended\":${step.actualLeftVectorsAppended}," +
                "\"actualRightVectorsAppended\":${step.actualRightVectorsAppended}," +
                "\"preparedLeftBasisSize\":${step.preparedLeftBasisSize}," +
                "\"preparedRightBasisSize\":${step.preparedRightBasisSize}," +
                "\"expansionAttempted\":${step.expansionAttempted}," +
                "\"candidateAttemptCount\":${step.candidateAttemptCount}," +
                "\"acceptedCandidateAttemptCount\":${step.acceptedCandidateAttemptCount}," +
                "\"rejectedCandidateAttemptCount\":${step.rejectedCandidateAttemptCount}," +
                "\"retainedPairsWithoutCandidateAttempt\":${step.retainedPairsWithoutCandidateAttempt}," +
                "\"expansionOutcome\":${jstr(step.expansionOutcome)}," +
                "\"terminationReason\":${jstr(step.terminationReason)}," +
                "\"previousRightCorrectionRetainedProjectionFraction\":" +
                    (step.previousRightCorrectionRetainedProjectionFraction?.let { jnum(it) } ?: "null") + "," +
                "\"previousRightCorrectionRetainedComplementNorm\":" +
                    (step.previousRightCorrectionRetainedComplementNorm?.let { jnum(it) } ?: "null") + "," +
                "\"previousRightCorrectionRetainedComplementFraction\":" +
                    (step.previousRightCorrectionRetainedComplementFraction?.let { jnum(it) } ?: "null") + "," +
                "\"acceptedRightCorrectionRetainedProjectionFraction\":" +
                    (step.acceptedRightCorrectionRetainedProjectionFraction?.let { jnum(it) } ?: "null") + "," +
                "\"acceptedRightCorrectionRetainedComplementNorm\":" +
                    (step.acceptedRightCorrectionRetainedComplementNorm?.let { jnum(it) } ?: "null") + "," +
                "\"acceptedRightCorrectionRetainedComplementFraction\":" +
                    (step.acceptedRightCorrectionRetainedComplementFraction?.let { jnum(it) } ?: "null") + "," +
                "\"maximumRelativeChangeFromPreviousRestart\":" +
                (step.maximumRelativeChangeFromPreviousRestart?.let { jnum(it) } ?: "null") +
                ",\"candidateToWeakestRitzCoupling\":$candidateCouplings" +
                ",\"retainedPairInnovationDiagnostics\":" +
                retainedPairInnovationDiagnostics + ",\"ritzContinuity\":" +
                (step.ritzContinuityAudit?.let { audit ->
                    fun sideJson(side: RitzContinuitySideAudit): String {
                        val indices = side.bestMatchPreviousIndices.joinToString(prefix = "[", postfix = "]")
                        val reason = side.unavailableReason?.let { jstr(it) } ?: "null"
                        return """{"available":${side.available},"unavailableReason":$reason,"bestMatchPreviousIndices":$indices,"bestMatchAbsoluteOverlaps":${jarr(side.bestMatchAbsoluteOverlaps.asIterable())},"principalAngleCosines":${jarr(side.principalAngleCosines.asIterable())},"principalAnglesRadians":${jarr(side.principalAnglesRadians.asIterable())},"pairSubspaceDelta":${jarr(side.pairSubspaceDelta.asIterable())}}"""
                    }
                    """{"previousRestart":${audit.previousRestart},"currentRestart":${audit.currentRestart},"fixedSubspaceDimension":${audit.fixedSubspaceDimension},"valueMovementLabel":${jstr(audit.valueMovementLabel)},"left":${sideJson(audit.left)},"right":${sideJson(audit.right)}}"""
                } ?: "null") +
                ",\"weakestRitzPairs\":$weakest}"
        }
        exploratoryTelemetryJson =
            "{\"executionMode\":\"EXPLORATORY_NOT_GATE_3\"," +
                "\"invariantFailures\":[" +
                cThickRestartedGolubKahanExploratory.exploratoryInvariantFailures.joinToString(",") {
                    jsonDiagnosticString(it)
                } + "],\"restarts\":$exploratoryRestartJson}"
        println("SR_ABC_3072_EXPLORATORY_NOT_GATE_3=$exploratoryRestartJson")
        println("SR_ABC_3072_EXPLORATORY_INVARIANT_FAILURE_COUNT=" +
            cThickRestartedGolubKahanExploratory.exploratoryInvariantFailures.size)

        val cThickRestartedGolubKahan = thickRestartedGolubKahanDiagnostic(
            cMeasurementRows, N, initialKrylovPairs = 72, restartCount = 5,
            retainedPairs = 12, reportedWeakPairs = 8
        )
        assertEquals("C thick-restarted measurement-row count", 3300, cThickRestartedGolubKahan.rows)
        assertEquals("C thick-restarted latent-column count", N, cThickRestartedGolubKahan.columns)
        assertTrue("C compatible left-start and row-space invariant",
            cThickRestartedGolubKahan.initialCompatibleLeftVectorNorm > 0.0 &&
                cThickRestartedGolubKahan.rowSpacePreservedByConstruction)
        assertTrue("C thick-restarted bases must remain orthogonal",
            cThickRestartedGolubKahan.maximumBasisOrthogonalityLeakage < 1e-8)
        assertTrue("C thick-restarted method must complete at least one restart",
            cThickRestartedGolubKahan.actualRestarts >= 1)
        assertTrue("C thick-restarted history must contain multiple projections",
            cThickRestartedGolubKahan.iterations.size >= 2)
        assertEquals("C thick-restarted diagnostic reports eight weakest pairs", 8,
            cThickRestartedGolubKahan.iterations.last().smallestRitzPairs.size)
        assertTrue("C thick-restarted values, residuals and expansion trace must be finite",
            cThickRestartedGolubKahan.iterations.all { step ->
                step.smallestRitzPairs.all { pair ->
                    pair.singularValueRitz.isFinite() && pair.singularValueRitz > 0.0 &&
                        pair.leftResidualNorm.isFinite() && pair.rightResidualNorm.isFinite() &&
                        pair.relativeTwoSidedResidual.isFinite()
                } && step.correctionExpansionTrace.all { trace ->
                    trace.singularValueRitz.isFinite() &&
                        trace.rawLeftResidualNorm.isFinite() &&
                        trace.leftResidualInnovationNorm.isFinite() &&
                        trace.leftResidualInnovationFraction.isFinite() &&
                        trace.rawRightResidualNorm.isFinite() &&
                        trace.rightResidualInnovationNorm.isFinite() &&
                        trace.rightResidualInnovationFraction.isFinite() &&
                        trace.attempts.all { attempt ->
                            attempt.sourceResidualInnovationNorm.isFinite() &&
                                attempt.pairedImageNormBeforeOrthogonalization.isFinite() &&
                                attempt.pairedImageInnovationNormAfterOrthogonalization.isFinite() &&
                                attempt.pairedImageInnovationFraction.isFinite() &&
                                attempt.pairedBasisOrthogonalityLeakage.isFinite()
                        }
                } && (step.maximumRelativeChangeFromPreviousRestart == null ||
                    step.maximumRelativeChangeFromPreviousRestart.isFinite())
            })
        assertTrue("C each restart must trace all retained correction candidates",
            cThickRestartedGolubKahan.iterations
                .filter { it.correctionExpansionTrace.isNotEmpty() }
                .all { it.correctionExpansionTrace.size == 12 })
        assertTrue("C shared basis auditor must cover all five checkpoints and both operator sides",
            cThickRestartedGolubKahan.iterations.all { step ->
                val checkpoints = step.basisCheckpointAudits.map { it.checkpoint }
                val required = listOf(
                    "KRYLOV_BASIS_AUGMENTATION",
                    "PROJECTED_BIDIAGONALIZATION_AND_SVD",
                    "RITZ_VECTOR_SELECTION_AND_ORDERING",
                    "RETAINED_12_SMALLEST_RITZ_PAIRS"
                )
                checkpoints.containsAll(required) &&
                    (("NEXT_RESTART_SUBSPACE_RECONSTRUCTION" in checkpoints) ==
                        (step.appendedCorrectionPairs > 0)) &&
                    step.basisCheckpointAudits.all { checkpoint ->
                        checkpoint.left.originalRowCount == 3300 &&
                            checkpoint.right.originalRowCount == N &&
                            checkpoint.left.originalColumnCount > 0 &&
                            checkpoint.right.originalColumnCount > 0 &&
                            checkpoint.left.fixedTolerance.isFinite() &&
                            checkpoint.right.fixedTolerance.isFinite() &&
                            checkpoint.left.preOrthogonalityDefectFrobenius.isFinite() &&
                            checkpoint.left.postOrthogonalityDefectFrobenius.isFinite() &&
                            checkpoint.right.preOrthogonalityDefectFrobenius.isFinite() &&
                            checkpoint.right.postOrthogonalityDefectFrobenius.isFinite() &&
                            checkpoint.left.rankDropCount == checkpoint.left.preCleaningRank - checkpoint.left.postCleaningRank &&
                            checkpoint.right.rankDropCount == checkpoint.right.preCleaningRank - checkpoint.right.postCleaningRank &&
                            checkpoint.left.rankCollapsedToZero ==
                                (checkpoint.left.preCleaningRank > 0 && checkpoint.left.postCleaningRank == 0) &&
                            checkpoint.right.rankCollapsedToZero ==
                                (checkpoint.right.preCleaningRank > 0 && checkpoint.right.postCleaningRank == 0) &&
                            checkpoint.left.rankIncreaseAnomaly == (checkpoint.left.rankDropCount < 0) &&
                            checkpoint.right.rankIncreaseAnomaly == (checkpoint.right.rankDropCount < 0)
                    }
            })
        assertTrue("C retained/discarded overlap metrics must be finite and dimensionally consistent",
            cThickRestartedGolubKahan.iterations.all { step ->
                val overlap = step.retainedDiscardedOverlapAudit
                val retainedCheckpoint = step.basisCheckpointAudits.single {
                    it.checkpoint == "RETAINED_12_SMALLEST_RITZ_PAIRS"
                }
                listOf(
                    overlap.left to retainedCheckpoint.left.postCleaningRank,
                    overlap.right to retainedCheckpoint.right.postCleaningRank
                ).all { (side, expectedRetainedRank) ->
                    side.retainedRank == expectedRetainedRank && side.discardedRank >= 0 &&
                        side.crossGram.size == side.retainedRank &&
                        side.crossGram.all { it.size == side.discardedRank } &&
                        side.alignmentSingularValues.all { it.isFinite() && it >= 0.0 } &&
                        side.etaAlignment.isFinite() && side.etaResidual.isFinite() &&
                        side.principalAnglesRadians.size == side.retainedRank &&
                        side.principalAnglesRadians.all { it.isFinite() && it in 0.0..(Math.PI / 2.0 + 1e-12) } &&
                        (side.referenceNormSquared == null || side.referenceNormSquared.isFinite()) &&
                        (side.retainedReferenceEnergy == null || side.retainedReferenceEnergy.isFinite()) &&
                        (side.discardedReferenceEnergy == null || side.discardedReferenceEnergy.isFinite())
                } && !overlap.energiesAreAdditive
            })
        assertTrue("C frozen-basis audit must independently trace all 12 retained pairs",
            cThickRestartedGolubKahan.iterations.all {
                val audit = it.frozenBasisInnovationAudit
                audit.pairTraces.size == 12 &&
                    audit.pairTraces.all { pair ->
                        pair.singularValueRitz.isFinite() &&
                            pair.rawLeftResidualNorm.isFinite() &&
                            pair.frozenLeftInnovationNorm.isFinite() &&
                            pair.frozenLeftInnovationFraction.isFinite() &&
                            pair.rawRightResidualNorm.isFinite() &&
                            pair.frozenRightInnovationNorm.isFinite() &&
                            pair.frozenRightInnovationFraction.isFinite()
                    } &&
                    audit.maximumFrozenLeftProjectionLeakage.isFinite() &&
                    audit.maximumFrozenRightProjectionLeakage.isFinite()
            })
        assertTrue("C frozen raw and innovation columns must preserve paired 3300x12 / 3072x12 shapes",
            cThickRestartedGolubKahan.iterations.all { step ->
                val audit = step.frozenBasisInnovationAudit
                audit.columnAlignmentVerified &&
                    audit.leftResidualRowCount == 3300 && audit.rightResidualRowCount == N &&
                    audit.residualColumnCount == 12 && audit.retainedPairIndices == (0 until 12).toList() &&
                    audit.leftResidualColumns.size == 12 &&
                    audit.leftResidualColumns.all { it.size == 3300 } &&
                    audit.rightResidualColumns.size == 12 &&
                    audit.rightResidualColumns.all { it.size == N } &&
                    audit.frozenLeftInnovationColumns.size == 12 &&
                    audit.frozenLeftInnovationColumns.all { it.size == 3300 } &&
                    audit.frozenRightInnovationColumns.size == 12 &&
                    audit.frozenRightInnovationColumns.all { it.size == N }
            })
        assertTrue("C joint residual SVD must report convergence independently of dominant-mode uniqueness",
            cThickRestartedGolubKahan.iterations.all { step ->
                val joint = step.frozenBasisInnovationAudit.jointResidualSvdReference
                joint.svdSweeps > 0 && joint.leadingSingularValue.isFinite() &&
                    joint.leadingSingularValue >= 0.0 &&
                    (joint.secondSingularValue == null || joint.secondSingularValue.isFinite()) &&
                    (joint.leadingSingularValueGap == null || joint.leadingSingularValueGap.isFinite()) &&
                    joint.leadingModeExplainedEnergyShare.isFinite() &&
                    joint.uniquenessTolerance.isFinite() &&
                    joint.leftReference.size == 3300 && joint.sharedCoefficients.size == 12 &&
                    joint.signLockPivotIndex in 0 until 3300 &&
                    joint.reconstructionResidualFrobenius.isFinite()
            })
        assertTrue("C paired right reference must be dimension-checked and norm-guarded",
            cThickRestartedGolubKahan.iterations.all { step ->
                val joint = step.frozenBasisInnovationAudit.jointResidualSvdReference
                joint.pairedRightDimensionVerified &&
                    joint.pairedRightImageNorm.isFinite() && joint.pairedRightGuardNorm.isFinite() &&
                    joint.rightReferenceAboveSignalFloor ==
                        (joint.pairedRightImageNorm > step.frozenBasisInnovationAudit.correlationNormFloor) &&
                    if (joint.pairedRightDegenerateNorm) {
                        joint.pairedRightReference == null && joint.pairedRightPhaseAlignment == null
                    } else {
                        joint.pairedRightReference != null &&
                            joint.pairedRightReference.size == N &&
                            abs(norm(joint.pairedRightReference) - 1.0) < 1e-8 &&
                            joint.pairedRightPhaseAlignment != null &&
                            abs(joint.pairedRightPhaseAlignment - 1.0) < 1e-8
                    }
            })
        assertTrue("C frozen-basis matrices must be 12 by 12",
            cThickRestartedGolubKahan.iterations.all { step ->
                val audit = step.frozenBasisInnovationAudit
                audit.leftResidualGramMatrix.size == 12 &&
                    audit.leftResidualGramMatrix.all { it.size == 12 } &&
                    audit.leftResidualCorrelationMatrix.size == 12 &&
                    audit.leftResidualCorrelationMatrix.all { it.size == 12 } &&
                    audit.rightResidualGramMatrix.size == 12 &&
                    audit.rightResidualGramMatrix.all { it.size == 12 } &&
                    audit.rightResidualCorrelationMatrix.size == 12 &&
                    audit.rightResidualCorrelationMatrix.all { it.size == 12 } &&
                    audit.leftResidualGramMatrix.all { row -> row.all { it.isFinite() } } &&
                    audit.rightResidualGramMatrix.all { row -> row.all { it.isFinite() } } &&
                    audit.leftResidualCorrelationMatrix.all { row -> row.all { it.isFinite() || it.isNaN() } } &&
                    audit.rightResidualCorrelationMatrix.all { row -> row.all { it.isFinite() || it.isNaN() } }
            })
        assertEquals("C Golub-Kahan measurement-row count", 3300, cGolubKahan.rows)
        assertEquals("C Golub-Kahan latent-column count", N, cGolubKahan.columns)
        assertEquals("C Golub-Kahan iteration count", 256, cGolubKahan.steps)
        assertTrue("C Golub-Kahan bases must remain numerically orthogonal",
            cGolubKahan.maximumBasisOrthogonalityLeakage < 1e-8)
        assertTrue("C projected core must retain bidiagonal structure",
            cGolubKahan.projectedCoreOffBidiagonalRelativeFrobenius < 1e-8)
        assertTrue("C projected-core one-sided Jacobi SVD must converge",
            cGolubKahan.oneSidedJacobiConverged)
        assertEquals("C must report eight weakest projected singular Ritz pairs",
            8, cGolubKahan.smallestRitzPairs.size)
        assertTrue("C projected singular Ritz values and residuals must be finite",
            cGolubKahan.smallestRitzPairs.all {
                it.singularValueRitz.isFinite() && it.singularValueRitz > 0.0 &&
                    it.leftResidualNorm.isFinite() && it.rightResidualNorm.isFinite() &&
                    it.relativeTwoSidedResidual.isFinite()
            })
        assertEquals("C must retain all nine locked Ritz vectors", K + 1, cDeflated.lockedModeCount)
        assertEquals("All nine C candidates must clear strict residual/scale bounds",
            K + 1, cDeflated.lockedConfirmedLowerBound)
        assertTrue("C locked Ritz vectors must be linearly independent",
            cDeflated.lockedGramMinimumEigenvalue > 0.99)
        assertTrue("C locked Ritz Gram matrix must remain orthogonal",
            cDeflated.maxLockedOffDiagonal < 1e-8 && cDeflated.maxLockedDiagonalError < 1e-8)
        assertTrue("C locked subspace residual must remain finite",
            cDeflated.lockedSubspaceResidualFrobenius.isFinite())
        assertTrue("C K=8 boundary must lie inside the nine-mode near-zero cluster",
            cDeflated.k8BoundaryInsideLockedNearZeroCluster)
        assertEquals("C structural graph observation-row count",3300,
            cDeflated.structuralRankCheck.rows)
        assertEquals("C structural graph latent-column count",N,
            cDeflated.structuralRankCheck.columns)
        assertTrue("C maximum matching must be certified by an equal-size minimum vertex cover",
            cDeflated.structuralRankCheck.vertexCoverCoversEveryEdge &&
                cDeflated.structuralRankCheck.minimumVertexCoverSize ==
                    cDeflated.structuralRankCheck.structuralRank)
        assertTrue("C sparse structure must establish a substantial nullity lower bound",
            cDeflated.structuralRankCheck.structuralNullityLowerBound >= 200)
        assertTrue("Sparse A^T A must agree with the matrix-free normal operator",
            cDeflated.structuralRankCheck.sparseNormalParityMaximumRelativeError < 1e-10)
        assertTrue("C sparse structure must contain nonzero and zero columns",
            cDeflated.structuralRankCheck.nonzeroEntries > 0 &&
                cDeflated.structuralRankCheck.zeroColumns in 1 until N)
        assertEquals("C matched minor dimension must equal structural rank",
            cDeflated.structuralRankCheck.structuralRank,
            cDeflated.structuralRankCheck.modularRankCertificate.minorDimension)
        assertTrue("C modular rank must certify the structural ceiling over two odd primes",
            cDeflated.structuralRankCheck.modularRankCertificate.exactRankCertified &&
                cDeflated.structuralRankCheck.modularRankCertificate.primeResults.size == 2 &&
                cDeflated.structuralRankCheck.modularRankCertificate.primeResults.all {
                    it.rank == it.dimension && it.dimension ==
                        cDeflated.structuralRankCheck.structuralRank
                })
        assertTrue("Deflated projection must be idempotent",
            cDeflated.projectionIdempotenceRelativeError < 1e-10)
        assertTrue("P H P must remain symmetric",
            cDeflated.projectedSymmetryRelativeError < 1e-10)
        assertTrue("P H P must remain positive semidefinite within tolerance",
            cDeflated.projectedPsdRayleigh >= -1e-10)
        assertTrue("C deflated Lanczos must remain orthogonal to locked modes",
            cDeflated.maxDeflatedBasisLeakage < 1e-8)
        assertTrue("Deflated block LOBPCG values must be finite",
            cDeflated.deflatedLobpcg.values.all { it.isFinite() })
        assertTrue("Deflated block LOBPCG residuals must be finite",
            cDeflated.deflatedLobpcg.residuals.all { it.isFinite() })
        assertTrue("Deflated block LOBPCG vectors must remain orthogonal to locked modes",
            cDeflated.deflatedLobpcgMaximumLockedLeakage < 1e-8)
        assertTrue("Deflated complement Ritz vectors must remain mutually orthogonal",
            cDeflated.deflatedComplementGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.deflatedComplementGramMaximumDiagonalError < 1e-8)
        assertTrue("Full-H complementary Ritz residual checks must be finite",
            cDeflated.deflatedLobpcgFullHChecks.all {
                it.eigenvalue.isFinite() && it.residual.isFinite() &&
                    it.operatorScaledResidual.isFinite()
            })
        assertEquals("C second-stage lock must contain 18 independent candidates",
            2 * (K + 1), cDeflated.cumulativeLockedModeCount)
        assertTrue("C cumulative locked Gram matrix must be orthonormal",
            cDeflated.cumulativeLockedGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.cumulativeLockedGramMaximumDiagonalError < 1e-8)
        assertTrue("Second-stage deflated LOBPCG values and residuals must be finite",
            cDeflated.secondDeflatedLobpcg.values.all { it.isFinite() } &&
                cDeflated.secondDeflatedLobpcg.residuals.all { it.isFinite() })
        assertTrue("Second-stage complement must remain orthogonal to the 18 locked modes",
            cDeflated.secondDeflatedLobpcgMaximumLockedLeakage < 1e-8)
        assertTrue("Second-stage complement vectors must remain mutually orthogonal",
            cDeflated.secondComplementGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.secondComplementGramMaximumDiagonalError < 1e-8)
        assertTrue("Second-stage full-H residual checks must be finite",
            cDeflated.secondDeflatedLobpcgFullHChecks.all {
                it.eigenvalue.isFinite() && it.residual.isFinite() &&
                    it.operatorScaledResidual.isFinite()
            })
        assertTrue("C cumulative locked-subspace residual must be finite",
            cDeflated.cumulativeLockedSubspaceResidualFrobenius.isFinite())
        assertTrue("Second-stage SLQ basis must remain orthogonal to all 18 locked modes",
            cDeflated.secondDeflatedSlqMaximumLockedLeakage < 1e-8)
        assertEquals("C third-stage lock must contain 27 independent candidates",
            3 * (K + 1), cDeflated.thirdCumulativeLockedModeCount)
        assertTrue("C third-stage cumulative Gram matrix must remain orthonormal",
            cDeflated.thirdCumulativeLockedGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.thirdCumulativeLockedGramMaximumDiagonalError < 1e-8)
        assertTrue("C third-stage locked-subspace residual must be finite",
            cDeflated.thirdCumulativeLockedSubspaceResidualFrobenius.isFinite())
        assertTrue("Third-stage deflated LOBPCG Ritz values and residuals must be finite",
            cDeflated.thirdDeflatedLobpcg.values.all { it.isFinite() } &&
                cDeflated.thirdDeflatedLobpcg.residuals.all { it.isFinite() })
        assertTrue("Third-stage complement must remain orthogonal to the 27 locked modes",
            cDeflated.thirdDeflatedLobpcgMaximumLockedLeakage < 1e-8)
        assertTrue("Third-stage complement vectors must remain mutually orthogonal",
            cDeflated.thirdComplementGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.thirdComplementGramMaximumDiagonalError < 1e-8)
        assertTrue("Third-stage original-H residual checks must be finite",
            cDeflated.thirdDeflatedLobpcgFullHChecks.all {
                it.eigenvalue.isFinite() && it.residual.isFinite() &&
                    it.operatorScaledResidual.isFinite()
            })
        assertEquals("C fourth-stage lock must contain 36 independent candidates",
            4 * (K + 1), cDeflated.fourthCumulativeLockedModeCount)
        assertTrue("C fourth-stage cumulative Gram matrix must remain orthonormal",
            cDeflated.fourthCumulativeLockedGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.fourthCumulativeLockedGramMaximumDiagonalError < 1e-8)
        assertTrue("C fourth-stage locked-subspace residual must be finite",
            cDeflated.fourthCumulativeLockedSubspaceResidualFrobenius.isFinite())
        assertTrue("Fourth-stage deflated LOBPCG Ritz values and residuals must be finite",
            cDeflated.fourthDeflatedLobpcg.values.all { it.isFinite() } &&
                cDeflated.fourthDeflatedLobpcg.residuals.all { it.isFinite() })
        assertTrue("Fourth-stage complement must remain orthogonal to the 36 locked modes",
            cDeflated.fourthDeflatedLobpcgMaximumLockedLeakage < 1e-8)
        assertTrue("Fourth-stage complement vectors must remain mutually orthogonal",
            cDeflated.fourthComplementGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.fourthComplementGramMaximumDiagonalError < 1e-8)
        assertTrue("Fourth-stage original-H residual checks must be finite",
            cDeflated.fourthDeflatedLobpcgFullHChecks.all {
                it.eigenvalue.isFinite() && it.residual.isFinite() &&
                    it.operatorScaledResidual.isFinite()
            })
        assertTrue("Third-stage SLQ basis must remain orthogonal to all 27 locked modes",
            cDeflated.thirdDeflatedSlqMaximumLockedLeakage < 1e-8)
        assertEquals("C fifth-stage lock must contain 45 independent candidates",
            5 * (K + 1), cDeflated.fifthCumulativeLockedModeCount)
        assertTrue("C fifth-stage cumulative Gram matrix must remain orthonormal",
            cDeflated.fifthCumulativeLockedGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.fifthCumulativeLockedGramMaximumDiagonalError < 1e-8)
        assertTrue("C fifth-stage locked-subspace residual must be finite",
            cDeflated.fifthCumulativeLockedSubspaceResidualFrobenius.isFinite())
        assertTrue("Fifth-stage deflated LOBPCG Ritz values and residuals must be finite",
            cDeflated.fifthDeflatedLobpcg.values.all { it.isFinite() } &&
                cDeflated.fifthDeflatedLobpcg.residuals.all { it.isFinite() })
        assertTrue("Fifth-stage complement must remain orthogonal to the 45 locked modes",
            cDeflated.fifthDeflatedLobpcgMaximumLockedLeakage < 1e-8)
        assertTrue("Fifth-stage complement vectors must remain mutually orthogonal",
            cDeflated.fifthComplementGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.fifthComplementGramMaximumDiagonalError < 1e-8)
        assertTrue("Fifth-stage original-H residual checks must be finite",
            cDeflated.fifthDeflatedLobpcgFullHChecks.all {
                it.eigenvalue.isFinite() && it.residual.isFinite() &&
                    it.operatorScaledResidual.isFinite()
            })
        assertTrue("Fourth-stage SLQ basis must remain orthogonal to all 36 locked modes",
            cDeflated.fourthDeflatedSlqMaximumLockedLeakage < 1e-8)
        assertEquals("Combined deterministic Rayleigh check must evaluate all 54 candidates",
            54, cDeflated.combined54Check.basisCount)
        assertTrue("Combined 54-vector Gram matrix must prove numerical independence",
            cDeflated.combined54Check.gramMinimumEigenvalue > 0.99)
        assertTrue("Combined 54-vector Gram matrix must remain orthonormal",
            cDeflated.combined54Check.gramMaximumDiagonalError < 1e-8 &&
                cDeflated.combined54Check.gramMaximumOffDiagonal < 1e-8)
        assertTrue("Combined 54-vector Rayleigh compression eigenvalues must be finite",
            cDeflated.combined54Check.compressionEigenvalues.all { it.isFinite() })
        assertTrue("Combined 54-vector Rayleigh compression must remain PSD within tolerance",
            cDeflated.combined54Check.compressionEigenvalues.minOrNull()!! >= -1e-10)
        assertTrue("Combined 54-vector invariant-subspace residual must be finite and bounded",
            cDeflated.combined54Check.residualFrobenius.isFinite() &&
                cDeflated.combined54Check.residualFrobenius < 1e-7)
        assertTrue("Combined 54-vector operator-scaled subspace residual must be finite",
            cDeflated.combined54Check.residualRelativeToOperatorScale.isFinite())
        assertTrue("The next complementary LOBPCG block must meet its Ritz residual criteria",
            cDeflated.combined54Check.nextComplement.ritzResidualCriteriaMetKPlusOne)
        assertTrue("The next complementary block must remain orthogonal to all 54 locked vectors",
            cDeflated.combined54Check.nextComplementMaximumLockedLeakage < 1e-8)
        assertTrue("The next complementary block must remain mutually orthogonal",
            cDeflated.combined54Check.nextComplementGramMaximumOffDiagonal < 1e-8 &&
                cDeflated.combined54Check.nextComplementGramMaximumDiagonalError < 1e-8)
        assertTrue("The next complementary block must pass original-H residual evaluation",
            cDeflated.combined54Check.nextComplementFullHChecks.all {
                it.eigenvalue.isFinite() && it.residual.isFinite() &&
                    it.operatorScaledResidual.isFinite()
            })

        val cg=mutableMapOf<Mode,CgResult>()
        for(m in models){
            val first=runCg(m,initial)
            val second=runCg(m,initial)
            assertEquals("${m.mode} deterministic trajectory",first.history,second.history)
            assertEquals("${m.mode} deterministic termination",first.termination,second.termination)
            assertTrue("${m.mode} objective decreased",first.history.last().objective<first.history.first().objective)
            assertTrue("${m.mode} gradient norm decreased",first.history.last().gradientNorm<first.history.first().gradientNorm)
            assertTrue("${m.mode} objective non-increasing",first.history.zipWithNext().all{(x,y)->
                y.objective<=x.objective+128.0*Math.ulp(max(1.0,abs(x.objective)))
            })
            assertTrue("${m.mode} positive accepted steps",first.history.drop(1).all{it.step>0.0})
            assertTrue("${m.mode} finite CG trajectory",first.history.all{
                it.objective.isFinite()&&it.normalizedObjective.isFinite()&&it.gradientNorm.isFinite()&&
                    it.normalizedGradientNorm.isFinite()&&it.step.isFinite()
            })
            cg[m.mode]=first
        }

        val aSubspaceSeparated = weaks.getValue(Mode.A_ZERO).targetSubspaceSeparated
        val bSubspaceSeparated = weaks.getValue(Mode.B_CLAMPED).targetSubspaceSeparated
        val cSubspaceSeparated = weaks.getValue(Mode.C_INTERIOR).targetSubspaceSeparated
        assertTrue("A K-subspace Ritz intervals must be separated for comparison",aSubspaceSeparated)
        assertTrue("B K-subspace Ritz intervals must be separated for comparison",bSubspaceSeparated)
        assertTrue("C K=8 boundary must remain unresolved for this fixture",!cSubspaceSeparated)
        val angleComparisons = mutableListOf<Angles>()
        if (aSubspaceSeparated && bSubspaceSeparated) {
            angleComparisons += principalAngles(
                weaks.getValue(Mode.A_ZERO).vectors,
                weaks.getValue(Mode.B_CLAMPED).vectors,
                "A","B"
            )
        }
        if (aSubspaceSeparated && cSubspaceSeparated) {
            angleComparisons += principalAngles(
                weaks.getValue(Mode.A_ZERO).vectors,
                weaks.getValue(Mode.C_INTERIOR).vectors,
                "A","C"
            )
        }
        if (bSubspaceSeparated && cSubspaceSeparated) {
            angleComparisons += principalAngles(
                weaks.getValue(Mode.B_CLAMPED).vectors,
                weaks.getValue(Mode.C_INTERIOR).vectors,
                "B","C"
            )
        }
        val angles = angleComparisons.toList()
        val anglesStatus = when (angles.size) {
            3 -> "PROVISIONAL_ALL_THREE_RESIDUAL_SEPARATED_K_SUBSPACES"
            1 -> "PROVISIONAL_A_B_ONLY_C_WITHHELD_UNRESOLVED_K_CLUSTER"
            else -> "WITHHELD_INSUFFICIENT_K_SUBSPACE_SEPARATION"
        }
        val withheldAngleComparisons = listOf("A-C","B-C").filter { pair ->
            angles.none { (it.left + "-" + it.right) == pair }
        }
        val systemJson=models.joinToString(prefix="[",postfix="]"){m->
            val w=weaks.getValue(m.mode); val r=ranks.getValue(m.mode); val c=cg.getValue(m.mode)
            "{\"configuration\":${jstr(m.mode.name)},\"measurements\":${m.measurements},"+
                "\"adjointRelativeErrors\":${jarr(parity.getValue(m.mode))},\"lambdaMaxEstimate\":${jnum(r.lambdaMax)},"+
                "\"weakSubspace\":${jweak(w,r.lambdaMax)},\"rankToleranceSweep\":${jrank(r.lines)},\"cg\":${jcg(c)}}"
        }
        val json="{\"schema\":\"sr-abc-3072-v7\",\"configuration\":{"+
            "\"latentWidth\":$HR_W,\"latentHeight\":$HR_H,\"latentVariables\":$N,"+
            "\"observationWidth\":$LR_W,\"observationHeight\":$LR_H,\"scale\":$SCALE,\"frames\":$FRAMES,"+
            "\"identityPsf\":[1.0],\"normalOperatorEigenvaluesAreSquaredSingularValues\":true,\"observationSource\":\"A_ZERO_EXTENSION_SHARED_RAW_BURST\","+
            "\"interiorMask\":\"x=1..30,y=1..22; symmetric forward/residual/adjoint mask\","+
            "\"weakSubspaceK\":$K,\"lowestEigenSolver\":{\"algorithm\":\"BLOCK_LOBPCG_WITH_TILE_BLOCK_JACOBI\",\"blockSize\":$EIGEN_BLOCK_SIZE,"+
            "\"maximumIterations\":$EIGEN_MAX_ITERATIONS,\"tileSize\":$PRECONDITIONER_TILE_SIZE,\"preconditionerShiftFactor\":$PRECONDITIONER_SHIFT_FACTOR,"+
            "\"relativeEigenvalueResidualTolerance\":$EIGEN_RELATIVE_RESIDUAL_TOLERANCE,\"operatorScaleResidualTolerance\":$EIGEN_OPERATOR_SCALE_RESIDUAL_TOLERANCE,"+
            "\"nearZeroRelativeOperatorThreshold\":$EIGEN_NEAR_ZERO_RELATIVE_OPERATOR_THRESHOLD,\"nearZeroAbsoluteResidualTolerance\":$EIGEN_NEAR_ZERO_ABSOLUTE_RESIDUAL_TOLERANCE},"+
            "\"slq\":{\"probes\":$SLQ_PROBES,\"coarseSteps\":$SLQ_COARSE,\"fineSteps\":$SLQ_FINE},"+
            "\"rankToleranceFactors\":${jarr(RANK_FACTORS.asIterable())},\"truthSeed\":$SEED,\"initialEstimateSeed\":${SEED+1},"+
            "\"motionFieldPhases\":[0.0,0.67,1.34,2.0100000000000002,2.68],\"motionFields\":${jmotion(fields)},"+
            "\"cg\":{\"maxIterations\":$CG_LIMIT,\"relativeGradientTolerance\":$CG_REL,\"absoluteGradientTolerance\":$CG_ABS}},"+
            "\"systems\":$systemJson,\"cDeflatedNullspace\":${jdeflated(cDeflated)},\"cGolubKahan\":${jgolubKahan(cGolubKahan)},\"cThickRestartedGolubKahan\":${jthickRestartedGolubKahan(cThickRestartedGolubKahan)},\"principalAnglesStatus\":${jstr(anglesStatus)},\"principalAngles\":${jangles(angles)},\"principalAnglesWithheldComparisons\":${withheldAngleComparisons.joinToString(prefix="[",postfix="]"){jstr(it)}},"+
            "\"rankWarning\":\"SLQ counts remain separate broad-spectrum stochastic estimates, not tolerance-based effective ranks. C exact algebraic rank for the assembled binary64-coefficient stencil matrix is certified by a full-rank matched minor over two odd prime fields together with the structural upper bound; this does not imply a well-conditioned inverse. The 256-step fully reorthogonalized Golub-Kahan diagnostic operates directly on A_C, but its weakest projected Ritz pairs must pass two-sided residual checks before they can inform the smallest nonzero singular values. A separate compatible-left-start thick-restarted residual-expansion diagnostic preserves row-space membership by construction and requires both two-sided residual and cross-restart stability gates; it does not infer a smallest-nonzero singular value unless both gates pass. The predeclared K=8 spectral boundary remains unresolved and C principal-angle comparisons are withheld. A/B principal angles remain provisional diagnostics based on residual-separated K-subspaces, not exact subspace certificates. K was fixed before spectral analysis.\"}"
        val report=diagnosticReportFile()
        report.parentFile?.mkdirs()
        report.writeText(json,Charsets.UTF_8)
        println("SR_ABC_3072_REPORT_PATH=${report.absolutePath}")
        println("SR_ABC_3072_JSON=$json")
        assertTrue("machine-readable report missing",report.isFile&&report.length()>0L)
    }
    @Test
    fun interRestartScalarAuditGuardsNonFiniteAndNearZeroInputs() {
        val unit = doubleArrayOf(1.0, 0.0)
        val orthogonal = doubleArrayOf(0.0, 1.0)
        val valid = vectorPairAudit(unit, orthogonal, true)
        assertTrue(valid.dot.valid)
        assertTrue(valid.dot.passed == null)
        assertTrue(valid.cosine.valid)
        assertTrue(valid.cosine.value == 0.0)
        assertTrue(valid.cosine.passed == true)
        val descriptive = vectorPairAudit(unit, orthogonal, false)
        assertTrue(descriptive.cosine.valid && descriptive.cosine.passed == null)
        val belowFloor = vectorPairAudit(doubleArrayOf(1e-13, 0.0), unit, true)
        assertTrue(belowFloor.dot.value == null && !belowFloor.dot.valid && belowFloor.dot.passed == null)
        assertTrue(belowFloor.cosine.value == null && !belowFloor.cosine.valid && belowFloor.cosine.passed == null)
        val nonFiniteNorm = vectorPairAudit(doubleArrayOf(Double.NaN, 0.0), unit, true)
        assertTrue(nonFiniteNorm.dot.value == null && !nonFiniteNorm.dot.valid && nonFiniteNorm.dot.passed == null)
        assertTrue(nonFiniteNorm.cosine.value == null && !nonFiniteNorm.cosine.valid && nonFiniteNorm.cosine.passed == null)
        val nonFiniteDot = vectorPairAudit(doubleArrayOf(1e154, 1e154), doubleArrayOf(1e154, 1e154), true)
        assertTrue(nonFiniteDot.dot.value == null && !nonFiniteDot.dot.valid && nonFiniteDot.dot.passed == null)
        assertTrue(nonFiniteDot.cosine.value == null && !nonFiniteDot.cosine.valid && nonFiniteDot.cosine.passed == null)
        assertTrue(!scalarAuditJson(nonFiniteDot.dot).contains("NaN"))
        assertTrue(!scalarAuditJson(nonFiniteDot.dot).contains("Infinity"))
    }

    @Test
    fun stableDiagnosticCosineMeasuresResidualsBelowInvariantNormFloor() {
        val previousCorrection = doubleArrayOf(1.0, 0.0, 0.0)
        val tinyAlignedResidual = doubleArrayOf(5e-14, 0.0, 0.0)
        val tinyOpposedResidual = doubleArrayOf(-5e-14, 0.0, 0.0)
        assertEquals(1.0, stableDiagnosticCosine(previousCorrection, tinyAlignedResidual)!!, 0.0)
        assertEquals(-1.0, stableDiagnosticCosine(previousCorrection, tinyOpposedResidual)!!, 0.0)
        assertEquals(0.0, stableDiagnosticCosine(
            previousCorrection, doubleArrayOf(0.0, 5e-14, 0.0)
        )!!, 0.0)
        assertTrue(stableDiagnosticCosine(previousCorrection, doubleArrayOf(0.0, 0.0, 0.0)) == null)
    }

    @Test
    fun projectionMgsRejectsScaleRelativeRankDeficiencyAndBoundsFractions() {
        val unitX = doubleArrayOf(1.0, 0.0, 0.0)
        val unitY = doubleArrayOf(0.0, 1.0, 0.0)
        assertTrue(cleanedProjectionBasisByTwoPassMgs(listOf(unitX, unitY))?.size == 2)
        assertTrue(cleanedProjectionBasisByTwoPassMgs(listOf(unitX, scale(unitX, 7.0))) == null)
        assertTrue(cleanedProjectionBasisByTwoPassMgs(
            listOf(unitX, doubleArrayOf(1.0, 1e-13, 0.0))
        ) == null)
        val fullSpan = subspaceProjectionFraction(
            doubleArrayOf(1.0, 2.0, 0.0), listOf(unitX, unitY)
        )
        assertTrue(fullSpan != null && fullSpan <= 1.0)
        assertTrue(subspaceProjectionFraction(
            doubleArrayOf(1.0, 0.0, 0.0), listOf(unitX, scale(unitX, 2.0))
        ) == null)
    }

}