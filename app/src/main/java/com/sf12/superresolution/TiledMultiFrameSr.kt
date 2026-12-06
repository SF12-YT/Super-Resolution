
package com.sf12.superresolution

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.Matrix
import android.graphics.Rect
import android.net.Uri
import android.util.Log
import android.os.ParcelFileDescriptor
import java.io.BufferedOutputStream
import java.io.Closeable
import java.io.DataOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.CRC32
import java.util.zip.Deflater
import java.util.zip.DeflaterOutputStream
import kotlin.math.*

private const val GPU_DIAGNOSTIC_TAG = "SR_GPU_DIAG"

internal data class SrFrame(
    val uri: Uri, val rawWidth: Int, val rawHeight: Int, val orientation: Int,
    val width: Int, val height: Int, val thumbnail: Bitmap
)
internal data class SrShift(val dx: Float, val dy: Float, val score: Float, val accepted: Boolean, val rotationDegrees: Float = 0f, val scale: Float = 1f, val localConfidence: Float = 1f, val inliers: Int = 0)
internal data class SrSummary(
    val width: Int,
    val height: Int,
    val accepted: Int,
    val total: Int,
    val reference: Int,
    val shifts: List<SrShift>,
    val backend: String,
    val subpixelPhasesCovered: Int,
    val subpixelPhaseCount: Int,
    val regionalPhaseCoverage: List<Int> = emptyList()
)

internal object TiledMultiFrameSr {
    private const val BAND_HEIGHT = 48

    fun run(resolver: ContentResolver, frames: List<SrFrame>, scale: Int, mode: ReconstructionMode, output: OutputStream, progress: (String) -> Unit): SrSummary {
        require(frames.size in 2..50) { "Select between 2 and 50 photographs." }
        require(scale == 2 || scale == 3) { "Choose 2x or 3x output." }
        val w = frames[0].width
        val h = frames[0].height
        require(frames.all { it.width == w && it.height == h }) { "All photographs must have matching dimensions and orientation." }
        val ow = Math.multiplyExact(w, scale)
        val oh = Math.multiplyExact(h, scale)

        progress("Finding the sharpest reference and aligning the burst…")
        val referenceOnly = mode == ReconstructionMode.REFERENCE_ONLY
        val upscaledAlignment = mode == ReconstructionMode.UPSCALED_ALIGNMENT ||
            mode == ReconstructionMode.UPSCALED_ALIGNMENT_BACK_PROJECTION
        val extendedBackProjection = mode == ReconstructionMode.EXTENDED_BACK_PROJECTION ||
            mode == ReconstructionMode.UPSCALED_ALIGNMENT_BACK_PROJECTION
        val alignmentScale = if (upscaledAlignment) 2 else 1
        val denseFlow = mode != ReconstructionMode.GLOBAL_ONLY && !referenceOnly
        val alignments = analyse(resolver, frames, denseFlow, !referenceOnly, alignmentScale, progress)
        val accepted = alignments.indices.filter { alignments[it].accepted }
        require(accepted.size >= if (referenceOnly) 1 else 2) {
            "Only ${accepted.size} frames aligned reliably. Try a steadier burst."
        }

        val useGather = mode == ReconstructionMode.ADAPTIVE_GATHER ||
            mode == ReconstructionMode.GLOBAL_ONLY ||
            mode == ReconstructionMode.UPSCALED_ALIGNMENT ||
            mode == ReconstructionMode.EXTENDED_BACK_PROJECTION ||
            mode == ReconstructionMode.UPSCALED_ALIGNMENT_BACK_PROJECTION
        val useLanczos = mode == ReconstructionMode.LANCZOS3_FUSION
        val useFloatFusion = useGather || useLanczos
        val referenceIndex = alignments.first().referenceIndex
        var gpuFallbackReason: String? = null
        var gpu: Gles31GatherBackend? = if (useGather && !referenceOnly) {
            Gles31GatherBackend.createOrNull()
        } else null
        if (useGather && !referenceOnly && gpu == null) {
            gpuFallbackReason = Gles31GatherBackend.lastInitialisationError ?: "GPU context unavailable"
            GpuDiagnosticLog.i(GPU_DIAGNOSTIC_TAG, "GPU_BACKEND_UNAVAILABLE reason=$gpuFallbackReason")
        }
        if (gpu != null && !gpu.canHandleBand(ow, min(BAND_HEIGHT, oh))) {
            gpu.close()
            gpu = null
            gpuFallbackReason = "output band exceeds GPU storage limits"
            GpuDiagnosticLog.i(GPU_DIAGNOSTIC_TAG, "GPU_BACKEND_UNAVAILABLE reason=$gpuFallbackReason")
        }
        if (gpu != null) {
            GpuDiagnosticLog.i(GPU_DIAGNOSTIC_TAG, "GPU_BACKEND_ACTIVE=GLES31_GATHER")
        }
        val backendName = when {
            gpu != null && mode == ReconstructionMode.GLOBAL_ONLY ->
                "GPU · global ORB/ECC + adaptive gather + CPU back-projection"
            gpu != null && extendedBackProjection ->
                "GPU · adaptive gather HR initial estimate + 8-frame / 3-pass CPU back-projection"
            gpu != null && upscaledAlignment ->
                "GPU · 2× alignment working grid + adaptive gather + 4-frame / 2-pass CPU back-projection"
            gpu != null ->
                "GPU · motion-aware adaptive gather + CPU back-projection"
            mode == ReconstructionMode.REFERENCE_ONLY ->
                "DIAGNOSTIC · reference-only bilinear"
            mode == ReconstructionMode.GLOBAL_ONLY ->
                "CPU · global ORB/ECC + adaptive gather + CPU back-projection" +
                    (gpuFallbackReason?.let { " · GPU fallback: $it" } ?: "")
            mode == ReconstructionMode.ADAPTIVE_GATHER ->
                "CPU · motion-aware adaptive gather + 4-frame / 2-pass back-projection" +
                    (gpuFallbackReason?.let { " · GPU fallback: $it" } ?: "")
            mode == ReconstructionMode.UPSCALED_ALIGNMENT ->
                "CPU/GPU · 2× alignment working grid + adaptive gather + 4-frame / 2-pass back-projection" +
                    (gpuFallbackReason?.let { " · GPU fallback: $it" } ?: "")
            mode == ReconstructionMode.EXTENDED_BACK_PROJECTION ->
                "CPU/GPU · adaptive gather HR initial estimate + 8-frame / 3-pass back-projection" +
                    (gpuFallbackReason?.let { " · GPU fallback: $it" } ?: "")
            mode == ReconstructionMode.UPSCALED_ALIGNMENT_BACK_PROJECTION ->
                "CPU/GPU · 2× alignment working grid + HR gather initial estimate + 8-frame / 3-pass back-projection" +
                    (gpuFallbackReason?.let { " · GPU fallback: $it" } ?: "")
            mode == ReconstructionMode.LANCZOS3_FUSION ->
                "CPU · subpixel Lanczos-3 RGB resampling + weighted fusion · no back-projection"
            else -> "CPU · corrected bilinear scatter"
        }
        val processingOrder = if (referenceOnly) listOf(referenceIndex)
            else listOf(referenceIndex) + accepted.filter { it != referenceIndex }
        val backProjectionIndices = if (useGather) {
            (listOf(referenceIndex) + accepted.filter { it != referenceIndex }
                .sortedByDescending { alignments[it].score * alignments[it].motion.averageConfidence })
                .take(if (extendedBackProjection) 8 else 4).toSet()
        } else emptySet()
        progress("Alignment complete · $backendName")
        val handles = ArrayList<Handle>()
        try {
            progress("Opening image regions…")
            frames.forEach { frame ->
                val pfd = resolver.openFileDescriptor(frame.uri, "r") ?: error("Could not open a selected photograph.")
                try {
                    val decoder = BitmapRegionDecoder.newInstance(pfd.fileDescriptor, false)
                        ?: error("The image provider does not support region decoding.")
                    handles += Handle(frame, pfd, decoder)
                } catch (t: Throwable) {
                    pfd.close()
                    throw t
                }
            }

            val maxBandPixels = ow * min(BAND_HEIGHT, oh)
            var cpuSums: IntArray? = if (gpu == null && !useFloatFusion) IntArray(maxBandPixels * 4) else null
            var gatherSums: FloatArray? = if (gpu == null && useFloatFusion) FloatArray(maxBandPixels * 4) else null
            val encoder = StreamingPngEncoder(output, ow, oh)
            try {
                var bandY = 0
                while (bandY < oh) {
                    val bandH = min(BAND_HEIGHT, oh - bandY)
                    val bandPixels = ow * bandH
                    if (gpu != null) {
                        try {
                            gpu.beginBand(ow, bandH)
                        } catch (error: Throwable) {
                            GpuDiagnosticLog.e(GPU_DIAGNOSTIC_TAG, "RUNTIME_BEGIN_BAND", error)
                            throw error
                        }
                    } else if (useFloatFusion) {
                        val sums = gatherSums!!
                        if (sums.size < bandPixels * 4) gatherSums = FloatArray(bandPixels * 4) else sums.fill(0f)
                    } else {
                        val sums = cpuSums!!
                        if (sums.size < bandPixels * 4) cpuSums = IntArray(bandPixels * 4) else sums.fill(0)
                    }
                    var basePixels: IntArray? = null
                    var baseY = 0
                    var referenceStats: FloatArray? = null
                    val backProjectionFrames = ArrayList<BackProjectionFrame>(backProjectionIndices.size)

                    for (i in processingOrder) {
                        val shift = alignments[i]
                        val minimumMotionY = shift.motion.minDy
                        val maximumMotionY = shift.motion.maxDy
                        val sy0: Int
                        val sy1: Int
                        if (useLanczos) {
                            // Lanczos-3 needs taps floor(y)-2 through floor(y)+3.
                            // Decode a full-image source band that contains those taps for
                            // every output row after accounting for the motion-field bounds.
                            val firstReferenceY = SrPixelGeometry.outputToSourceCoordinate(bandY.toFloat(), scale)
                            val lastReferenceY = SrPixelGeometry.outputToSourceCoordinate((bandY + bandH - 1).toFloat(), scale)
                            sy0 = (floor(firstReferenceY + minimumMotionY).toInt() - 2).coerceIn(0, h - 1)
                            sy1 = (floor(lastReferenceY + maximumMotionY).toInt() + 4).coerceIn(sy0 + 1, h)
                        } else {
                            sy0 = (floor((bandY - 1f) / scale + minimumMotionY).toInt() - 2).coerceIn(0, h - 1)
                            sy1 = (ceil((bandY + bandH).toFloat() / scale + maximumMotionY).toInt() + 2).coerceIn(sy0 + 1, h)
                        }
                        val region = decodeBand(handles[i], sy0, sy1)
                        // The GPU gather consumes the Bitmap directly. Only materialise
                        // a CPU pixel array for the reference fallback and frames retained
                        // by CPU back-projection, rather than copying every imported frame.
                        val needsCpuPixels = gpu == null || i == referenceIndex || i in backProjectionIndices
                        val input = if (needsCpuPixels) {
                            IntArray(region.width * region.height).also {
                                region.getPixels(it, 0, region.width, 0, 0, region.width, region.height)
                            }
                        } else null

                        if (i == referenceIndex) {
                            basePixels = input ?: error("Reference pixels were not retained.")
                            baseY = sy0
                            if (useGather) {
                                if (gpu != null) {
                                    try {
                                        gpu.prepareReferenceStats(region, sy0, bandY, scale, w, h)
                                    } catch (error: Throwable) {
                                        GpuDiagnosticLog.e(GPU_DIAGNOSTIC_TAG, "RUNTIME_PREPARE_REFERENCE_STATS", error)
                                        throw error
                                    }
                                } else {
                                    referenceStats = AdaptiveGatherReconstruction.buildReferenceStats(
                                        input, region.width, region.height, sy0, bandY, bandH, ow, scale
                                    )
                                }
                            }
                        }

                        if (referenceOnly) {
                            // The baseline deliberately bypasses registration, fusion and back-projection.
                        } else if (gpu != null) {
                            try {
                                gpu.accumulateFrame(
                                    region, sy0, bandY, scale, w, h, frameWeight(shift),
                                    i == referenceIndex, shift.motion.toGpuGrid(),
                                    shift.motion.gpuGridColumns, shift.motion.gpuGridRows,
                                    shift.motion.gpuPreviewWidth, shift.motion.gpuPreviewHeight
                                )
                            } catch (error: Throwable) {
                                GpuDiagnosticLog.e(GPU_DIAGNOSTIC_TAG, "RUNTIME_ACCUMULATE_FRAME", error)
                                throw error
                            }
                        } else if (useGather) {
                            AdaptiveGatherReconstruction.accumulateFrame(
                                input ?: error("CPU gather pixels were not decoded."), region.width, region.height, sy0, bandY, ow, bandH, scale,
                                shift.dx, shift.dy, frameWeight(shift),
                                i == alignments.first().referenceIndex,
                                referenceStats ?: error("Reference statistics were not prepared."),
                                gatherSums!!,
                                shift.motion
                            )
                        } else if (useLanczos) {
                            Lanczos3Reconstruction.accumulateFrame(
                                input ?: error("Lanczos fusion pixels were not decoded."),
                                region.width, h, sy0, bandY, ow, bandH, scale,
                                frameWeight(shift), shift.motion, gatherSums!!
                            )
                        } else {
                            splat(input ?: error("CPU scatter pixels were not decoded."), region.width, region.height, sy0, bandY, bandH, ow, scale,
                                shift.motion, frameWeight(shift), cpuSums!!)
                        }
                        if (i in backProjectionIndices) {
                            backProjectionFrames += BackProjectionFrame(
                                input ?: error("Back-projection pixels were not retained."), region.width, region.height, sy0, shift.motion, frameWeight(shift)
                            )
                        }
                        region.recycle()
                    }

                    val base = basePixels ?: error("Could not decode reference frame region.")
                    val gpuGatherSums = if (useGather && gpu != null) {
                        try {
                            gpu.readAccumulation()
                        } catch (error: Throwable) {
                            GpuDiagnosticLog.e(GPU_DIAGNOSTIC_TAG, "RUNTIME_READ_ACCUMULATION", error)
                            throw error
                        }
                    } else null
                    val integerSums = if (useFloatFusion) null else cpuSums!!
                    val floatingSums = if (useFloatFusion) gpuGatherSums ?: gatherSums!! else null
                    val row = ByteArray(ow * 3)
                    val plane = bandPixels
                    if (useFloatFusion) {
                        val sums = floatingSums!!
                        for (p in 0 until plane) {
                            val weight = sums[3 * plane + p]
                            if (weight > 1e-8f) {
                                sums[p] /= weight
                                sums[plane + p] /= weight
                                sums[2 * plane + p] /= weight
                            } else {
                                val x = p % ow
                                val y = p / ow
                                val sourceX = SrPixelGeometry.outputToSourceCoordinate(x.toFloat(), scale).coerceIn(0f, (w - 1).toFloat())
                                val sourceY = (SrPixelGeometry.outputToSourceCoordinate((bandY + y).toFloat(), scale) - baseY)
                                    .coerceIn(0f, (base.size / w - 1).toFloat())
                                val rgb = bilinearSample(base, w, base.size / w, sourceX, sourceY)
                                sums[p] = AdaptiveGatherReconstruction.srgbToLinearByte((rgb shr 16) and 255)
                                sums[plane + p] = AdaptiveGatherReconstruction.srgbToLinearByte((rgb shr 8) and 255)
                                sums[2 * plane + p] = AdaptiveGatherReconstruction.srgbToLinearByte(rgb and 255)
                            }
                            sums[3 * plane + p] = 1f
                        }
                        if (useGather && backProjectionFrames.size >= 2) {
                            val refinementPasses = if (extendedBackProjection) 3 else 2
                            progress("Back-projecting detail · ${backProjectionFrames.size} frames · $refinementPasses robust passes…")
                            RobustBackProjection.refineBand(
                                sums, ow, bandH, bandY, scale, backProjectionFrames, refinementPasses
                            )
                        }
                    }
                    for (y in 0 until bandH) {
                        val gy = bandY + y
                        var at = 0
                        for (x in 0 until ow) {
                            val p = y * ow + x
                            val rgb = if (referenceOnly) {
                                val sourceX = (SrPixelGeometry.outputToSourceCoordinate(x.toFloat(), scale)).coerceIn(0f, (w - 1).toFloat())
                                val sourceY = (SrPixelGeometry.outputToSourceCoordinate(gy.toFloat(), scale) - baseY)
                                    .coerceIn(0f, (base.size / w - 1).toFloat())
                                bilinearSample(base, w, base.size / w, sourceX, sourceY)
                            } else if (useFloatFusion) {
                                val sums = floatingSums!!
                                val r = AdaptiveGatherReconstruction.linearToSrgbByte(sums[p])
                                val g = AdaptiveGatherReconstruction.linearToSrgbByte(sums[plane + p])
                                val b = AdaptiveGatherReconstruction.linearToSrgbByte(sums[2 * plane + p])
                                (r shl 16) or (g shl 8) or b
                            } else {
                                val sums = integerSums!!
                                val wt = sums[3 * plane + p].toLong() and 0xffffffffL
                                if (wt > 0L) {
                                    val r = ((sums[p].toLong() and 0xffffffffL) / wt).toInt().coerceIn(0, 255)
                                    val g = ((sums[plane + p].toLong() and 0xffffffffL) / wt).toInt().coerceIn(0, 255)
                                    val b = ((sums[2 * plane + p].toLong() and 0xffffffffL) / wt).toInt().coerceIn(0, 255)
                                    (r shl 16) or (g shl 8) or b
                                } else {
                                    val sourceX = SrPixelGeometry.outputToSourceCoordinate(x.toFloat(), scale).coerceIn(0f, (w - 1).toFloat())
                                    val sourceY = (SrPixelGeometry.outputToSourceCoordinate(gy.toFloat(), scale) - baseY).coerceIn(0f, (base.size / w - 1).toFloat())
                                    bilinearSample(base, w, base.size / w, sourceX, sourceY)
                                }
                            }
                            row[at++] = (rgb shr 16).toByte()
                            row[at++] = (rgb shr 8).toByte()
                            row[at++] = rgb.toByte()
                        }
                        encoder.writeRow(row)
                    }
                    bandY += bandH
                    progress("Reconstructing ${(bandY * 100 / oh).coerceIn(0, 100)}% · $backendName")
                }
                encoder.finish()
            } finally {
                encoder.close()
            }
            return SrSummary(
                ow, oh, accepted.size, frames.size, alignments.first().referenceIndex,
                alignments.map {
                    SrShift(it.dx, it.dy, it.score, it.accepted, it.rotationDegrees, it.scale, it.localConfidence, it.inliers)
                },
                backendName,
                measureSubpixelPhaseCoverage(alignments, accepted, scale),
                scale * scale,
                AlignmentPreview.regionalPhaseCoverage(
                    alignments.map { it.motion }, accepted, scale
                )
            )
        } finally {
            handles.asReversed().forEach { runCatching { it.close() } }
            runCatching { gpu?.close() }
        }
    }

    /**
     * Counts distinct sub-pixel sample phases represented by reliable motion
     * nodes. This is an acquisition diagnostic, not a promise of recovered detail.
     */
    private fun measureSubpixelPhaseCoverage(
        alignments: List<ShiftSet>,
        acceptedIndices: List<Int>,
        scale: Int
    ): Int {
        val covered = BooleanArray(scale * scale)
        for (frameIndex in acceptedIndices) {
            val grid = alignments[frameIndex].motion.toGpuGrid()
            var index = 0
            while (index < grid.size) {
                val confidence = grid[index + 2]
                if (confidence >= 0.25f) {
                    val dxFraction = grid[index] - floor(grid[index])
                    val dyFraction = grid[index + 1] - floor(grid[index + 1])
                    val phaseX = floor(dxFraction * scale).toInt().coerceIn(0, scale - 1)
                    val phaseY = floor(dyFraction * scale).toInt().coerceIn(0, scale - 1)
                    covered[phaseY * scale + phaseX] = true
                }
                index += 4
            }
        }
        return covered.count { it }
    }

    private data class ShiftSet(
        val referenceIndex: Int,
        val dx: Float,
        val dy: Float,
        val score: Float,
        val accepted: Boolean,
        val motion: SrMotionField,
        val rotationDegrees: Float = 0f,
        val scale: Float = 1f,
        val localConfidence: Float = 1f,
        val inliers: Int = 0
    )
    private data class Preview(val gray: FloatArray, val width: Int, val height: Int, val sharpness: Float)

    private fun analyse(
        resolver: ContentResolver,
        frames: List<SrFrame>,
        denseFlow: Boolean,
        alignOthers: Boolean,
        alignmentScale: Int,
        progress: (String) -> Unit
    ): List<ShiftSet> {
        var refIndex = 0
        var ref: Preview? = null
        frames.forEachIndexed { i, frame ->
            val candidate = preview(resolver, frame, alignmentScale)
            if (ref == null || candidate.sharpness > ref!!.sharpness) {
                ref = candidate
                refIndex = i
            } else {
                candidate.let { }
            }
        }
        val reference = ref ?: error("Could not decode a reference frame.")
        require(reference.sharpness > 0f) { "The selected images do not contain enough detail for alignment." }
        return frames.mapIndexed { i, frame ->
            if (i == refIndex) {
                ShiftSet(
                    refIndex, 0f, 0f, 1f, true,
                    SrMotionField.identity(frame.width, frame.height, reference.width, reference.height)
                )
            } else if (!alignOthers) {
                ShiftSet(
                    refIndex, 0f, 0f, 0f, false,
                    SrMotionField.identity(frame.width, frame.height, reference.width, reference.height)
                )
            } else {
                val candidate = preview(resolver, frame, alignmentScale)
                if (candidate.width != reference.width || candidate.height != reference.height) {
                    ShiftSet(
                        refIndex, 0f, 0f, 0f, false,
                        SrMotionField.identity(frame.width, frame.height, reference.width, reference.height)
                    )
                } else {
                    progress("Aligning frame " + (i + 1) + "/" + frames.size +
                        if (denseFlow) " · ORB/RANSAC + ECC + DIS flow…" else " · ORB/RANSAC + ECC…")
                    val estimate = OpenCvBurstAligner.estimate(
                        reference.gray, candidate.gray, candidate.width, candidate.height,
                        frame.width, frame.height, denseFlow
                    )
                    val accepted = (estimate.score >= 0.10f || estimate.inliers >= 6) &&
                        estimate.rotationDegrees.isFinite() &&
                        abs(estimate.rotationDegrees) <= 25f &&
                        estimate.scale in 0.82f..1.18f &&
                        abs(estimate.dx) <= frame.width * 0.18f &&
                        abs(estimate.dy) <= frame.height * 0.18f &&
                        candidate.sharpness > 0f &&
                        estimate.field.averageConfidence >= 0.08f
                    ShiftSet(
                        refIndex, estimate.dx, estimate.dy, estimate.score, accepted, estimate.field,
                        estimate.rotationDegrees, estimate.scale, estimate.field.averageConfidence, estimate.inliers
                    )
                }
            }
        }
    }

    private fun preview(resolver: ContentResolver, frame: SrFrame, alignmentScale: Int): Preview {
        var sample = 1
        while (max(frame.width / sample, frame.height / sample) > 512) sample *= 2
        val decoded = resolver.openInputStream(frame.uri)!!.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.RGB_565
            })
        } ?: error("Could not decode an alignment preview.")
        val rotated = rotate(decoded, frame.orientation)
        val pixels = IntArray(rotated.width * rotated.height)
        rotated.getPixels(pixels, 0, rotated.width, 0, 0, rotated.width, rotated.height)
        val gray = FloatArray(pixels.size) { n ->
            val c = pixels[n]
            ((c shr 16 and 255) * 0.299f + (c shr 8 and 255) * 0.587f + (c and 255) * 0.114f)
        }
        // Choose the reference using the real decoded preview, not interpolation-created edges.
        val sharpness = laplacian(gray, rotated.width, rotated.height)
        // This enlarged lattice is used only by ORB/ECC/DIS registration. Original-resolution
        // decoder regions remain the only measurements passed to reconstruction/back-projection.
        val alignmentGray = AlignmentPreview.upsampleBilinear(
            gray, rotated.width, rotated.height, alignmentScale
        )
        val result = Preview(
            alignmentGray,
            Math.multiplyExact(rotated.width, alignmentScale),
            Math.multiplyExact(rotated.height, alignmentScale),
            sharpness
        )
        rotated.recycle()
        return result
    }

    private fun rotate(bitmap: Bitmap, orientation: Int): Bitmap {
        val degrees = when (orientation) { 3 -> 180f; 6 -> 90f; 8 -> 270f; else -> 0f }
        if (degrees == 0f) return bitmap
        val result = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(degrees) }, true)
        if (result !== bitmap) bitmap.recycle()
        return result
    }

    private fun laplacian(a: FloatArray, w: Int, h: Int): Float {
        if (w < 5 || h < 5) return 0f
        var s = 0.0; var s2 = 0.0; var n = 0
        for (y in 1 until h - 1 step 2) for (x in 1 until w - 1 step 2) {
            val i = y * w + x
            val v = 4f * a[i] - a[i - 1] - a[i + 1] - a[i - w] - a[i + w]
            s += v; s2 += v * v; n++
        }
        val mean = s / n
        return (s2 / n - mean * mean).toFloat().coerceAtLeast(0f)
    }

    private fun align(a: FloatArray, b: FloatArray, w: Int, h: Int): Triple<Float, Float, Float> {
        val radius = 8
        val margin = radius + 4
        fun score(dx: Int, dy: Int): Double {
            var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0; var n = 0
            for (y in margin until h - margin step 3) for (x in margin until w - margin step 3) {
                val av = a[y * w + x].toDouble()
                val bv = b[(y + dy) * w + x + dx].toDouble()
                sa += av; sb += bv; saa += av * av; sbb += bv * bv; sab += av * bv; n++
            }
            if (n < 30) return -1e20
            val cov = sab - sa * sb / n
            return cov / sqrt(max(1e-9, (saa - sa * sa / n) * (sbb - sb * sb / n)))
        }
        var bx = 0; var by = 0; var best = -1e20
        for (dy in -radius..radius) for (dx in -radius..radius) {
            val value = score(dx, dy)
            if (value > best) { best = value; bx = dx; by = dy }
        }
        fun sub(l: Double, c: Double, r: Double): Float {
            val d = l - 2 * c + r
            return if (abs(d) < 1e-9) 0f else (0.5 * (l - r) / d).toFloat().coerceIn(-0.5f, 0.5f)
        }
        return Triple(bx + sub(score(bx - 1, by), best, score(bx + 1, by)),
            by + sub(score(bx, by - 1), best, score(bx, by + 1)), best.toFloat())
    }

    private fun frameWeight(shift: ShiftSet): Float {
        if (shift.score >= 0.999f && shift.localConfidence >= 0.999f) return 1f
        val photometric = sqrt((shift.score.coerceAtLeast(0f) + 0.1f) / 1.1f).coerceIn(0.25f, 1f)
        val registration = sqrt((0.15f + 0.85f * shift.localConfidence).coerceIn(0.15f, 1f))
        return (photometric * registration).coerceIn(0.15f, 1f)
    }

    private fun bilinearSample(pixels: IntArray, width: Int, height: Int, x: Float, y: Float): Int {
        val x0 = floor(x).toInt().coerceIn(0, width - 1)
        val y0 = floor(y).toInt().coerceIn(0, height - 1)
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val fx = x - x0
        val fy = y - y0
        val p00 = pixels[y0 * width + x0]
        val p10 = pixels[y0 * width + x1]
        val p01 = pixels[y1 * width + x0]
        val p11 = pixels[y1 * width + x1]
        fun channel(shift: Int): Int {
            val top = ((p00 shr shift) and 255) * (1f - fx) + ((p10 shr shift) and 255) * fx
            val bottom = ((p01 shr shift) and 255) * (1f - fx) + ((p11 shr shift) and 255) * fx
            return (top * (1f - fy) + bottom * fy).roundToInt().coerceIn(0, 255)
        }
        return (channel(16) shl 16) or (channel(8) shl 8) or channel(0)
    }

    private fun splat(
        pixels: IntArray, sw: Int, sh: Int, sourceY: Int, bandY: Int, bandH: Int,
        ow: Int, scale: Int, motion: SrMotionField, frameWeight: Float, sums: IntArray
    ) {
        val plane = ow * bandH
        val mapped = FloatArray(3)
        for (y in 0 until sh) for (x in 0 until sw) {
            val sourceX = x.toFloat()
            val absoluteSourceY = (sourceY + y).toFloat()
            var referenceX = sourceX
            var referenceY = absoluteSourceY

            // Invert the reference-to-source global+local mapping.
            repeat(5) {
                motion.sampleInto(referenceX, referenceY, mapped)
                referenceX = sourceX - mapped[0]
                referenceY = absoluteSourceY - mapped[1]
            }
            motion.sampleInto(referenceX, referenceY, mapped)
            if (referenceX !in 0f..(motion.sourceWidth - 1f) ||
                referenceY !in 0f..(motion.sourceHeight - 1f)) continue

            val c = pixels[y * sw + x]
            // Match the inverse pixel-centre mapping used by gather and back-projection.
            val px = SrPixelGeometry.sourceToOutputCoordinate(referenceX, scale)
            val py = SrPixelGeometry.sourceToOutputCoordinate(referenceY, scale) - bandY
            val ix = floor(px).toInt()
            val iy = floor(py).toInt()
            val fx = px - ix
            val fy = py - iy
            val confidenceWeight = (frameWeight * mapped[2]).coerceAtLeast(0f)
            for (oy in 0..1) for (ox in 0..1) {
                val tx = ix + ox
                val ty = iy + oy
                if (tx !in 0 until ow || ty !in 0 until bandH) continue
                val wt = (if (ox == 0) 1f - fx else fx) *
                    (if (oy == 0) 1f - fy else fy) * confidenceWeight
                if (wt <= 0f) continue
                val p = ty * ow + tx
                sums[p] += (((c shr 16) and 255) * wt * 65536f).roundToInt()
                sums[plane + p] += (((c shr 8) and 255) * wt * 65536f).roundToInt()
                sums[2 * plane + p] += ((c and 255) * wt * 65536f).roundToInt()
                sums[3 * plane + p] += (wt * 65536f).roundToInt()
            }
        }
    }

    private class Handle(val frame: SrFrame, private val pfd: ParcelFileDescriptor, private val decoder: BitmapRegionDecoder) : Closeable {
        override fun close() {
            runCatching { decoder.recycle() }
            runCatching { pfd.close() }
        }
        fun decode(rect: Rect): Bitmap = decoder.decodeRegion(rect, BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }) ?: error("Could not decode an image region.")
    }

    private fun decodeBand(handle: Handle, y0: Int, y1: Int): Bitmap {
        val f = handle.frame
        val rect = when (f.orientation) {
            1 -> Rect(0, y0, f.rawWidth, y1)
            3 -> Rect(0, f.rawHeight - y1, f.rawWidth, f.rawHeight - y0)
            6 -> Rect(y0, 0, y1, f.rawHeight)
            8 -> Rect(f.rawWidth - y1, 0, f.rawWidth - y0, f.rawHeight)
            else -> error("Mirrored EXIF orientations are not supported.")
        }
        val bitmap = handle.decode(rect)
        if (f.orientation == 1) return bitmap
        val degrees = when (f.orientation) { 3 -> 180f; 6 -> 90f; else -> 270f }
        val result = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, Matrix().apply { postRotate(degrees) }, true)
        if (result !== bitmap) bitmap.recycle()
        return result
    }
}

private class StreamingPngEncoder(output: OutputStream, private val width: Int, private val height: Int) : Closeable {
    private val data = DataOutputStream(BufferedOutputStream(output, 64 * 1024))
    private val idat = IdatStream(data)
    private val deflater = Deflater(Deflater.DEFAULT_COMPRESSION)
    private val compressed = DeflaterOutputStream(idat, deflater, 64 * 1024)
    private var rows = 0
    private var finished = false

    init {
        data.write(byteArrayOf(137.toByte(), 80, 78, 71, 13, 10, 26, 10))
        val header = ByteBuffer.allocate(13).order(ByteOrder.BIG_ENDIAN)
            .putInt(width).putInt(height).put(8.toByte()).put(2.toByte()).put(0.toByte()).put(0.toByte()).put(0.toByte()).array()
        chunk(data, "IHDR", header)
    }

    fun writeRow(rgb: ByteArray) {
        require(rows < height && rgb.size == width * 3)
        compressed.write(0)
        compressed.write(rgb)
        rows++
    }

    fun finish() {
        if (finished) return
        check(rows == height) { "PNG stream ended before all image rows were written." }
        compressed.finish()
        idat.finish()
        chunk(data, "IEND", ByteArray(0))
        data.flush()
        deflater.end()
        finished = true
    }

    override fun close() {
        if (!finished) {
            runCatching { deflater.end() }
            finished = true
        }
    }

    private class IdatStream(private val data: DataOutputStream) : OutputStream() {
        private val bytes = ByteArray(64 * 1024)
        private var used = 0
        override fun write(value: Int) {
            bytes[used++] = value.toByte()
            if (used == bytes.size) flushChunk()
        }
        override fun write(source: ByteArray, offset: Int, length: Int) {
            var at = offset
            var left = length
            while (left > 0) {
                val count = min(left, bytes.size - used)
                System.arraycopy(source, at, bytes, used, count)
                used += count
                at += count
                left -= count
                if (used == bytes.size) flushChunk()
            }
        }
        fun finish() { if (used > 0) flushChunk() }
        private fun flushChunk() {
            chunk(data, "IDAT", bytes.copyOf(used))
            used = 0
        }
        override fun flush() = Unit
        override fun close() = finish()
    }

    companion object {
        private fun chunk(out: DataOutputStream, type: String, payload: ByteArray) {
            out.writeInt(payload.size)
            val name = type.toByteArray(Charsets.US_ASCII)
            out.write(name)
            out.write(payload)
            val crc = CRC32()
            crc.update(name)
            crc.update(payload)
            out.writeInt(crc.value.toInt())
        }
    }
}
