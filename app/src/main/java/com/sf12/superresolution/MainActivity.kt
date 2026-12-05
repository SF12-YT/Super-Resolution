
package com.sf12.superresolution

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { MaterialTheme { LabScreen() } }
    }

    private fun readFrame(uri: Uri): SrFrame {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, bounds) }
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "Unsupported or unreadable image." }
        val orientation = contentResolver.openInputStream(uri)!!.use {
            ExifInterface(it!!).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }.let { if (it == ExifInterface.ORIENTATION_UNDEFINED) ExifInterface.ORIENTATION_NORMAL else it }
        require(orientation in listOf(
            ExifInterface.ORIENTATION_NORMAL,
            ExifInterface.ORIENTATION_ROTATE_180,
            ExifInterface.ORIENTATION_ROTATE_90,
            ExifInterface.ORIENTATION_ROTATE_270
        )) { "Mirrored EXIF orientations are not supported yet." }

        var sample = 1
        while (maxOf(bounds.outWidth / sample, bounds.outHeight / sample) > 144) sample *= 2
        val decoded = contentResolver.openInputStream(uri)!!.use {
            BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.RGB_565
            })
        } ?: error("Could not create a frame thumbnail.")
        val degrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_180 -> 180f
            ExifInterface.ORIENTATION_ROTATE_90 -> 90f
            ExifInterface.ORIENTATION_ROTATE_270 -> 270f
            else -> 0f
        }
        val thumbnail = if (degrees == 0f) decoded else {
            val rotated = Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, Matrix().apply {
                postRotate(degrees)
            }, true)
            if (rotated !== decoded) decoded.recycle()
            rotated
        }
        val swapped = orientation == ExifInterface.ORIENTATION_ROTATE_90 || orientation == ExifInterface.ORIENTATION_ROTATE_270
        return SrFrame(
            uri = uri,
            rawWidth = bounds.outWidth,
            rawHeight = bounds.outHeight,
            orientation = orientation,
            width = if (swapped) bounds.outHeight else bounds.outWidth,
            height = if (swapped) bounds.outWidth else bounds.outHeight,
            thumbnail = thumbnail
        )
    }

    @Composable
    private fun LabScreen() {
        val scope = rememberCoroutineScope()
        var frames by remember { mutableStateOf<List<SrFrame>>(emptyList()) }
        var status by remember { mutableStateOf("Choose 2–50 photographs from the same short burst.") }
        var busy by remember { mutableStateOf(false) }
        var factor by remember { mutableIntStateOf(2) }
        var reconstructionMode by remember { mutableStateOf(ReconstructionMode.ADAPTIVE_GATHER) }
        var alignmentReport by remember { mutableStateOf("") }
        var regionalCoverageReport by remember { mutableStateOf("") }

        val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
            if (uris.isNotEmpty()) scope.launch {
                busy = true
                frames.forEach { runCatching { it.thumbnail.recycle() } }
                frames = emptyList()
                status = "Reading image metadata and small thumbnails…"
                try {
                    val chosen = uris.take(50)
                    val loaded = withContext(Dispatchers.IO) {
                        chosen.map { uri ->
                            runCatching {
                                contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            readFrame(uri)
                        }
                    }
                    if (loaded.size < 2) {
                        loaded.forEach { it.thumbnail.recycle() }
                        error("Select at least two photographs.")
                    }
                    if (loaded.any { it.width != loaded[0].width || it.height != loaded[0].height }) {
                        loaded.forEach { it.thumbnail.recycle() }
                        error("Images must have matching dimensions and orientation.")
                    }
                    frames = loaded
                    alignmentReport = ""
                    regionalCoverageReport = ""
                    status = loaded.size.toString() + " frames ready · " + loaded[0].width + " × " + loaded[0].height +
                        if (uris.size > 50) " · first 50 selected" else ""
                } catch (e: Exception) {
                    status = "Import failed: " + (e.message ?: "unknown error")
                } finally {
                    busy = false
                }
            }
        }

        val logExporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/plain")) { destination ->
            if (destination != null) scope.launch {
                busy = true
                status = "Exporting GPU diagnostic log…"
                try {
                    val contents = withContext(Dispatchers.IO) {
                        val file = File(filesDir, "log.txt")
                        if (file.exists()) file.readText() else "No GPU diagnostic log has been generated yet. Run a reconstruction first."
                    }
                    withContext(Dispatchers.IO) {
                        val output = contentResolver.openOutputStream(destination, "w")
                            ?: error("Could not open the selected log destination.")
                        output.bufferedWriter(Charsets.UTF_8).use { it.write(contents) }
                    }
                    status = "Exported log.txt successfully."
                } catch (e: Exception) {
                    status = "Log export failed: " + (e.message ?: "unknown error")
                } finally {
                    busy = false
                }
            }
        }

        val saver = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("image/png")) { destination ->
            if (destination != null && frames.size >= 2) scope.launch {
                busy = true
                status = "Starting tiled reconstruction…"
                try {
                    GpuDiagnosticLog.beginSession(applicationContext)
                    val selected = frames
                    val scale = factor
                    val selectedMode = reconstructionMode
                    val summary = withContext(Dispatchers.IO) {
                        val stream = contentResolver.openOutputStream(destination, "w")
                            ?: error("Could not create the selected output file.")
                        stream.use { output ->
                            TiledMultiFrameSr.run(contentResolver, selected, scale, selectedMode, output) { message ->
                                Handler(Looper.getMainLooper()).post { status = message }
                            }
                        }
                    }
                    val reliable = summary.shifts.filter { it.accepted }
                    val meanRotation = if (reliable.isEmpty()) 0f else reliable.map { it.rotationDegrees }.average().toFloat()
                    val meanScale = if (reliable.isEmpty()) 1f else reliable.map { it.scale }.average().toFloat()
                    val meanConfidence = if (reliable.isEmpty()) 0f else reliable.map { it.localConfidence }.average().toFloat()
                    status = "Saved PNG · ${summary.width} × ${summary.height} · ${summary.accepted}/${summary.total} aligned · reference ${summary.reference + 1} · rotation ${"%.2f".format(java.util.Locale.US, meanRotation)}° · scale ${"%.4f".format(java.util.Locale.US, meanScale)}× · flow confidence ${(meanConfidence * 100).toInt()}% · subpixel phases ${summary.subpixelPhasesCovered}/${summary.subpixelPhaseCount} · ${summary.backend}"
                    alignmentReport = summary.shifts.mapIndexed { index, shift ->
                        "F${index + 1} ${if (shift.accepted) "OK" else "REJECT"}  " +
                            "dx=${"%.2f".format(java.util.Locale.US, shift.dx)} px  " +
                            "dy=${"%.2f".format(java.util.Locale.US, shift.dy)} px  " +
                            "score=${"%.3f".format(java.util.Locale.US, shift.score)}  " +
                            "inliers=${shift.inliers}  " +
                            "flow=${(shift.localConfidence * 100).toInt()}%"
                    }.joinToString("\n")
                    regionalCoverageReport =
                        "4×4 tiles; unique phase bins out of ${summary.subpixelPhaseCount}:\n" +
                            summary.regionalPhaseCoverage.chunked(4).joinToString("\n") { row ->
                                row.joinToString("  ") { it.toString() }
                            }
                } catch (e: Exception) {
                    status = "Reconstruction failed: " + (e.message ?: "unknown error") + " · Any incomplete output file can be deleted."
                } finally {
                    busy = false
                }
            }
        }

        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            Text("SUPER RESOLUTION LAB", style = MaterialTheme.typography.titleLarge)
            Text("Multi-frame reconstruction · tiled processing", style = MaterialTheme.typography.bodyMedium)
            Text("Import a short burst of the same static scene. The app keeps small previews in memory, decodes original-resolution regions as needed, and writes the enlarged PNG incrementally.")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(
                    onClick = { logExporter.launch("log.txt") },
                    enabled = !busy
                ) { Text("Export log.txt") }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { picker.launch(arrayOf("image/jpeg", "image/png", "image/webp")) }, enabled = !busy) {
                    Text("Import frames")
                }
                OutlinedButton(onClick = {
                    frames.forEach { runCatching { it.thumbnail.recycle() } }
                    frames = emptyList()
                    alignmentReport = ""
                    regionalCoverageReport = ""
                    status = "Choose 2–50 photographs from the same short burst."
                }, enabled = !busy) { Text("Clear") }
            }
            if (frames.isNotEmpty()) {
                Text("${frames.size} imported frames · ${frames[0].width} × ${frames[0].height}", style = MaterialTheme.typography.titleMedium)
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    itemsIndexed(frames) { index, frame ->
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Image(frame.thumbnail.asImageBitmap(), null, Modifier.size(104.dp, 78.dp), contentScale = ContentScale.Crop)
                            Text("Frame ${index + 1}", style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }
                Text("Output scale", style = MaterialTheme.typography.titleSmall)
                SingleChoiceSegmentedButtonRow {
                    SegmentedButton(selected = factor == 2, onClick = { factor = 2 }, shape = SegmentedButtonDefaults.itemShape(0, 2)) { Text("2×") }
                    SegmentedButton(selected = factor == 3, onClick = { factor = 3 }, shape = SegmentedButtonDefaults.itemShape(1, 2)) { Text("3×") }
                }
                Text("Diagnostic path", style = MaterialTheme.typography.titleSmall)
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    ReconstructionMode.values().forEach { option ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            RadioButton(
                                selected = reconstructionMode == option,
                                onClick = { reconstructionMode = option },
                                enabled = !busy
                            )
                            Text(option.label, style = MaterialTheme.typography.bodyMedium)
                        }
                    }
                }
                Text(
                    when (reconstructionMode) {
                        ReconstructionMode.REFERENCE_ONLY -> "Bilinear upscale of the sharpest single frame. No burst fusion; this is the baseline."
                        ReconstructionMode.GLOBAL_ONLY -> "ORB/RANSAC + ECC global alignment with the same adaptive gather and back-projection as the full path. Dense DIS flow is disabled."
                        ReconstructionMode.ADAPTIVE_GATHER -> "Full ORB/ECC/DIS alignment, adaptive gather fusion and the baseline four-frame, two-pass robust back-projection."
                        ReconstructionMode.UPSCALED_ALIGNMENT -> "Same reconstruction as adaptive gather, but ORB/ECC/DIS registration runs on a 2× bilinear working preview with a denser local-motion grid. Fusion still reads only original-resolution source pixels."
                        ReconstructionMode.EXTENDED_BACK_PROJECTION -> "Adaptive gather builds the high-resolution initial estimate, then up to eight selected original frames drive three robust residual back-projection passes."
                        ReconstructionMode.UPSCALED_ALIGNMENT_BACK_PROJECTION -> "Combines the 2× registration working grid with the high-resolution gather initial estimate and up to eight original frames in three robust refinement passes."
                        ReconstructionMode.LANCZOS3_FUSION -> "Full ORB/ECC/DIS alignment, 6-tap Lanczos-3 resampling of each registered RGB frame, then confidence-weighted fusion. Back-projection is disabled so this remains an independent comparison baseline."
                        ReconstructionMode.SCATTER_BASELINE -> "Full ORB/ECC/DIS alignment with corrected pixel-centre scatter mapping."
                    },
                    style = MaterialTheme.typography.bodySmall
                )
                Text("3× from a 4032 × 3024 source creates a 12096 × 9072 image. PNG output can be large; choose a destination with sufficient free space.", style = MaterialTheme.typography.bodySmall)
                Button(
                    onClick = { saver.launch("super-resolution-${System.currentTimeMillis()}.png") },
                    enabled = !busy && frames.size >= 2,
                    modifier = Modifier.fillMaxWidth()
                ) { Text(if (busy) "Processing…" else "Reconstruct and save PNG") }
            }
            if (busy) LinearProgressIndicator(Modifier.fillMaxWidth())
            if (regionalCoverageReport.isNotBlank()) {
                Text("Regional subpixel phase coverage", style = MaterialTheme.typography.titleSmall)
                Text(regionalCoverageReport, style = MaterialTheme.typography.bodySmall)
            }
            if (alignmentReport.isNotBlank()) {
                Text("Per-frame alignment (source-pixel shifts)", style = MaterialTheme.typography.titleSmall)
                Text(alignmentReport, style = MaterialTheme.typography.bodySmall)
            }
            Text(status, style = MaterialTheme.typography.bodySmall)
            Text("CPU performs ORB/RANSAC, multi-scale ECC and DIS registration. Adaptive gather uses OpenGL ES 3.1 compute when supported, with CPU fallback and CPU back-projection. Lanczos-3 fusion is a separate CPU RGB resampling/fusion baseline and deliberately omits back-projection. RAM use is bounded by 48-row output bands. Optical flow cannot fully correct large parallax, rolling shutter, occlusion or independently moving objects.", style = MaterialTheme.typography.labelSmall)
        }
    }
}
