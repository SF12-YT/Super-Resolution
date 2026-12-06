package com.sf12.superresolution

import android.content.Context
import android.os.Build
import android.util.Log
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * App-owned GPU diagnostic log. A reconstruction starts a fresh session;
 * subsequent GPU events are mirrored to logcat and filesDir/log.txt.
 */
internal object GpuDiagnosticLog {
    private const val TAG = "SR_GPU_DIAG"
    private val lock = Any()
    @Volatile private var logFile: File? = null

    fun beginSession(context: Context) {
        synchronized(lock) {
            val file = File(context.applicationContext.filesDir, "log.txt")
            logFile = file
            file.writeText(
                "Super Resolution GPU diagnostic log\n" +
                    "Started: ${timestamp()}\n" +
                    "Device: ${Build.MANUFACTURER} ${Build.MODEL}\n" +
                    "Android: ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})\n" +
                    "App process: ${android.os.Process.myPid()}\n" +
                    "----------------------------------------\n",
                Charsets.UTF_8
            )
        }
        i(TAG, "GPU_DIAGNOSTIC_SESSION_STARTED")
    }

    fun i(tag: String, message: String) {
        append("I", tag, message, null)
        Log.i(tag, message)
    }

    fun e(tag: String, message: String, error: Throwable) {
        append("E", tag, message, error)
        Log.e(tag, message, error)
    }

    private fun append(level: String, tag: String, message: String, error: Throwable?) {
        val stack = if (error == null) "" else {
            val writer = StringWriter()
            error.printStackTrace(PrintWriter(writer))
            "\n" + writer.toString()
        }
        val line = "${timestamp()} $level/$tag: $message$stack\n"
        synchronized(lock) {
            runCatching {
                logFile?.appendText(line, Charsets.UTF_8)
            }.onFailure { writeError ->
                Log.e(TAG, "Could not append GPU diagnostic log: ${writeError.message}", writeError)
            }
        }
    }

    private fun timestamp(): String =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date())
}
