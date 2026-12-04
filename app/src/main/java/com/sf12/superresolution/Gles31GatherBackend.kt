package com.sf12.superresolution

import android.graphics.Bitmap
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.GLES31
import android.opengl.GLUtils
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.ceil

/**
 * Motion-aware output-centric gather running on OpenGL ES 3.1.
 *
 * CPU remains responsible for registration, input decoding, reference statistics,
 * PNG encoding and the optional back-projection refinement. Each compute invocation
 * owns one output pixel, so accumulation needs no floating-point atomics.
 */
internal class Gles31GatherBackend private constructor() : Closeable {
    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var surface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var program = 0
    private var frameTexture = 0
    private var frameTextureWidth = 0
    private var frameTextureHeight = 0
    private val buffers = IntArray(3)
    private var maxStorageBlockBytes = 0L
    private var maxTextureSize = 0
    private var outputWidth = 0
    private var bandHeight = 0
    private var accumulationBytes = 0

    private var uOutputWidth = -1
    private var uBandHeight = -1
    private var uScale = -1
    private var uSourceWidth = -1
    private var uSourceHeight = -1
    private var uRegionY = -1
    private var uBandY = -1
    private var uGridColumns = -1
    private var uGridRows = -1
    private var uPreviewWidth = -1
    private var uPreviewHeight = -1
    private var uFrameWeight = -1
    private var uIsReference = -1
    private var uStatsOnly = -1

    init {
        try {
            createContext()
            program = createProgram()
            val textureIds = IntArray(1)
            GLES31.glGenTextures(1, textureIds, 0)
            frameTexture = textureIds[0]
            GLES31.glGenBuffers(buffers.size, buffers, 0)

            // ES 3.1 defines this storage-block limit as a 64-bit query.
            val storageLimit = LongArray(1)
            GLES30.glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, storageLimit, 0)
            maxStorageBlockBytes = storageLimit[0]
            val textureLimit = IntArray(1)
            GLES31.glGetIntegerv(GLES31.GL_MAX_TEXTURE_SIZE, textureLimit, 0)
            maxTextureSize = textureLimit[0]
            checkGl("GPU capability queries")
            check(maxStorageBlockBytes > 0L && maxTextureSize > 0) {
                "GPU storage and texture limits could not be queried."
            }

            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, frameTexture)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
            GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, 0)
            checkGl("GPU gather initialisation")
        } catch (error: Throwable) {
            // Constructor failures can happen after EGL has already been created.
            // Release partial resources here because the factory never receives
            // an instance when construction itself throws.
            runCatching { close() }
            throw error
        }
    }

    fun canHandleBand(width: Int, height: Int): Boolean {
        val bytes = runCatching {
            Math.multiplyExact(Math.multiplyExact(width, height), 16)
        }.getOrNull() ?: return false
        return width > 0 && height > 0 && width <= maxTextureSize &&
            bytes <= maxStorageBlockBytes
    }

    fun beginBand(width: Int, height: Int) {
        makeCurrent()
        require(canHandleBand(width, height)) { "Output band exceeds this GPU's storage limits." }
        outputWidth = width
        bandHeight = height
        accumulationBytes = Math.multiplyExact(Math.multiplyExact(width, height), 16)

        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, buffers[0])
        GLES31.glBufferData(
            GLES31.GL_SHADER_STORAGE_BUFFER,
            accumulationBytes,
            ByteBuffer.allocateDirect(accumulationBytes).order(ByteOrder.nativeOrder()),
            GLES31.GL_DYNAMIC_DRAW
        )
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, buffers[0])

        val statsBytes = accumulationBytes
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, buffers[2])
        GLES31.glBufferData(
            GLES31.GL_SHADER_STORAGE_BUFFER,
            statsBytes,
            ByteBuffer.allocateDirect(statsBytes).order(ByteOrder.nativeOrder()),
            GLES31.GL_DYNAMIC_DRAW
        )
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 2, buffers[2])

        // Keep every declared SSBO binding valid during the reference-statistics pass.
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, buffers[1])
        GLES31.glBufferData(
            GLES31.GL_SHADER_STORAGE_BUFFER, 16,
            ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder()),
            GLES31.GL_DYNAMIC_DRAW
        )
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, buffers[1])

        GLES31.glUseProgram(program)
        GLES31.glUniform1i(uOutputWidth, width)
        GLES31.glUniform1i(uBandHeight, height)
        checkGl("GPU gather band allocation")
    }

    fun prepareReferenceStats(
        referenceBitmap: Bitmap,
        sourceRegionY: Int,
        bandY: Int,
        scale: Int,
        sourceWidth: Int,
        sourceHeight: Int
    ) {
        makeCurrent()
        uploadFrameTexture(referenceBitmap)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 2, buffers[2])
        GLES31.glUseProgram(program)
        GLES31.glUniform1i(uScale, scale)
        GLES31.glUniform1i(uSourceWidth, sourceWidth)
        GLES31.glUniform1i(uSourceHeight, sourceHeight)
        GLES31.glUniform1i(uRegionY, sourceRegionY)
        GLES31.glUniform1i(uBandY, bandY)
        GLES31.glUniform1i(uStatsOnly, 1)
        checkGl("GPU reference-statistics uniforms")
        GLES31.glDispatchCompute(
            ceil(outputWidth / 8.0).toInt(),
            ceil(bandHeight / 8.0).toInt(),
            1
        )
        checkGl("GPU reference-statistics dispatch")
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        checkGl("GPU reference-statistics memory barrier")
    }

    fun accumulateFrame(
        bitmap: Bitmap,
        sourceRegionY: Int,
        bandY: Int,
        scale: Int,
        sourceWidth: Int,
        sourceHeight: Int,
        frameWeight: Float,
        isReference: Boolean,
        motionGrid: FloatArray,
        gridColumns: Int,
        gridRows: Int,
        previewWidth: Int,
        previewHeight: Int
    ) {
        makeCurrent()
        require(bitmap.width <= maxTextureSize && bitmap.height <= maxTextureSize) {
            "Source region exceeds this GPU's maximum texture dimensions."
        }
        require(gridColumns > 0 && gridRows > 0 && motionGrid.size == gridColumns * gridRows * 4) {
            "Motion grid is malformed."
        }

        uploadFrameTexture(bitmap)

        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, buffers[1])
        GLES31.glBufferData(
            GLES31.GL_SHADER_STORAGE_BUFFER,
            motionGrid.size * 4,
            floatBuffer(motionGrid),
            GLES31.GL_DYNAMIC_DRAW
        )
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 1, buffers[1])
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, buffers[0])
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 2, buffers[2])

        GLES31.glUseProgram(program)
        GLES31.glUniform1i(uScale, scale)
        GLES31.glUniform1i(uSourceWidth, sourceWidth)
        GLES31.glUniform1i(uSourceHeight, sourceHeight)
        GLES31.glUniform1i(uRegionY, sourceRegionY)
        GLES31.glUniform1i(uBandY, bandY)
        GLES31.glUniform1i(uGridColumns, gridColumns)
        GLES31.glUniform1i(uGridRows, gridRows)
        GLES31.glUniform1i(uPreviewWidth, previewWidth)
        GLES31.glUniform1i(uPreviewHeight, previewHeight)
        GLES31.glUniform1f(uFrameWeight, frameWeight)
        GLES31.glUniform1i(uIsReference, if (isReference) 1 else 0)
        GLES31.glUniform1i(uStatsOnly, 0)
        checkGl("GPU gather uniforms")

        GLES31.glDispatchCompute(
            ceil(outputWidth / 8.0).toInt(),
            ceil(bandHeight / 8.0).toInt(),
            1
        )
        checkGl("GPU gather dispatch")
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        checkGl("GPU gather memory barrier")
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, 0)
    }

    private fun uploadFrameTexture(bitmap: Bitmap) {
        require(bitmap.width <= maxTextureSize && bitmap.height <= maxTextureSize) {
            "Source region exceeds this GPU's maximum texture dimensions."
        }

        if (bitmap.width != frameTextureWidth || bitmap.height != frameTextureHeight) {
            // Immutable texture storage cannot be resized or redefined. Recreate
            // the texture object whenever the incoming source dimensions change.
            if (frameTextureWidth != 0 || frameTextureHeight != 0) {
                GLES31.glDeleteTextures(1, intArrayOf(frameTexture), 0)
                val textureIds = IntArray(1)
                GLES31.glGenTextures(1, textureIds, 0)
                check(textureIds[0] != 0) { "Could not recreate the GPU source texture." }
                frameTexture = textureIds[0]
            }

            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, frameTexture)
            GLES31.glTexParameteri(
                GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST
            )
            GLES31.glTexParameteri(
                GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST
            )
            GLES31.glTexParameteri(
                GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE
            )
            GLES31.glTexParameteri(
                GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE
            )
            GLES30.glTexStorage2D(
                GLES31.GL_TEXTURE_2D, 1, GLES31.GL_RGBA8, bitmap.width, bitmap.height
            )
            checkGl("GPU source immutable texture storage allocation")
            frameTextureWidth = bitmap.width
            frameTextureHeight = bitmap.height
        } else {
            GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, frameTexture)
        }

        GLUtils.texSubImage2D(GLES31.GL_TEXTURE_2D, 0, 0, 0, bitmap)
        checkGl("GPU source texture sub-image upload")

        logPreBindTextureState()
        GLES31.glBindImageTexture(
            0, frameTexture, 0, false, 0, GLES31.GL_READ_ONLY, GLES31.GL_RGBA8
        )
        checkGl("GPU source image binding")
    }

    /**
     * Records immutable storage state and image-unit capabilities immediately
     * before binding the source texture as a compute image.
     */
    private fun logPreBindTextureState() {
        val immutableFormat = IntArray(1)
        GLES31.glGetTexParameteriv(
            GLES31.GL_TEXTURE_2D, GL_TEXTURE_IMMUTABLE_FORMAT, immutableFormat, 0
        )
        checkGl("GPU texture immutable-format query")
        val maxImageUnits = IntArray(1)
        val maxComputeImageUniforms = IntArray(1)
        GLES31.glGetIntegerv(GL_MAX_IMAGE_UNITS, maxImageUnits, 0)
        GLES31.glGetIntegerv(
            GL_MAX_COMPUTE_IMAGE_UNIFORMS, maxComputeImageUniforms, 0
        )
        checkGl("GPU image-unit capability queries")
        GpuDiagnosticLog.i(
            TAG,
            "GPU_PRE_BIND_TEXTURE_STATE immutableFormat=${immutableFormat[0]} " +
                "maxImageUnits=${maxImageUnits[0]} " +
                "maxComputeImageUniforms=${maxComputeImageUniforms[0]}"
        )
    }

    fun readAccumulation(): FloatArray {
        makeCurrent()
        GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, buffers[0])
        val mapped = GLES30.glMapBufferRange(
            GLES31.GL_SHADER_STORAGE_BUFFER,
            0,
            accumulationBytes,
            GLES30.GL_MAP_READ_BIT
        ) as? ByteBuffer ?: throw IllegalStateException("Could not map GPU gather results.")
        val result = try {
            val floats = mapped.order(ByteOrder.nativeOrder()).asFloatBuffer()
            FloatArray(floats.remaining()).also { floats.get(it) }
        } finally {
            check(GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)) {
                "The GPU gather buffer became invalid during readback."
            }
        }
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, 0)
        return result
    }

    /**
     * Executes a small deterministic CPU/GPU comparison on the actual driver.
     * This validates shader execution, image upload orientation, SSBO layout,
     * pixel-centre mapping and gather accumulation before enabling GPU output.
     */
    private fun validateComputePath() {
        val width = 8
        val height = 8
        val scale = 2
        val outputWidth = width * scale
        val outputHeight = height * scale
        val pixels = IntArray(width * height) { index ->
            val x = index % width
            val y = index / width
            val red = (x * 29 + y * 7) and 255
            val green = (y * 31 + x * 3) and 255
            val blue = if ((x + y) % 2 == 0) 240 else 20
            (255 shl 24) or (red shl 16) or (green shl 8) or blue
        }
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
            val motion = SrMotionField.identity(width, height, width, height)
            val referenceStats = AdaptiveGatherReconstruction.buildReferenceStats(
                pixels, width, height, 0, 0, outputHeight, outputWidth, scale
            )
            val cpuAccumulation = FloatArray(outputWidth * outputHeight * 4)
            AdaptiveGatherReconstruction.accumulateFrame(
                pixels, width, height, 0, 0, outputWidth, outputHeight, scale,
                0f, 0f, 1f, false, referenceStats, cpuAccumulation, motion
            )

            beginBand(outputWidth, outputHeight)
            prepareReferenceStats(bitmap, 0, 0, scale, width, height)
            accumulateFrame(
                bitmap, 0, 0, scale, width, height, 1f, false,
                motion.toGpuGrid(), motion.gpuGridColumns, motion.gpuGridRows,
                motion.gpuPreviewWidth, motion.gpuPreviewHeight
            )
            val gpuAccumulation = readAccumulation()
            check(gpuAccumulation.size == cpuAccumulation.size) {
                "GPU self-test returned an unexpected accumulation-buffer size."
            }
            var maximumError = 0f
            for (index in cpuAccumulation.indices) {
                maximumError = maxOf(maximumError, abs(cpuAccumulation[index] - gpuAccumulation[index]))
            }
            check(maximumError <= 0.015f) {
                "GPU gather self-test differed from CPU by $maximumError (limit 0.015)."
            }
        } finally {
            bitmap.recycle()
        }
    }

    override fun close() {
        if (display != EGL14.EGL_NO_DISPLAY) {
            if (context != EGL14.EGL_NO_CONTEXT) runCatching { makeCurrent() }
            if (frameTexture != 0 && context != EGL14.EGL_NO_CONTEXT) {
                GLES31.glDeleteTextures(1, intArrayOf(frameTexture), 0)
            }
            if (buffers.any { it != 0 } && context != EGL14.EGL_NO_CONTEXT) {
                GLES31.glDeleteBuffers(buffers.size, buffers, 0)
            }
            if (program != 0 && context != EGL14.EGL_NO_CONTEXT) GLES31.glDeleteProgram(program)
            if (context != EGL14.EGL_NO_CONTEXT) {
                EGL14.eglMakeCurrent(
                    display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT
                )
            }
            if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
        }
        display = EGL14.EGL_NO_DISPLAY
        surface = EGL14.EGL_NO_SURFACE
        context = EGL14.EGL_NO_CONTEXT
        frameTexture = 0
        program = 0
        buffers.fill(0)
    }

    private fun createContext() {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(display != EGL14.EGL_NO_DISPLAY) { "No EGL display is available." }
        val major = IntArray(1)
        val minor = IntArray(1)
        check(EGL14.eglInitialize(display, major, 0, minor, 0)) { "Could not initialise EGL." }

        val configAttributes = intArrayOf(
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_RED_SIZE, 8,
            EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8,
            EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        check(
            EGL14.eglChooseConfig(
                display, configAttributes, 0, configs, 0, configs.size, count, 0
            ) && count[0] > 0
        ) { "No OpenGL ES 3 pbuffer configuration is available." }

        val selected = configs[0] ?: error("EGL returned no compatible configuration.")
        surface = EGL14.eglCreatePbufferSurface(
            display, selected,
            intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
        )
        check(surface != EGL14.EGL_NO_SURFACE) { "Could not create the off-screen GPU surface." }
        val eglExtensions = EGL14.eglQueryString(display, EGL14.EGL_EXTENSIONS).orEmpty()
        context = if (eglExtensions.contains("EGL_KHR_create_context")) {
            EGL14.eglCreateContext(
                display, selected, EGL14.EGL_NO_CONTEXT,
                intArrayOf(
                    EGL14.EGL_CONTEXT_CLIENT_VERSION, 3,
                    EGL_CONTEXT_MINOR_VERSION_KHR, 1,
                    EGL14.EGL_NONE
                ), 0
            )
        } else EGL14.EGL_NO_CONTEXT
        if (context == EGL14.EGL_NO_CONTEXT) {
            // Some older EGL implementations expose ES 3.1 but do not expose
            // KHR_create_context. Try the platform's default ES 3.x context.
            context = EGL14.eglCreateContext(
                display, selected, EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0
            )
        }
        check(context != EGL14.EGL_NO_CONTEXT) { "Could not create an OpenGL ES context." }
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) {
            "Could not activate the GPU context."
        }

        GpuDiagnosticLog.i(TAG, "EGL_INITIALIZED version=${major[0]}.${minor[0]}")
        GpuDiagnosticLog.i(TAG, "EGL_VENDOR=${EGL14.eglQueryString(display, EGL14.EGL_VENDOR)}")
        GpuDiagnosticLog.i(TAG, "EGL_VERSION=${EGL14.eglQueryString(display, EGL14.EGL_VERSION)}")
        GpuDiagnosticLog.i(TAG, "EGL_CLIENT_APIS=${EGL14.eglQueryString(display, EGL14.EGL_CLIENT_APIS)}")
        GpuDiagnosticLog.i(TAG, "EGL_EXTENSIONS=${EGL14.eglQueryString(display, EGL14.EGL_EXTENSIONS)}")
        val contextClientVersion = IntArray(1)
        val contextVersionQueried = EGL14.eglQueryContext(
            display, context, EGL14.EGL_CONTEXT_CLIENT_VERSION, contextClientVersion, 0
        )
        GpuDiagnosticLog.i(
            TAG,
            "EGL_CONTEXT_CLIENT_VERSION queried=$contextVersionQueried value=${contextClientVersion[0]}"
        )
        val configAttributesToLog = listOf(
            "EGL_CONFIG_ID" to EGL14.EGL_CONFIG_ID,
            "EGL_SURFACE_TYPE" to EGL14.EGL_SURFACE_TYPE,
            "EGL_RENDERABLE_TYPE" to EGL14.EGL_RENDERABLE_TYPE,
            "EGL_RED_SIZE" to EGL14.EGL_RED_SIZE,
            "EGL_GREEN_SIZE" to EGL14.EGL_GREEN_SIZE,
            "EGL_BLUE_SIZE" to EGL14.EGL_BLUE_SIZE,
            "EGL_ALPHA_SIZE" to EGL14.EGL_ALPHA_SIZE
        )
        for ((name, attribute) in configAttributesToLog) {
            val value = IntArray(1)
            val queried = EGL14.eglGetConfigAttrib(display, selected, attribute, value, 0)
            GpuDiagnosticLog.i(TAG, "$name queried=$queried value=${value[0]}")
        }
        GpuDiagnosticLog.i(TAG, "GL_VENDOR=${GLES31.glGetString(GLES31.GL_VENDOR)}")
        GpuDiagnosticLog.i(TAG, "GL_RENDERER=${GLES31.glGetString(GLES31.GL_RENDERER)}")
        GpuDiagnosticLog.i(TAG, "GL_VERSION=${GLES31.glGetString(GLES31.GL_VERSION)}")
        GpuDiagnosticLog.i(
            TAG,
            "GL_SHADING_LANGUAGE_VERSION=${GLES31.glGetString(GLES31.GL_SHADING_LANGUAGE_VERSION)}"
        )
        GpuDiagnosticLog.i(TAG, "GL_EXTENSIONS=${GLES31.glGetString(GLES31.GL_EXTENSIONS)}")

        val version = GLES31.glGetString(GLES31.GL_VERSION).orEmpty()
        val match = Regex("OpenGL ES ([0-9]+)\\.([0-9]+)").find(version)
        val majorVersion = match?.groupValues?.getOrNull(1)?.toIntOrNull() ?: 0
        val minorVersion = match?.groupValues?.getOrNull(2)?.toIntOrNull() ?: 0
        check(majorVersion > 3 || (majorVersion == 3 && minorVersion >= 1)) {
            "OpenGL ES 3.1 compute is unavailable (reported $version)."
        }
    }

    private fun createProgram(): Int {
        val shader = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER)
        check(shader != 0) { "Could not create the GPU gather compute shader." }
        GLES31.glShaderSource(shader, COMPUTE_SHADER)
        GLES31.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, compiled, 0)
        if (compiled[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(shader)
            GLES31.glDeleteShader(shader)
            throw IllegalStateException("GPU gather shader compilation failed: $log")
        }

        val linked = GLES31.glCreateProgram()
        GLES31.glAttachShader(linked, shader)
        GLES31.glLinkProgram(linked)
        GLES31.glDeleteShader(shader)
        val status = IntArray(1)
        GLES31.glGetProgramiv(linked, GLES31.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES31.glGetProgramInfoLog(linked)
            GLES31.glDeleteProgram(linked)
            throw IllegalStateException("GPU gather program linking failed: $log")
        }

        uOutputWidth = GLES31.glGetUniformLocation(linked, "uOutputWidth")
        uBandHeight = GLES31.glGetUniformLocation(linked, "uBandHeight")
        uScale = GLES31.glGetUniformLocation(linked, "uScale")
        uSourceWidth = GLES31.glGetUniformLocation(linked, "uSourceWidth")
        uSourceHeight = GLES31.glGetUniformLocation(linked, "uSourceHeight")
        uRegionY = GLES31.glGetUniformLocation(linked, "uRegionY")
        uBandY = GLES31.glGetUniformLocation(linked, "uBandY")
        uGridColumns = GLES31.glGetUniformLocation(linked, "uGridColumns")
        uGridRows = GLES31.glGetUniformLocation(linked, "uGridRows")
        uPreviewWidth = GLES31.glGetUniformLocation(linked, "uPreviewWidth")
        uPreviewHeight = GLES31.glGetUniformLocation(linked, "uPreviewHeight")
        uFrameWeight = GLES31.glGetUniformLocation(linked, "uFrameWeight")
        uIsReference = GLES31.glGetUniformLocation(linked, "uIsReference")
        uStatsOnly = GLES31.glGetUniformLocation(linked, "uStatsOnly")
        check(
            listOf(
                uOutputWidth, uBandHeight, uScale, uSourceWidth, uSourceHeight,
                uRegionY, uBandY, uGridColumns, uGridRows, uPreviewWidth, uPreviewHeight,
                uFrameWeight, uIsReference, uStatsOnly
            ).all { it >= 0 }
        ) { "GPU gather shader is missing required uniforms." }
        return linked
    }

    private fun makeCurrent() {
        check(display != EGL14.EGL_NO_DISPLAY && context != EGL14.EGL_NO_CONTEXT) {
            "GPU context is not available."
        }
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) {
            "Could not activate the GPU context."
        }
    }

    private fun checkGl(stage: String) {
        val errors = ArrayList<Int>(2)
        repeat(16) {
            val error = GLES31.glGetError()
            if (error != GLES31.GL_NO_ERROR) errors += error
        }
        check(errors.isEmpty()) {
            "$stage failed with OpenGL error(s) " +
                errors.joinToString { "0x${Integer.toHexString(it)}" } + "."
        }
    }

    private fun floatBuffer(values: FloatArray): ByteBuffer {
        val bytes = ByteBuffer.allocateDirect(Math.multiplyExact(values.size, 4))
            .order(ByteOrder.nativeOrder())
        bytes.asFloatBuffer().put(values)
        return bytes
    }

    companion object {
        private const val EGL_OPENGL_ES3_BIT_KHR = 0x0040
        private const val EGL_CONTEXT_MINOR_VERSION_KHR = 0x30FB
        private const val GL_MAX_SHADER_STORAGE_BLOCK_SIZE = 0x90DE
        private const val GL_TEXTURE_IMMUTABLE_FORMAT = 0x912F
        private const val GL_MAX_IMAGE_UNITS = 0x8F38
        private const val GL_MAX_COMPUTE_IMAGE_UNIFORMS = 0x91BD

        @Volatile
        var lastInitialisationError: String? = null
            private set

        private const val TAG = "SR_GPU_DIAG"

        fun createOrNull(): Gles31GatherBackend? {
            lastInitialisationError = null
            var backend: Gles31GatherBackend? = null
            return try {
                GpuDiagnosticLog.i(TAG, "GPU_INIT_START backend=GLES31_GATHER")
                val candidate = Gles31GatherBackend()
                backend = candidate
                GpuDiagnosticLog.i(TAG, "GPU_SELF_TEST_START")
                candidate.validateComputePath()
                GpuDiagnosticLog.i(TAG, "GPU_SELF_TEST_PASS")
                candidate
            } catch (error: Throwable) {
                GpuDiagnosticLog.e(TAG, "GPU_INIT_OR_SELF_TEST_FAILURE", error)
                runCatching { backend?.close() }
                lastInitialisationError = error.message ?: error.javaClass.simpleName
                GpuDiagnosticLog.i(TAG, "GPU_INIT_FAILURE_MESSAGE=$lastInitialisationError")
                null
            }
        }

        private val COMPUTE_SHADER = """
            #version 310 es
            precision highp float;
            precision highp int;
            layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

            layout(rgba8, binding = 0) readonly uniform highp image2D uFrame;
            layout(std430, binding = 0) buffer AccumulationBuffer { float accumulation[]; };
            layout(std430, binding = 1) readonly buffer MotionBuffer { vec4 motionGrid[]; };
            layout(std430, binding = 2) buffer ReferenceStatsBuffer { vec4 referenceStats[]; };

            uniform int uOutputWidth;
            uniform int uBandHeight;
            uniform int uScale;
            uniform int uSourceWidth;
            uniform int uSourceHeight;
            uniform int uRegionY;
            uniform int uBandY;
            uniform int uGridColumns;
            uniform int uGridRows;
            uniform int uPreviewWidth;
            uniform int uPreviewHeight;
            uniform float uFrameWeight;
            uniform int uIsReference;
            uniform int uStatsOnly;

            float toLinearChannel(float value) {
                return value <= 0.04045 ? value / 12.92
                    : pow((value + 0.055) / 1.055, 2.4);
            }

            vec3 toLinear(vec3 encoded) {
                return vec3(
                    toLinearChannel(encoded.r),
                    toLinearChannel(encoded.g),
                    toLinearChannel(encoded.b)
                );
            }

            float luma(vec3 encoded) {
                vec3 linear = toLinear(encoded);
                return dot(linear, vec3(0.2126, 0.7152, 0.0722));
            }

            vec3 loadClamped(ivec2 coordinate, ivec2 size) {
                ivec2 safeCoordinate = clamp(coordinate, ivec2(0), size - ivec2(1));
                return imageLoad(uFrame, safeCoordinate).rgb;
            }

            vec3 sampleEncoded(vec2 position, ivec2 size) {
                vec2 p = clamp(position, vec2(0.0), vec2(size - ivec2(1)));
                ivec2 p0 = ivec2(floor(p));
                ivec2 p1 = min(p0 + ivec2(1), size - ivec2(1));
                vec2 f = p - vec2(p0);
                vec3 top = mix(
                    loadClamped(p0, size),
                    loadClamped(ivec2(p1.x, p0.y), size),
                    f.x
                );
                vec3 bottom = mix(
                    loadClamped(ivec2(p0.x, p1.y), size),
                    loadClamped(p1, size),
                    f.x
                );
                return floor(mix(top, bottom, f.y) * 255.0 + 0.5) / 255.0;
            }

            vec4 sampleMotion(vec2 referencePosition) {
                vec2 gridPosition = vec2(
                    referencePosition.x * float(uPreviewWidth) / max(1.0, float(uSourceWidth)) *
                        float(uGridColumns - 1) / max(1.0, float(uPreviewWidth - 1)),
                    referencePosition.y * float(uPreviewHeight) / max(1.0, float(uSourceHeight)) *
                        float(uGridRows - 1) / max(1.0, float(uPreviewHeight - 1))
                );
                gridPosition = clamp(
                    gridPosition,
                    vec2(0.0),
                    vec2(float(uGridColumns - 1), float(uGridRows - 1))
                );
                ivec2 p0 = ivec2(floor(gridPosition));
                ivec2 p1 = min(p0 + ivec2(1), ivec2(uGridColumns - 1, uGridRows - 1));
                vec2 f = gridPosition - vec2(p0);
                vec4 top = mix(
                    motionGrid[p0.y * uGridColumns + p0.x],
                    motionGrid[p0.y * uGridColumns + p1.x],
                    f.x
                );
                vec4 bottom = mix(
                    motionGrid[p1.y * uGridColumns + p0.x],
                    motionGrid[p1.y * uGridColumns + p1.x],
                    f.x
                );
                return mix(top, bottom, f.y);
            }

            void main() {
                ivec2 outputPosition = ivec2(gl_GlobalInvocationID.xy);
                if (outputPosition.x >= uOutputWidth || outputPosition.y >= uBandHeight) return;

                int outputIndex = outputPosition.y * uOutputWidth + outputPosition.x;
                float referenceX = (float(outputPosition.x) + 0.5) / float(uScale) - 0.5;
                float referenceY = (float(outputPosition.y) + float(uBandY) + 0.5) / float(uScale) - 0.5;
                vec2 referencePosition = vec2(referenceX, referenceY);
                ivec2 sourceSize = imageSize(uFrame);
                float localReferenceY = referenceY - float(uRegionY);

                if (uStatsOnly != 0) {
                    vec3 referenceEncoded = sampleEncoded(
                        vec2(referenceX, localReferenceY), sourceSize
                    );
                    vec3 referenceLinear = toLinear(referenceEncoded);
                    ivec2 referenceCenter = ivec2(floor(vec2(referenceX, localReferenceY) + 0.5));
                    float meanLuma = 0.0;
                    float meanSquaredLuma = 0.0;
                    for (int ky = -1; ky <= 1; ++ky) {
                        for (int kx = -1; kx <= 1; ++kx) {
                            vec3 neighbor = loadClamped(
                                referenceCenter + ivec2(kx, ky), sourceSize
                            );
                            float neighborLuma = luma(neighbor);
                            meanLuma += neighborLuma;
                            meanSquaredLuma += neighborLuma * neighborLuma;
                        }
                    }
                    meanLuma /= 9.0;
                    meanSquaredLuma /= 9.0;
                    float localStd = sqrt(max(0.0, meanSquaredLuma - meanLuma * meanLuma));
                    referenceStats[outputIndex] = vec4(referenceLinear, localStd);
                    return;
                }

                vec4 motion = sampleMotion(referencePosition);
                float sourceX = referenceX + motion.x;
                float sourceY = referenceY + motion.y;
                float localSourceY = sourceY - float(uRegionY);
                ivec2 center = ivec2(floor(vec2(sourceX, localSourceY) + 0.5));
                vec3 sampleColors[9];
                float sampleLumas[9];

                for (int ky = 0; ky < 3; ++ky) {
                    for (int kx = 0; kx < 3; ++kx) {
                        ivec2 samplePosition = center + ivec2(kx - 1, ky - 1);
                        vec3 color = loadClamped(samplePosition, sourceSize);
                        int index = ky * 3 + kx;
                        sampleColors[index] = color;
                        sampleLumas[index] = luma(color);
                    }
                }

                float gx0 = (sampleLumas[2] - sampleLumas[0]) * 0.5;
                float gx1 = (sampleLumas[5] - sampleLumas[3]) * 0.5;
                float gx2 = (sampleLumas[8] - sampleLumas[6]) * 0.5;
                float gy0 = (sampleLumas[6] - sampleLumas[0]) * 0.5;
                float gy1 = (sampleLumas[7] - sampleLumas[1]) * 0.5;
                float gy2 = (sampleLumas[8] - sampleLumas[2]) * 0.5;

                float tensorXX = (gx0 * gx0 + gx1 * gx1 + gx2 * gx2) / 3.0;
                float tensorYY = (gy0 * gy0 + gy1 * gy1 + gy2 * gy2) / 3.0;
                float tensorXY = gx1 * gy1;
                float traceValue = tensorXX + tensorYY;
                float gap = sqrt(max(
                    0.0,
                    (tensorXX - tensorYY) * (tensorXX - tensorYY) + 4.0 * tensorXY * tensorXY
                ));
                float lambda1 = max(0.0, 0.5 * (traceValue + gap));
                float lambda2 = max(0.0, 0.5 * (traceValue - gap));
                float root1 = sqrt(lambda1);
                float root2 = sqrt(lambda2);
                float coherence = clamp((root1 - root2) / (root1 + root2 + 1e-5), 0.0, 1.0);
                float edgeAmount = clamp(coherence * clamp(root1 / 0.12, 0.0, 1.0), 0.0, 1.0);
                float angle = 0.5 * atan(2.0 * tensorXY, tensorXX - tensorYY);
                vec2 normal = vec2(cos(angle), sin(angle));
                vec2 tangent = vec2(-normal.y, normal.x);
                float sigmaNormal = 0.50 - 0.20 * edgeAmount;
                float sigmaTangent = 0.50 + 0.30 * coherence;

                vec4 refStats = referenceStats[outputIndex];
                float robustness = 1.0;
                if (uIsReference == 0) {
                    vec3 movingLinear = toLinear(sampleEncoded(vec2(sourceX, localSourceY), sourceSize));
                    vec3 difference = movingLinear - refStats.rgb;
                    float colorDistance = dot(
                        difference * difference,
                        vec3(0.2126, 0.7152, 0.0722)
                    );
                    float sigma = clamp(0.025 + 0.65 * refStats.a, 0.025, 0.20);
                    robustness = max(0.02, exp(-0.5 * colorDistance / (sigma * sigma)));
                }

                float combinedWeight = uFrameWeight * robustness * clamp(motion.z, 0.0, 1.0);
                int accumulationPlane = uOutputWidth * uBandHeight;
                vec4 pixelAccumulation = vec4(
                    accumulation[outputIndex],
                    accumulation[accumulationPlane + outputIndex],
                    accumulation[2 * accumulationPlane + outputIndex],
                    accumulation[3 * accumulationPlane + outputIndex]
                );

                for (int ky = 0; ky < 3; ++ky) {
                    int sampleY = center.y + ky - 1;
                    if (sampleY < 0 || sampleY >= sourceSize.y) continue;
                    float offsetY = float(uRegionY + sampleY) - sourceY;
                    for (int kx = 0; kx < 3; ++kx) {
                        int sampleX = center.x + kx - 1;
                        if (sampleX < 0 || sampleX >= sourceSize.x) continue;
                        float offsetX = float(sampleX) - sourceX;
                        vec2 offset = vec2(offsetX, offsetY);
                        float normalDistance = dot(offset, normal);
                        float tangentDistance = dot(offset, tangent);
                        float normalRatio = normalDistance / sigmaNormal;
                        float tangentRatio = tangentDistance / sigmaTangent;
                        float mahalanobis = normalRatio * normalRatio + tangentRatio * tangentRatio;
                        float kernelWeight = exp(-0.5 * mahalanobis);
                        float weight = kernelWeight * combinedWeight;
                        if (weight <= 1e-8) continue;
                        vec3 linearColor = toLinear(sampleColors[ky * 3 + kx]);
                        pixelAccumulation.rgb += linearColor * weight;
                        pixelAccumulation.a += weight;
                    }
                }
                accumulation[outputIndex] = pixelAccumulation.r;
                accumulation[accumulationPlane + outputIndex] = pixelAccumulation.g;
                accumulation[2 * accumulationPlane + outputIndex] = pixelAccumulation.b;
                accumulation[3 * accumulationPlane + outputIndex] = pixelAccumulation.a;
            }
        """.trimIndent()
    }
}
