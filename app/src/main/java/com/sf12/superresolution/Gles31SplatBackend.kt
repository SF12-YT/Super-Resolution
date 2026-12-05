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
import kotlin.math.ceil

/** GPU implementation of the current tiled weighted-splat accumulation stage. */
internal class Gles31SplatBackend private constructor() : Closeable {
    val description = "OpenGL ES 3.1 GPU compute"

    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var surface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var program = 0
    private var texture = 0
    private var accumulator = 0
    private var accumulatorByteCount = 0
    private var maxStorageBlockBytes = 0
    private var maxTextureSize = 0

    private var uOutWidth = -1
    private var uBandHeight = -1
    private var uScale = -1
    private var uSourceY = -1
    private var uBandY = -1
    private var uDx = -1
    private var uDy = -1
    private var uFrameWeight = -1

    init {
        createContext()
        program = createProgram()
        val ids = IntArray(1)
        GLES31.glGenTextures(1, ids, 0)
        texture = ids[0]
        GLES31.glGenBuffers(1, ids, 0)
        accumulator = ids[0]
        val limit = IntArray(1)
        GLES31.glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, limit, 0)
        maxStorageBlockBytes = limit[0]
        GLES31.glGetIntegerv(GLES31.GL_MAX_TEXTURE_SIZE, limit, 0)
        maxTextureSize = limit[0]
        check(maxStorageBlockBytes > 0 && maxTextureSize > 0) { "Required GPU storage limits are unavailable." }
        checkGl("GPU initialisation")
    }

    fun canHandleBand(outputWidth: Int, bandHeight: Int): Boolean {
        val bytes = runCatching { Math.multiplyExact(Math.multiplyExact(Math.multiplyExact(outputWidth, bandHeight), 4), 4) }
            .getOrNull() ?: return false
        return bytes <= maxStorageBlockBytes && outputWidth <= maxTextureSize
    }

    fun beginBand(outputWidth: Int, bandHeight: Int) {
        makeCurrent()
        val elementCount = Math.multiplyExact(Math.multiplyExact(outputWidth, bandHeight), 4)
        accumulatorByteCount = Math.multiplyExact(elementCount, 4)
        require(accumulatorByteCount <= maxStorageBlockBytes) { "GPU tile exceeds this device's storage-buffer limit." }
        val zeroed = ByteBuffer.allocateDirect(accumulatorByteCount).order(ByteOrder.nativeOrder())
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, accumulator)
        GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, accumulatorByteCount, zeroed, GLES31.GL_DYNAMIC_DRAW)
        GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, 0, accumulator)
        GLES31.glUseProgram(program)
        GLES31.glUniform1i(uOutWidth, outputWidth)
        GLES31.glUniform1i(uBandHeight, bandHeight)
        checkGl("GPU tile allocation")
    }

    fun accumulate(
        bitmap: Bitmap,
        sourceY: Int,
        bandY: Int,
        scale: Int,
        dx: Float,
        dy: Float,
        frameWeight: Float
    ) {
        makeCurrent()
        require(bitmap.width <= maxTextureSize && bitmap.height <= maxTextureSize) {
            "Source tile exceeds this GPU's maximum texture dimensions."
        }
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, texture)
        checkGl("GPU texture bind")
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
        checkGl("GPU texture parameters")
        GLUtils.texImage2D(GLES31.GL_TEXTURE_2D, 0, bitmap, 0)
        checkGl("GPU source texture upload")
        GLES31.glBindImageTexture(0, texture, 0, false, 0, GLES31.GL_READ_ONLY, GLES31.GL_RGBA8)
        checkGl("GPU image binding")
        GLES31.glUseProgram(program)
        checkGl("GPU compute program binding")
        GLES31.glUniform1i(uScale, scale)
        GLES31.glUniform1i(uSourceY, sourceY)
        GLES31.glUniform1i(uBandY, bandY)
        GLES31.glUniform1f(uDx, dx)
        GLES31.glUniform1f(uDy, dy)
        GLES31.glUniform1f(uFrameWeight, frameWeight)
        checkGl("GPU compute uniform upload")
        GLES31.glDispatchCompute(ceil(bitmap.width / 8.0).toInt(), ceil(bitmap.height / 8.0).toInt(), 1)
        checkGl("GPU compute dispatch")
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
        checkGl("GPU accumulation memory barrier")
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, 0)
        checkGl("GPU texture unbind")
    }

    fun readAccumulation(): IntArray {
        makeCurrent()
        GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, accumulator)
        val mapped = GLES30.glMapBufferRange(
            GLES31.GL_SHADER_STORAGE_BUFFER, 0, accumulatorByteCount, GLES30.GL_MAP_READ_BIT
        ) as? ByteBuffer ?: throw IllegalStateException("Could not map the GPU accumulation buffer.")
        val result = try {
            val ints = mapped.order(ByteOrder.nativeOrder()).asIntBuffer()
            IntArray(ints.remaining()).also { ints.get(it) }
        } finally {
            check(GLES30.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)) {
                "The GPU accumulation buffer became invalid during readback."
            }
        }
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, 0)
        return result
    }

    override fun close() {
        if (display != EGL14.EGL_NO_DISPLAY) {
            if (context != EGL14.EGL_NO_CONTEXT) runCatching { makeCurrent() }
            if (texture != 0 && context != EGL14.EGL_NO_CONTEXT) GLES31.glDeleteTextures(1, intArrayOf(texture), 0)
            if (accumulator != 0 && context != EGL14.EGL_NO_CONTEXT) GLES31.glDeleteBuffers(1, intArrayOf(accumulator), 0)
            if (program != 0 && context != EGL14.EGL_NO_CONTEXT) GLES31.glDeleteProgram(program)
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
            if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
            if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
            EGL14.eglTerminate(display)
        }
        display = EGL14.EGL_NO_DISPLAY
        surface = EGL14.EGL_NO_SURFACE
        context = EGL14.EGL_NO_CONTEXT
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
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8,
            EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_NONE
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        check(EGL14.eglChooseConfig(display, configAttributes, 0, configs, 0, configs.size, count, 0) && count[0] > 0) {
            "No OpenGL ES 3 pbuffer configuration is available."
        }
        val selected = configs[0] ?: throw IllegalStateException("EGL returned no compatible configuration.")
        surface = EGL14.eglCreatePbufferSurface(
            display, selected, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
        )
        check(surface != EGL14.EGL_NO_SURFACE) { "Could not create the off-screen GPU surface." }
        context = EGL14.eglCreateContext(
            display, selected, EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0
        )
        check(context != EGL14.EGL_NO_CONTEXT) { "Could not create an OpenGL ES 3 context." }
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "Could not activate the GPU context." }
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
        check(shader != 0) { "Could not create the compute shader." }
        GLES31.glShaderSource(shader, COMPUTE_SHADER)
        GLES31.glCompileShader(shader)
        val compiled = IntArray(1)
        GLES31.glGetShaderiv(shader, GLES31.GL_COMPILE_STATUS, compiled, 0)
        if (compiled[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(shader)
            GLES31.glDeleteShader(shader)
            throw IllegalStateException("Compute shader compilation failed: $log")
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
            throw IllegalStateException("Compute program linking failed: $log")
        }
        uOutWidth = GLES31.glGetUniformLocation(linked, "uOutWidth")
        uBandHeight = GLES31.glGetUniformLocation(linked, "uBandHeight")
        uScale = GLES31.glGetUniformLocation(linked, "uScale")
        uSourceY = GLES31.glGetUniformLocation(linked, "uSourceY")
        uBandY = GLES31.glGetUniformLocation(linked, "uBandY")
        uDx = GLES31.glGetUniformLocation(linked, "uDx")
        uDy = GLES31.glGetUniformLocation(linked, "uDy")
        uFrameWeight = GLES31.glGetUniformLocation(linked, "uFrameWeight")
        check(
            uOutWidth >= 0 && uBandHeight >= 0 && uScale >= 0 && uSourceY >= 0 &&
                uBandY >= 0 && uDx >= 0 && uDy >= 0 && uFrameWeight >= 0
        ) { "Compute shader is missing required uniforms." }
        return linked
    }

    private fun makeCurrent() {
        check(display != EGL14.EGL_NO_DISPLAY && context != EGL14.EGL_NO_CONTEXT)
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "Could not activate the GPU context." }
    }

    private fun checkGl(stage: String) {
        val glError = GLES31.glGetError()
        check(glError == GLES31.GL_NO_ERROR) {
            stage + " failed with OpenGL error 0x" + Integer.toHexString(glError) + "."
        }
    }

    companion object {
        private const val EGL_OPENGL_ES3_BIT_KHR = 0x0040
        private const val GL_MAX_SHADER_STORAGE_BLOCK_SIZE = 0x90DE

        fun createOrNull(): Gles31SplatBackend? = runCatching { Gles31SplatBackend() }.getOrNull()

        private val COMPUTE_SHADER = """
            #version 310 es
            precision highp float;
            precision highp int;
            layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
            layout(rgba8, binding = 0) readonly uniform highp image2D uFrame;
            layout(std430, binding = 0) buffer Accumulation { uint accum[]; };

            uniform int uOutWidth;
            uniform int uBandHeight;
            uniform int uScale;
            uniform int uSourceY;
            uniform int uBandY;
            uniform float uDx;
            uniform float uDy;
            uniform float uFrameWeight;

            void main() {
                ivec2 src = ivec2(gl_GlobalInvocationID.xy);
                ivec2 srcSize = imageSize(uFrame);
                if (src.x >= srcSize.x || src.y >= srcSize.y) return;
                vec4 rgba = imageLoad(uFrame, src);

                vec2 sourcePosition = vec2(float(src.x), float(uSourceY + src.y)) - vec2(uDx, uDy);
                // Use the same pixel-centre convention as the CPU reconstruction:
                // HR = (LR + 0.5) * scale - 0.5.
                vec2 position = (sourcePosition + vec2(0.5)) * float(uScale) - vec2(0.5);
                position.y -= float(uBandY);
                ivec2 origin = ivec2(floor(position));
                vec2 fraction = fract(position);

                for (int oy = 0; oy < 2; ++oy) {
                    for (int ox = 0; ox < 2; ++ox) {
                        ivec2 target = origin + ivec2(ox, oy);
                        if (target.x < 0 || target.x >= uOutWidth || target.y < 0 || target.y >= uBandHeight) continue;
                        float wx = (ox == 0) ? (1.0 - fraction.x) : fraction.x;
                        float wy = (oy == 0) ? (1.0 - fraction.y) : fraction.y;
                        uint fixedWeight = uint(round(wx * wy * uFrameWeight * 4096.0));
                        if (fixedWeight == 0u) continue;

                        uint pixel = uint(target.y * uOutWidth + target.x);
                        uint plane = uint(uOutWidth * uBandHeight);
                        atomicAdd(accum[pixel], uint(round(rgba.r * 255.0 * float(fixedWeight))));
                        atomicAdd(accum[plane + pixel], uint(round(rgba.g * 255.0 * float(fixedWeight))));
                        atomicAdd(accum[2u * plane + pixel], uint(round(rgba.b * 255.0 * float(fixedWeight))));
                        atomicAdd(accum[3u * plane + pixel], fixedWeight);
                    }
                }
            }
        """.trimIndent()
    }
}
