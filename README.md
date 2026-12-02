# Super Resolution

Standalone Android project for classical multi-frame photographic super-resolution.

## Current implementation

- Imports 2–50 photographs from a short burst.
- Applies EXIF orientation and checks matching oriented dimensions.
- Selects a sharp reference frame and estimates global translation with coarse preview cross-correlation and parabolic sub-pixel refinement.
- Reconstructs output in bounded-memory horizontal tiles.
- Automatically uses an OpenGL ES 3.1 compute shader for weighted forward-splat accumulation when a compatible GPU/context is available; otherwise uses the CPU implementation.
- Streams the resulting PNG instead of keeping the entire high-resolution output bitmap in memory.
- Uses Android's hardware-accelerated Compose rendering for the interface.

## Important limitations

The GPU backend accelerates the existing weighted-splat stage. It does **not** change the reconstruction model or, by itself, fix image quality. The algorithm remains an experimental baseline:

- Registration is global translation-only; it does not yet handle rotation, scale, rolling shutter or local scene motion.
- Moving foliage, water, people and other independently moving objects can ghost or lose detail.
- The current forward-splat reconstruction is not yet a PSF-aware inverse solution and does not implement MAP/L1-Huber optimisation or Bilateral Total Variation.
- Coverage gaps still fall back to reference-frame pixels. A high output pixel count is not evidence of recovered optical detail.
- GPU execution has not yet been validated on a physical Android device; unsupported initialisation selects the CPU fallback.

## Build

Requires JDK 17, Android SDK platform 35 and Gradle 8.9.

```bash
gradle --no-daemon :app:assembleDebug
```

Debug APK: `app/build/outputs/apk/debug/app-debug.apk`.

## Next engineering milestones

1. Validate GPU/CPU numerical equivalence and benchmark on several Android GPU vendors.
2. Replace translation-only alignment with robust global motion plus local optical flow and occlusion confidence.
3. Replace forward splatting as the final estimator with a forward camera model and robust MAP reconstruction (L1/Huber data fidelity, PSF-aware sampling and edge-aware regularisation).
4. Add diagnostics for coverage, alignment confidence, motion masks, residual maps and per-region fallback.
5. Add preview caching and tiled GPU display for very large results.
