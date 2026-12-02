# Super Resolution

Standalone Android project for classical multi-frame photographic super-resolution.

## Current implementation

- Imports 2–50 photographs from a short burst.
- Applies EXIF orientation and checks matching oriented dimensions.
- Selects a sharp reference frame and estimates global motion using a coarse-to-fine image pyramid with sub-pixel refinement.
- Builds an overlapping local tile-motion field so different scene regions can receive different translational corrections.
- Reconstructs output in bounded-memory 48-row horizontal bands.
- Applies two robust residual back-projection passes with Huber weighting and a light edge-aware correction prior.
- Automatically uses an OpenGL ES 3.1 compute shader for weighted forward-splat accumulation when a compatible GPU/context is available; otherwise uses the CPU implementation.
- Streams the resulting PNG instead of keeping the entire high-resolution output bitmap in memory.
- Uses Android's hardware-accelerated Compose rendering for the interface.

## Important limitations

The GPU backend accelerates the existing weighted-splat stage. It does **not** change the reconstruction model or, by itself, fix image quality. The algorithm remains an experimental baseline:

- Local registration is translational per tile; it does not yet estimate a full affine transform, dense optical flow, rotation, rolling shutter or depth-aware parallax.
- Local tile matches with weak correlation fall back towards the global shift and receive a lower confidence weight.
- Moving foliage, water, people and other independently moving objects can still ghost or lose detail.
- Back-projection currently uses a bilinear camera approximation; a calibrated optical PSF, exposure model and full MAP/L1-Huber objective remain future work.
- Coverage gaps still fall back to reference-frame pixels. A high output pixel count is not evidence of recovered optical detail.
- GPU execution has not yet been validated on a physical Android device; unsupported initialisation selects the CPU fallback.

## Build

Requires JDK 17, Android SDK platform 35 and Gradle 8.9.

```bash
gradle --no-daemon :app:assembleDebug
```

Debug APK: `app/build/outputs/apk/debug/app-debug.apk`.

## Next engineering milestones

1. Validate GPU/CPU numerical equivalence and benchmark on several Android GPU vendors; the GPU path remains disabled until its OpenGL error is resolved on-device.
2. Upgrade the local tile-motion field to dense optical flow with occlusion confidence and affine/rolling-shutter handling.
3. Add a calibrated optical PSF, exposure model and a more complete MAP objective (robust data fidelity and edge-aware regularisation).
4. Add diagnostics for coverage, alignment confidence, motion masks, residual maps and per-region fallback.
5. Add preview caching and tiled GPU display for very large results.
