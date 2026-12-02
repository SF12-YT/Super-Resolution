# Super Resolution

Standalone Android project for classical multi-frame photographic super-resolution.

## Current implementation

- Imports 2–50 photographs from a short burst and applies EXIF orientation.
- Selects a sharp reference frame from small luminance previews.
- Estimates a global translation/rotation/uniform-scale similarity transform with ORB feature matches and RANSAC.
- Refines the global transform from coarse to fine with OpenCV ECC; the ECC affine estimate is projected back to a similarity transform to avoid unconstrained shear.
- Warps each source preview into reference coordinates, then estimates dense residual motion with DIS optical flow.
- Checks local flow with forward/backward consistency and photometric residuals; low-confidence regions receive less fusion weight.
- Composes the global transform and local residual field into one reference-to-source motion mapping used by both gather and scatter paths.
- Reconstructs output in bounded-memory 48-row horizontal bands.
- Applies two robust residual back-projection passes with Huber weighting and a light edge-aware correction prior.
- Keeps the legacy OpenGL ES 3.1 weighted-splat backend isolated; alignment and reconstruction currently run on the CPU.
- Streams the resulting PNG instead of keeping the entire high-resolution output bitmap in memory.

## Registration diagnostics

The final status reports the accepted frame count, average estimated rotation, average scale and mean local-flow confidence. The progress line identifies the ORB/RANSAC, ECC and DIS stages. A frame is rejected when its global estimate is implausible, its ECC score and feature inliers are both weak, or its local confidence is too low.

## Important limitations

The reconstruction path is experimental and CPU-based:

- OpenCV registration operates on downscaled luminance previews; source pixels are warped through the resulting motion field during tiled reconstruction.
- The global transform is a 4-DOF similarity model (translation, rotation and uniform scale), not a full projective camera model.
- DIS is a preview-resolution residual flow field. It cannot fully correct large parallax, depth changes, rolling shutter, occlusion or independently moving objects.
- Forward/backward and photometric checks reduce unreliable contributions but do not guarantee correct correspondence in repetitive or textureless regions.
- Back-projection currently uses a bilinear camera approximation; a calibrated optical PSF, exposure model and full MAP/L1-Huber objective remain future work.
- Coverage gaps fall back to reference-frame pixels. A high output pixel count is not evidence of recovered optical detail.
- GPU compute remains disabled pending resolution and physical-device validation of the earlier OpenGL error.

## Build

Requires JDK 17, Android SDK platform 35 and Gradle 8.9.

```bash
gradle --no-daemon :app:assembleDebug
```

Debug APK: `app/build/outputs/apk/debug/app-debug.apk` (currently packaged for `arm64-v8a`, targeting the Galaxy S10e test device).

## Next engineering milestones

1. Add visual registration diagnostics: reference/source overlay, motion vectors, residual heatmap and invalid-region masks.
2. Benchmark alignment quality and runtime on representative static scenes and handheld bursts.
3. Add exposure/white-balance compensation and a more calibrated image-formation model.
4. Investigate dense-flow refinement quality and memory/runtime trade-offs on mid-range Android hardware.
5. Validate GPU/CPU numerical equivalence before reactivating the GLES backend.
