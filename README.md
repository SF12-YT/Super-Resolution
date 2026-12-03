# Super Resolution

Standalone Android project for classical multi-frame photographic super-resolution.

## Current implementation

- Imports 2–50 photographs from a short burst and applies supported EXIF orientation.
- Selects a sharp reference frame from luminance previews.
- Estimates a global translation/rotation/uniform-scale similarity transform with ORB feature matches and RANSAC.
- Refines the global transform coarse-to-fine with OpenCV ECC; the affine estimate is projected back to a similarity transform.
- Uses previews up to 512 pixels on the longest dimension for the baseline, DIS medium-quality optical flow, and a 4-preview-pixel residual grid. The 2× alignment experiment interpolates that preview to a 1024 px maximum working dimension and doubles the residual-grid capacity (up to 256 × 192 nodes).
- Samples the dense forward/backward flow bilinearly at motion-grid nodes instead of rounding motion to integer preview pixels.
- Checks local flow using forward/backward consistency and photometric residuals.
- Composes global and local motion into a reference-to-source field used by reconstruction and GPU sampling.
- Uses a consistent pixel-centre coordinate transform for gather, scatter, back-projection and CPU fallback sampling.
- Reconstructs output in bounded-memory 48-row horizontal bands and streams PNG output.
- Provides reference-only, global-only, adaptive-gather, Lanczos-3 RGB fusion and scatter diagnostic paths.
- Lanczos-3 fusion independently resamples each motion-compensated RGB frame with a 6-tap separable kernel and combines the results in linear light. It is a CPU comparison baseline and deliberately bypasses robust back-projection.
- Reports per-frame source-pixel shifts, confidence, scores and inliers, plus distinct sub-pixel phase coverage for a 4 × 4 spatial tile grid.

## GPU reconstruction

The adaptive-gather path attempts to initialise an off-screen OpenGL ES 3.1 compute backend. The compute shader is output-centric: each invocation owns one high-resolution output pixel and accumulates a motion-compensated, confidence-weighted 3×3 source neighbourhood. It consumes the same composed displacement/confidence grid as the CPU gather implementation. Reference statistics are calculated by a GPU pre-pass for each band, avoiding a full CPU-to-GPU statistics upload. Before enabling GPU reconstruction, a deterministic synthetic 8 × 8 CPU/GPU equivalence test runs on the actual driver; GPU is rejected and CPU fallback is selected if the error exceeds tolerance.

The following work deliberately remains on the CPU:

- ORB/RANSAC, ECC and DIS registration.
- Source-image decoding and reference-statistics calculation.
- Robust residual back-projection.
- Streaming PNG encoding.

If EGL/ES 3.1 initialisation fails or the device's shader-storage limits cannot accommodate an output band, the app uses CPU gather. Runtime GPU errors abort the current output rather than silently switching midway through a partially written PNG. The selected backend or initialisation fallback reason is included in the final status.

The app uses 48-row output bands. For common 12-megapixel input at 3×, the GPU accumulation and reference-statistics buffers are each approximately 9.3 MB per full band. The application does not allocate the entire enlarged image as a GPU bitmap.

**Important validation boundary:** GitHub Actions verifies that the Android code compiles and packages. The GLES shader is compiled and linked only when the backend is initialised on a physical device. Numerical equivalence, GPU stability, thermal behaviour and speed still require on-device testing. The presence of OpenGL ES 3.1 in the driver is not by itself proof that this particular shader path is correct or faster.

## Diagnostic paths

- **Reference-only:** bilinear upscale of the sharpest frame; bypasses frame registration, burst fusion and back-projection.
- **Global-only:** ORB/RANSAC + ECC alignment without DIS; uses the same adaptive-gather and back-projection stages as the full gather path.
- **Full adaptive gather:** global alignment, DIS local motion, confidence-weighted 3×3 adaptive gather, then four-frame/two-pass robust back-projection. Uses GLES 3.1 compute when available, otherwise CPU.
- **2× alignment preview:** bilinearly enlarges only the luminance working preview before ORB/RANSAC, ECC and DIS. It also doubles the local motion-grid capacity. Source-resolution image regions remain the only reconstruction measurements; upsampled preview pixels are never fused as new observations.
- **Extended back-projection:** uses the adaptive-gather high-resolution estimate as the initial image, then refines it against up to eight high-quality original frames over three robust residual passes.
- **Combined 2× + extended refinement:** enables both experiments together. Compare it separately with the two individual modes to identify which change contributes.
- **Lanczos-3 RGB fusion:** full global/local alignment, six-tap Lanczos-3 resampling of each registered RGB frame, then confidence-weighted fusion in linear light. It does not run back-projection, exposure normalisation or a calibrated optical/sensor blur model; use it as an independent interpolation/fusion comparison, not as a claimed quality upgrade.
- **Full scatter:** full global/local alignment with the corrected pixel-centre scatter mapping.

Keep the same input burst and scale when comparing outputs. Global phase coverage can hide weak areas, so the app also reports a 4 × 4 regional phase map and per-frame registration diagnostics. These are acquisition/alignment diagnostics: they do not guarantee correct motion or recovered optical detail. The 2× preview can improve the numerical working grid for registration, but it does not add information to the source photographs.

## Important limitations

- Registration works on downscaled luminance previews, not full-resolution RAW sensor data. The 2× mode interpolates those previews; it does not restore motion or texture already lost during preview downsampling.
- The global model is a 4-DOF similarity transform, not a projective camera model.
- DIS residual flow remains preview-resolution. It cannot fully correct large parallax, depth changes, rolling shutter, occlusion or independently moving objects.
- Forward/backward and photometric checks reduce unreliable contributions but cannot guarantee correct matches in repetitive, blurred or textureless regions.
- The current image-formation model is an RGB/JPEG approximation, not a calibrated sensor/optical point-spread-function model. Lanczos-3 is a reconstruction filter, not a substitute for modelling that image-formation process.
- Exposure and white-balance changes between frames are not yet explicitly normalised.
- Back-projection uses a bilinear camera approximation and remains CPU-side.
- Coverage gaps fall back to reference-frame samples. A large output pixel count is not evidence of recovered optical detail.
- The GPU path has not yet been validated on the Galaxy S10e test device.

## Build and test

Requires JDK 17, Android SDK platform 35 and Gradle 8.9.

```bash
gradle --no-daemon :app:testDebugUnitTest :app:assembleDebug
```

The synthetic burst tool is separate from Android CI and requires Python 3.10+, NumPy and Pillow. Usage and interpretation are documented in [Registration experiments](docs/REGISTRATION_EXPERIMENTS.md).

```bash
python -m pip install numpy pillow
python tools/synthetic_burst_benchmark.py generate --reference test-chart.png --output-dir ./sr-burst --scale 2 --frames 10 --seed 42
python tools/synthetic_burst_benchmark.py evaluate --reference ./sr-burst/ground_truth.png --candidate reconstructed.png --border 4
```

Debug APK: `app/build/outputs/apk/debug/app-debug.apk` (ARM64 only; target device family: Galaxy S10e).

## Next engineering milestones

1. Add a full synthetic ground-truth burst benchmark with known subpixel shifts, optical blur, pixel integration, noise and exposure changes; report registration error, PSNR/SSIM and edge/detail recovery.
2. Add visual registration diagnostics: reference/source overlays, dense motion vectors, residual heatmaps and invalid-region masks.
3. Calibrate the back-projection forward model against the camera's blur and pixel-integration response before treating it as a quantitative inverse reconstruction.
4. Improve exposure/white-balance compensation and spatially local frame rejection.
5. Benchmark alignment and reconstruction quality, memory, runtime and thermal behaviour on the target phone.
6. Add a RAW/DNG-aware reconstruction path with sensor noise, CFA sampling and a calibrated optical PSF.
