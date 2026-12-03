# Registration and reconstruction experiments

Use the same untouched burst, output factor and device for every comparison.

## Available paths

| Mode | Registration | Initial high-resolution estimate | Refinement |
|---|---|---|---|
| Full adaptive gather | 1× preview | confidence-weighted gather | 4 selected frames, 2 passes |
| 2× alignment preview | 2× interpolated preview | same gather | 4 selected frames, 2 passes |
| Extended back-projection | 1× preview | same gather | up to 8 selected frames, 3 passes |
| Combined 2× + extended | 2× interpolated preview | same gather | up to 8 selected frames, 3 passes |

The interpolated preview is strictly an alignment working image. Reconstruction and back-projection use the original-resolution pixels decoded from the selected photographs. Interpolated preview pixels are not counted as new camera observations.

## First real-burst comparison

1. Keep the scene static and use a burst with modest handheld movement and no major changes in exposure.
2. Produce all four modes at the same output scale.
3. Compare identical 100% crops around fine foliage, diagonal edges, thin branches and distant high-contrast detail.
4. Read the per-frame diagnostics. Look for inconsistent shifts, low inlier counts, low flow confidence and rejected frames.
5. Compare the 4 × 4 regional phase maps. A weak tile indicates limited measured phase diversity in that area; it is not proof that a tile can or cannot recover detail.
6. Record runtime, peak-memory behaviour, device temperature and whether the app falls back from GLES to CPU.

Do not select a mode based only on apparent sharpness. Check for ringing, doubled edges, texture hallucination, local warping and noise amplification.

## Synthetic ground-truth benchmark specification

The next validation layer should render a known high-resolution test scene through a controlled forward model:

- Start from a known high-resolution reference containing slanted edges, zone plates, fine foliage-like texture and flat areas.
- Apply a configurable optical point-spread function before pixel integration and downsampling.
- Generate 2–50 low-resolution frames with known fractional-pixel translations, optional small rotations, sensor noise and controlled exposure/white-balance perturbations.
- Feed only the generated low-resolution frames to the Android reconstruction paths.
- Compare estimated motion with the known transforms and compare reconstructed output with the original reference at the same dimensions.

Report at least translation RMSE in source pixels, PSNR, SSIM, slanted-edge MTF50 or an equivalent edge-acutance measure, and a noise/ringing metric. Include per-region scores rather than only one global average. Keep the forward model and random seed fixed across algorithm comparisons.

The existing JVM unit tests cover preview interpolation geometry and local phase accounting. They do not yet constitute this full optical/sensor simulation benchmark, and no improvement in recovered detail should be claimed until that benchmark and real-burst crops support it.
