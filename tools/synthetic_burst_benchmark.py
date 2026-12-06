#!/usr/bin/env python3
"""Generate controlled low-resolution bursts and score an SR output against ground truth.

Dependencies: Python 3.10+, NumPy and Pillow.
The generated frames are ordinary RGB PNGs and can be imported into the Android app.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(path: Path, linear_rgb: np.ndarray) -> None:
    encoded = np.clip(linear_to_srgb(linear_rgb), 0.0, 1.0)
    pixels = np.rint(encoded * 255.0).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.04045, value / 12.92,
                    ((value + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.0031308, value * 12.92,
                    1.055 * np.maximum(value, 0.0) ** (1.0 / 2.4) - 0.055).astype(np.float32)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return image.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (coordinates / sigma) ** 2)
    kernel /= kernel.sum()
    result = image.astype(np.float32, copy=True)
    height, width = result.shape[:2]

    padded = np.pad(result, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    vertical = np.zeros_like(result)
    for offset, weight in zip(range(-radius, radius + 1), kernel):
        vertical += padded[radius + offset:radius + offset + height, :, :] * weight

    padded = np.pad(vertical, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    horizontal = np.zeros_like(result)
    for offset, weight in zip(range(-radius, radius + 1), kernel):
        horizontal += padded[:, radius + offset:radius + offset + width, :] * weight
    return horizontal


def bilinear_sample(image: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x = np.clip(x, 0.0, width - 1.0)
    y = np.clip(y, 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0)[..., None].astype(np.float32)
    fy = (y - y0)[..., None].astype(np.float32)
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def integrate_sensor_pixels(
    image: np.ndarray, scale: int, dx_pixels: float, dy_pixels: float
) -> np.ndarray:
    """Shift the blurred high-res scene, then integrate each scale×scale sensor footprint."""
    height, width = image.shape[:2]
    low_height, low_width = height // scale, width // scale
    base_y = np.arange(low_height, dtype=np.float32)[:, None] * scale
    base_x = np.arange(low_width, dtype=np.float32)[None, :] * scale
    shift_x, shift_y = dx_pixels * scale, dy_pixels * scale
    integrated = np.zeros((low_height, low_width, 3), dtype=np.float32)

    for sub_y in range(scale):
        sample_y = base_y + sub_y + shift_y
        for sub_x in range(scale):
            sample_x = base_x + sub_x + shift_x
            integrated += bilinear_sample(image, sample_y, sample_x)
    integrated /= float(scale * scale)
    return integrated


def phase_offsets(frame_count: int, motion_range: float, rng: np.random.Generator):
    pattern = [
        (0.0, 0.0), (-0.25, -0.25), (0.25, -0.25),
        (-0.25, 0.25), (0.25, 0.25), (-0.42, 0.0),
        (0.42, 0.0), (0.0, -0.42), (0.0, 0.42),
        (-0.38, 0.38), (0.38, -0.38), (0.42, 0.42),
    ]
    range_scale = motion_range / 0.45
    result = [(dx * range_scale, dy * range_scale) for dx, dy in pattern[:frame_count]]
    while len(result) < frame_count:
        result.append((
            float(rng.uniform(-motion_range, motion_range)),
            float(rng.uniform(-motion_range, motion_range)),
        ))
    return result


def generate(args: argparse.Namespace) -> None:
    reference_path = Path(args.reference)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoded = load_rgb(reference_path)
    height, width = encoded.shape[:2]
    if width % args.scale or height % args.scale:
        raise SystemExit(
            f"Reference dimensions {width}×{height} must be divisible by scale {args.scale}."
        )

    reference_linear = srgb_to_linear(encoded)
    psf_sigma = args.blur_sigma * args.scale
    blurred = gaussian_blur(reference_linear, psf_sigma)
    rng = np.random.default_rng(args.seed)
    offsets = phase_offsets(args.frames, args.motion_range, rng)
    records = []

    for index, (dx, dy) in enumerate(offsets):
        exposure = float(rng.uniform(1.0 - args.exposure_range, 1.0 + args.exposure_range))
        low_resolution = integrate_sensor_pixels(blurred, args.scale, dx, dy)
        observed = low_resolution * exposure
        if args.noise_sigma > 0.0:
            observed += rng.normal(0.0, args.noise_sigma, observed.shape).astype(np.float32)
        observed = np.clip(observed, 0.0, 1.0)
        frame_path = output_dir / f"frame_{index + 1:02d}.png"
        save_rgb(frame_path, observed)
        records.append({
            "file": frame_path.name,
            "dx_source_pixels": dx,
            "dy_source_pixels": dy,
            "exposure_multiplier": exposure,
        })
        print(f"Wrote {frame_path.name}: dx={dx:+.3f}, dy={dy:+.3f}, exposure={exposure:.4f}")

    truth_path = output_dir / "ground_truth.png"
    save_rgb(truth_path, reference_linear)
    manifest = {
        "model": "Gaussian optical PSF -> fractional translation -> box pixel integration -> exposure -> additive linear-light Gaussian noise",
        "reference": reference_path.name,
        "ground_truth": truth_path.name,
        "width": width,
        "height": height,
        "source_width": width // args.scale,
        "source_height": height // args.scale,
        "output_scale": args.scale,
        "frames": records,
        "parameters": {
            "seed": args.seed,
            "blur_sigma_source_pixels": args.blur_sigma,
            "noise_sigma_linear": args.noise_sigma,
            "exposure_range_fraction": args.exposure_range,
            "motion_range_source_pixels": args.motion_range,
        },
        "note": "Offsets are known ground truth. Input frames are RGB PNGs; the app must not receive ground_truth.png.",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nGround truth: {truth_path}")
    print(f"Manifest: {output_dir / 'manifest.json'}")
    print("Import only frame_*.png files into the app.")


def evaluate(args: argparse.Namespace) -> None:
    reference = load_rgb(Path(args.reference))
    candidate = load_rgb(Path(args.candidate))
    if reference.shape != candidate.shape:
        raise SystemExit(
            f"Image dimensions differ: reference={reference.shape[1]}×{reference.shape[0]}, "
            f"candidate={candidate.shape[1]}×{candidate.shape[0]}."
        )
    border = args.border
    if border < 0 or border * 2 >= min(reference.shape[:2]):
        raise SystemExit("Border crop is invalid for these image dimensions.")
    if border:
        reference = reference[border:-border, border:-border]
        candidate = candidate[border:-border, border:-border]

    difference = candidate - reference
    mse = float(np.mean(difference * difference))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)

    ref_luma = 0.2126 * reference[..., 0] + 0.7152 * reference[..., 1] + 0.0722 * reference[..., 2]
    out_luma = 0.2126 * candidate[..., 0] + 0.7152 * candidate[..., 1] + 0.0722 * candidate[..., 2]
    mu_ref, mu_out = float(ref_luma.mean()), float(out_luma.mean())
    var_ref, var_out = float(ref_luma.var()), float(out_luma.var())
    covariance = float(np.mean((ref_luma - mu_ref) * (out_luma - mu_out)))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    global_ssim = (
        (2 * mu_ref * mu_out + c1) * (2 * covariance + c2)
        / ((mu_ref * mu_ref + mu_out * mu_out + c1) * (var_ref + var_out + c2))
    )

    ref_dx, out_dx = np.diff(ref_luma, axis=1), np.diff(out_luma, axis=1)
    ref_dy, out_dy = np.diff(ref_luma, axis=0), np.diff(out_luma, axis=0)
    edge_rmse = math.sqrt(0.5 * (
        float(np.mean((ref_dx - out_dx) ** 2)) +
        float(np.mean((ref_dy - out_dy) ** 2))
    ))
    report = {
        "reference": str(Path(args.reference)),
        "candidate": str(Path(args.candidate)),
        "evaluated_dimensions": [int(reference.shape[1]), int(reference.shape[0])],
        "border_crop_pixels": border,
        "rgb_psnr_db": psnr,
        "global_luminance_ssim": float(global_ssim),
        "edge_gradient_rmse": edge_rmse,
        "warning": "Global SSIM is a simple whole-image statistic, not windowed SSIM. Compare identical crops and inspect ringing/noise visually.",
    }
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    make = subparsers.add_parser("generate", help="Generate a known-shift low-resolution burst.")
    make.add_argument("--reference", required=True, help="High-resolution ground-truth RGB image.")
    make.add_argument("--output-dir", required=True, help="Directory for frames, truth and manifest.")
    make.add_argument("--scale", type=int, choices=(2, 3), default=2)
    make.add_argument("--frames", type=int, choices=range(2, 51), default=10)
    make.add_argument("--seed", type=int, default=42)
    make.add_argument("--blur-sigma", type=float, default=0.40, help="Gaussian PSF sigma in source-pixel units.")
    make.add_argument("--noise-sigma", type=float, default=0.003, help="Additive Gaussian noise sigma in linear light.")
    make.add_argument("--exposure-range", type=float, default=0.04, help="Maximum symmetric exposure variation, e.g. 0.04 = ±4%%.")
    make.add_argument("--motion-range", type=float, default=0.45, help="Random shift limit in source-pixel units.")
    make.set_defaults(func=generate)

    score = subparsers.add_parser("evaluate", help="Score an SR result against a same-size ground truth.")
    score.add_argument("--reference", required=True)
    score.add_argument("--candidate", required=True)
    score.add_argument("--border", type=int, default=0, help="Ignore this many pixels on every edge.")
    score.set_defaults(func=evaluate)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.command == "generate":
        if not 0.0 <= arguments.exposure_range < 1.0:
            raise SystemExit("--exposure-range must be in [0, 1).")
        if arguments.blur_sigma < 0.0 or arguments.noise_sigma < 0.0 or arguments.motion_range < 0.0:
            raise SystemExit("Blur, noise and motion parameters must be non-negative.")
    arguments.func(arguments)
