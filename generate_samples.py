"""Generate realistic synthetic crop leaf sample images for testing.

Creates three PNG images inside the `samples/` directory:
  - healthy_leaf.png       : Healthy green leaf with natural venation
  - early_blight_leaf.png  : Early Blight (Alternaria-style concentric target lesions + yellow halos)
  - leaf_spot_leaf.png     : Leaf Spot (Septoria/Cercospora-style scattered dark circular spots)

Run directly:
    python generate_samples.py
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


IMG_W = 640
IMG_H = 480
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "samples"


def _fbm_noise(height: int, width: int, rng: np.random.Generator, octaves: int = 4) -> np.ndarray:
    """Create smooth fractal-like noise in [0, 1] using multi-scale OpenCV upsampling."""
    acc = np.zeros((height, width), dtype=np.float32)
    amp = 0.5
    total_amp = 0.0
    for i in range(octaves):
        scale = 2 ** (octaves - i + 1)
        gh = max(2, height // scale)
        gw = max(2, width // scale)
        grid = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        acc += up * amp
        total_amp += amp
        amp *= 0.5
    acc /= max(total_amp, 1e-6)
    acc -= acc.min()
    acc /= max(acc.max(), 1e-6)
    return acc


def _create_background(rng: np.random.Generator) -> np.ndarray:
    """Create a neutral light-gray studio card background with subtle vignette."""
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    nx = (xx - IMG_W / 2.0) / (IMG_W / 2.0)
    ny = (yy - IMG_H / 2.0) / (IMG_H / 2.0)
    dist = np.sqrt(nx * nx + ny * ny)

    base = 236.0 - 18.0 * np.clip(dist, 0.0, 1.3)
    noise = (_fbm_noise(IMG_H, IMG_W, rng, octaves=3) - 0.5) * 8.0
    grain = rng.normal(0.0, 1.4, (IMG_H, IMG_W)).astype(np.float32)

    b = np.clip(base + noise + grain - 2.0, 0, 255)
    g = np.clip(base + noise + grain + 1.0, 0, 255)
    r = np.clip(base + noise + grain - 1.0, 0, 255)
    return np.stack([b, g, r], axis=-1).astype(np.float32)


def _build_leaf_mask_and_coords(
    rng: np.random.Generator,
    tilt_deg: float = -16.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate an organic ovate leaf silhouette with subtle serrations and petiole.

    Returns:
        mask: float32 [0, 1] antialiased full leaf mask (blade + stem)
        blade_mask: float32 [0, 1] blade-only mask
        u: longitudinal coordinate along leaf axis (-1 at base, +1 at tip)
        v: lateral coordinate across leaf width (-1 to +1 normalized to blade width)
        midrib_dist: perpendicular distance to the gently curved midrib (pixels)
    """
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    cx = IMG_W * 0.51
    cy = IMG_H * 0.50

    theta = np.deg2rad(tilt_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx = xx - cx
    dy = yy - cy
    lx = dx * cos_t + dy * sin_t   # longitudinal axis (base -> tip)
    ly = -dx * sin_t + dy * cos_t  # lateral axis

    half_len = 195.0
    u = lx / half_len  # -1..+1 over blade

    # Gentle organic curve along midrib
    mid_curve = 9.0 * np.sin(u * np.pi * 0.85) + 4.0 * (u * u)
    ly_c = ly - mid_curve

    # Ovate leaf half-width envelope
    u_clipped = np.clip((u + 1.0) * 0.5, 0.0, 1.0)
    envelope = (
        np.sin(np.pi * np.power(u_clipped, 0.78)) ** 0.86
        * (1.0 - 0.16 * u_clipped)
    )
    max_half_w = 132.0
    # Subtle serration along margin
    serration = 1.0 + 0.032 * np.sin(u_clipped * np.pi * 22.0) * np.sin(np.pi * u_clipped)
    asymmetry = 1.0 + 0.045 * np.sign(ly_c) * np.sin(u_clipped * np.pi * 2.0 + float(rng.uniform(-0.3, 0.3)))
    half_w = max_half_w * envelope * serration * asymmetry

    blade_sdf = np.abs(ly_c) - half_w
    in_u = (u >= -1.0) & (u <= 1.0)
    blade_raw = np.where(in_u, np.clip(1.0 - (blade_sdf + 1.0) / 2.2, 0.0, 1.0), 0.0).astype(np.float32)

    # Smooth tip clipping
    tip_fade = np.clip((1.0 - np.abs(u)) * 38.0, 0.0, 1.0)
    blade_mask = np.clip(blade_raw * tip_fade, 0.0, 1.0)

    # Curved petiole / stem extending past base
    stem_u = (lx + half_len + 36.0) / 48.0
    stem_curve = mid_curve + 10.0 * ((np.clip(-u - 0.92, 0.0, 0.5)) ** 1.4) * 3.0
    stem_dist = np.abs(ly - stem_curve)
    stem_half_w = 4.6 + 2.4 * np.clip((-u - 0.95) * 2.0, 0.0, 1.0)
    in_stem = (lx >= -half_len - 52.0) & (lx <= -half_len + 26.0) & (stem_u >= -0.2)
    stem_mask = np.where(in_stem, np.clip(1.0 - (stem_dist - stem_half_w) / 1.8, 0.0, 1.0), 0.0).astype(np.float32)

    full_mask = np.maximum(blade_mask, stem_mask)
    v = ly_c / np.maximum(half_w, 12.0)
    return full_mask, blade_mask, u, v, np.abs(ly_c)


def _render_base_leaf(
    rng: np.random.Generator,
    tilt_deg: float,
    hue_shift: float = 0.0,
    warmth: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render a realistic healthy leaf on a studio background (BGR float32)."""
    bg = _create_background(rng)
    full_mask, blade_mask, u, v, midrib_dist = _build_leaf_mask_and_coords(rng, tilt_deg=tilt_deg)

    # Soft directional drop shadow
    shift_m = np.float32([[1, 0, 11], [0, 1, 14]])
    shadow = cv2.warpAffine(full_mask, shift_m, (IMG_W, IMG_H))
    shadow = cv2.GaussianBlur(shadow, (31, 31), 11.0)
    bg *= (1.0 - 0.24 * shadow[..., None])

    # Rich chlorophyll shading with natural micro-texture
    macro_noise = _fbm_noise(IMG_H, IMG_W, rng, octaves=4)
    fine_noise = _fbm_noise(IMG_H, IMG_W, rng, octaves=6)
    cell_grain = rng.normal(0.0, 3.0, (IMG_H, IMG_W)).astype(np.float32)

    # Base BGR color for vibrant crop foliage
    r = 46.0 + 26.0 * macro_noise + 18.0 * np.clip(np.abs(v), 0.0, 1.0) + warmth * 26.0 + hue_shift
    g = 128.0 + 44.0 * macro_noise - 14.0 * (u * 0.5 + 0.5) + 12.0 * (1.0 - np.abs(v)) + warmth * 12.0
    b = 34.0 + 18.0 * fine_noise + 6.0 * (1.0 - np.abs(v)) - warmth * 6.0

    # Gentle 3D lighting across the left and right halves of the midrib
    side_shade = np.clip(v, -1.0, 1.0)
    lighting = 1.0 - 0.11 * side_shade + 0.09 * np.exp(-((v + 0.35) ** 2) / 0.32) - 0.12 * (np.abs(v) ** 2.6)
    r = r * lighting + cell_grain * 0.7
    g = g * lighting + cell_grain
    b = b * lighting + cell_grain * 0.6

    # Midrib vein
    midrib_w = np.clip(4.2 - 3.0 * ((u + 1.0) * 0.5), 1.0, 4.4)
    midrib = np.exp(-((midrib_dist / midrib_w) ** 2)) * (u >= -1.05) * (u <= 0.96)
    vein_r = 126.0 + 22.0 * macro_noise
    vein_g = 176.0 + 24.0 * macro_noise
    vein_b = 76.0 + 12.0 * macro_noise

    # Secondary lateral veins branching smoothly from the midrib
    side_sign = np.where(v >= 0, 1.0, -1.0)
    lateral_coord = u * 7.8 - 2.3 * (np.abs(v) ** 1.18) - 0.32 * side_sign
    lateral_wave = np.abs(np.sin(lateral_coord * np.pi))
    lateral_veins = np.exp(-((lateral_wave / 0.11) ** 2))
    lateral_env = np.clip(1.0 - np.abs(v) * 0.92, 0.0, 1.0) * blade_mask
    lateral_env *= np.clip((u + 0.92) * 3.0, 0.0, 1.0) * np.clip((0.96 - u) * 3.5, 0.0, 1.0)
    veins = np.clip(midrib * 0.82 + lateral_veins * lateral_env * 0.44, 0.0, 1.0)

    # Subtle dark crease beside midrib for depth
    crease = np.exp(-(((midrib_dist - midrib_w * 1.65) / 2.6) ** 2)) * blade_mask * 0.09
    r = r * (1.0 - crease)
    g = g * (1.0 - crease)
    b = b * (1.0 - crease)

    # Blend veins onto lamina
    r = r * (1.0 - veins * 0.62) + vein_r * (veins * 0.62)
    g = g * (1.0 - veins * 0.62) + vein_g * (veins * 0.62)
    b = b * (1.0 - veins * 0.62) + vein_b * (veins * 0.62)

    # Slightly darker woody edge on petiole
    stem_only = np.clip(full_mask - blade_mask, 0.0, 1.0)
    r = r * (1.0 - stem_only * 0.35) + 96.0 * (stem_only * 0.35)
    g = g * (1.0 - stem_only * 0.35) + 128.0 * (stem_only * 0.35)
    b = b * (1.0 - stem_only * 0.35) + 58.0 * (stem_only * 0.35)

    # Subtle dark rim along the very edge of the leaf blade
    edge_ring = np.clip(cv2.GaussianBlur(blade_mask, (7, 7), 1.8) - blade_mask, 0.0, 1.0) * 1.8
    leaf_bgr = np.stack([b, g, r], axis=-1)
    leaf_bgr = leaf_bgr * (1.0 - edge_ring[..., None] * 0.16)

    out = bg * (1.0 - full_mask[..., None]) + leaf_bgr * full_mask[..., None]
    return np.clip(out, 0, 255).astype(np.float32), blade_mask, u, v, full_mask


def _apply_early_blight(
    img: np.ndarray,
    blade_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply Alternaria-style large concentric target-spot lesions with wide yellow halos."""
    out = img.copy()
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    warp = _fbm_noise(IMG_H, IMG_W, rng, octaves=4) - 0.5
    tex = _fbm_noise(IMG_H, IMG_W, rng, octaves=5)

    # Mild overall chlorosis across lower/outer sections
    chlorosis_field = _fbm_noise(IMG_H, IMG_W, rng, octaves=3)
    general_yellow = np.clip((chlorosis_field - 0.48) * 1.3, 0.0, 0.42) * blade_mask
    yellow_bgr = np.array([34.0, 198.0, 212.0], dtype=np.float32)
    out = out * (1.0 - general_yellow[..., None]) + yellow_bgr * general_yellow[..., None]

    # Target-spot lesions: (center_x, center_y, rx, ry, angle_deg)
    lesions = [
        (258, 252, 46, 39, -18),
        (378, 195, 36, 31, 22),
        (345, 305, 31, 27, 8),
        (456, 218, 26, 22, -32),
        (205, 292, 23, 19, 14),
    ]

    for cx, cy, rx, ry, ang in lesions:
        th = np.deg2rad(ang)
        ct, st = np.cos(th), np.sin(th)
        dx = xx - cx
        dy = yy - cy
        px = (dx * ct + dy * st) / rx
        py = (-dx * st + dy * ct) / ry
        r_norm = np.sqrt(px * px + py * py) + warp * 0.28

        # Broad chlorotic yellow halo extending to r ~ 1.75
        halo_alpha = np.clip(1.0 - (r_norm - 0.80) / 0.95, 0.0, 1.0)
        halo_alpha = (halo_alpha ** 1.35) * 0.84 * blade_mask
        halo_color = np.stack([
            24.0 + 18.0 * tex,
            188.0 + 34.0 * tex,
            218.0 + 26.0 * tex,
        ], axis=-1)
        out = out * (1.0 - halo_alpha[..., None]) + halo_color * halo_alpha[..., None]

        # Necrotic lesion body (r <= 1.0) with concentric target rings
        necr_alpha = np.clip((1.02 - r_norm) * 7.5, 0.0, 1.0) * blade_mask
        rings = 0.5 + 0.5 * np.cos(r_norm * np.pi * 5.6 + warp * 2.4)
        # Outer rim darker, inner rings alternate dark brown and tan
        rim_darken = np.clip((r_norm - 0.72) / 0.30, 0.0, 1.0)
        shade = 0.35 + 0.65 * rings - 0.32 * rim_darken
        shade = np.clip(shade + (tex - 0.5) * 0.28, 0.08, 1.0)

        necr_b = 18.0 + 30.0 * shade
        necr_g = 30.0 + 52.0 * shade
        necr_r = 52.0 + 78.0 * shade
        necr_color = np.stack([necr_b, necr_g, necr_r], axis=-1)
        out = out * (1.0 - necr_alpha[..., None]) + necr_color * necr_alpha[..., None]

    # Slight dry-tip browning characteristic of advancing blight
    tip_mask = np.clip((xx - 472.0) / 70.0, 0.0, 1.0) * blade_mask * (0.45 + 0.55 * tex)
    tip_color = np.array([28.0, 68.0, 114.0], dtype=np.float32)
    out = out * (1.0 - tip_mask[..., None] * 0.72) + tip_color * (tip_mask[..., None] * 0.72)

    return np.clip(out, 0, 255).astype(np.float32)


def _apply_leaf_spot(
    img: np.ndarray,
    blade_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply Septoria/Cercospora-style scattered dark circular spots with pale centers."""
    out = img.copy()
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    warp = _fbm_noise(IMG_H, IMG_W, rng, octaves=5) - 0.5
    tex = _fbm_noise(IMG_H, IMG_W, rng, octaves=6)

    # Sample well-distributed interior coordinates inside the leaf blade
    eroded = cv2.erode((blade_mask > 0.75).astype(np.uint8), np.ones((19, 19), np.uint8))
    ys, xs = np.where(eroded > 0)
    spots: list[tuple[float, float, float]] = []
    attempts = 0
    target_spots = 18

    while len(spots) < target_spots and attempts < 800:
        attempts += 1
        idx = int(rng.integers(0, len(xs)))
        cx, cy = float(xs[idx]), float(ys[idx])
        radius = float(rng.uniform(7.5, 15.5))
        if all((cx - sx) ** 2 + (cy - sy) ** 2 > (radius + sr + 9.0) ** 2 for sx, sy, sr in spots):
            spots.append((cx, cy, radius))

    for cx, cy, rad in spots:
        ecc_x = float(rng.uniform(0.84, 1.16))
        ecc_y = float(rng.uniform(0.84, 1.16))
        dx = (xx - cx) / (rad * ecc_x)
        dy = (yy - cy) / (rad * ecc_y)
        r_norm = np.sqrt(dx * dx + dy * dy) + warp * 0.20

        # Narrow subtle chlorotic rim around each spot
        halo = np.clip(1.0 - (r_norm - 0.92) / 0.48, 0.0, 1.0)
        halo = (halo ** 1.6) * 0.55 * blade_mask
        halo_color = np.stack([
            38.0 + 14.0 * tex,
            174.0 + 26.0 * tex,
            196.0 + 22.0 * tex,
        ], axis=-1)
        out = out * (1.0 - halo[..., None]) + halo_color * halo[..., None]

        # Dark purplish-brown circular border
        spot_alpha = np.clip((1.03 - r_norm) * 9.0, 0.0, 1.0) * blade_mask
        border = np.clip((r_norm - 0.42) / 0.48, 0.0, 1.0)

        # Ash-gray/tan necrotic center transitioning to dark brown/black rim
        center_tone = np.stack([
            96.0 + 36.0 * tex,
            106.0 + 34.0 * tex,
            118.0 + 32.0 * tex,
        ], axis=-1)
        rim_tone = np.stack([
            22.0 + 16.0 * tex,
            24.0 + 16.0 * tex,
            46.0 + 24.0 * tex,
        ], axis=-1)
        spot_color = center_tone * (1.0 - border[..., None]) + rim_tone * border[..., None]

        # Tiny dark pycnidia speck in the center of some spots
        if rng.random() < 0.65:
            speck = np.clip((0.18 - r_norm) * 14.0, 0.0, 1.0)
            spot_color = spot_color * (1.0 - speck[..., None] * 0.7)

        out = out * (1.0 - spot_alpha[..., None]) + spot_color * spot_alpha[..., None]

    return np.clip(out, 0, 255).astype(np.float32)


def generate_all_samples(output_dir: Path | str = DEFAULT_OUTPUT_DIR, force: bool = False) -> dict[str, Path]:
    """Generate the three sample leaf images and return a mapping of label -> file path."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    targets = {
        "Healthy": out_path / "healthy_leaf.png",
        "Early Blight": out_path / "early_blight_leaf.png",
        "Leaf Spot": out_path / "leaf_spot_leaf.png",
    }

    if not force and all(p.exists() for p in targets.values()):
        return targets

    # 1. Healthy leaf
    rng_healthy = np.random.default_rng(101)
    healthy, _, _, _, _ = _render_base_leaf(rng_healthy, tilt_deg=-15.0, hue_shift=-2.0, warmth=0.0)
    cv2.imwrite(str(targets["Healthy"]), healthy.astype(np.uint8))

    # 2. Early Blight leaf
    rng_blight = np.random.default_rng(202)
    blight_base, blight_mask, _, _, _ = _render_base_leaf(rng_blight, tilt_deg=-11.0, hue_shift=4.0, warmth=0.35)
    blight = _apply_early_blight(blight_base, blight_mask, rng_blight)
    cv2.imwrite(str(targets["Early Blight"]), blight.astype(np.uint8))

    # 3. Leaf Spot leaf
    rng_spot = np.random.default_rng(303)
    spot_base, spot_mask, _, _, _ = _render_base_leaf(rng_spot, tilt_deg=-19.0, hue_shift=2.0, warmth=0.14)
    leaf_spot = _apply_leaf_spot(spot_base, spot_mask, rng_spot)
    cv2.imwrite(str(targets["Leaf Spot"]), leaf_spot.astype(np.uint8))

    return targets


if __name__ == "__main__":
    paths = generate_all_samples(force=True)
    for label, path in paths.items():
        print(f"Generated {label:12s} -> {path}")
