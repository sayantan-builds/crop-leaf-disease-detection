"""AgriScan — Crop Leaf Disease Detection Prototype (Streamlit + OpenCV).

A self-contained computer-vision dashboard that extracts color histogram,
chlorophyll/necrosis ratios, texture roughness, and spot-morphology features
from crop leaf images to classify Healthy, Early Blight, and Leaf Spot
conditions, highlight affected regions visually, and recommend farming steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import io

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from generate_samples import DEFAULT_OUTPUT_DIR, generate_all_samples


# ---------------------------------------------------------------------------
# App configuration & theme styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AgriScan | Crop Leaf Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global background & spacing */
    .stApp {
        background: radial-gradient(circle at 12% 0%, #102418 0%, #09110C 48%, #070D09 100%);
        color: #EAF7EE;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: #0C1610;
        border-right: 1px solid rgba(52, 211, 153, 0.14);
    }
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #D1FAE5;
        font-size: 0.95rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    /* Hero banner */
    .hero-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 1.15rem 1.45rem;
        border-radius: 14px;
        background: linear-gradient(120deg, rgba(16, 36, 24, 0.95), rgba(11, 22, 15, 0.95));
        border: 1px solid rgba(52, 211, 153, 0.22);
        margin-bottom: 1.15rem;
    }
    .hero-title {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #F0FDF4;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        margin: 0.25rem 0 0 0;
        color: #94B8A2;
        font-size: 0.9rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        border: 1px solid rgba(52, 211, 153, 0.35);
        background: rgba(34, 197, 94, 0.12);
        color: #6EE7B7;
    }

    /* KPI metric cards */
    .kpi-card {
        background: #101B14;
        border: 1px solid rgba(52, 211, 153, 0.16);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #82A690;
        font-weight: 600;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1.2;
        color: #F0FDF4;
    }
    .kpi-note {
        font-size: 0.78rem;
        color: #8FB39D;
        margin-top: 0.3rem;
    }

    /* Section cards */
    .panel-card {
        background: #101B14;
        border: 1px solid rgba(52, 211, 153, 0.15);
        border-radius: 12px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .panel-title {
        font-size: 0.88rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #86EFAC;
        margin: 0 0 0.6rem 0;
    }
    .driver-chip {
        display: inline-block;
        padding: 0.28rem 0.65rem;
        margin: 0.18rem 0.3rem 0.18rem 0;
        border-radius: 8px;
        background: rgba(34, 197, 94, 0.09);
        border: 1px solid rgba(52, 211, 153, 0.22);
        color: #D1FAE5;
        font-size: 0.8rem;
    }

    /* Treatment cards */
    .treat-card {
        background: #0E1812;
        border: 1px solid rgba(52, 211, 153, 0.16);
        border-left: 3px solid #22C55E;
        border-radius: 10px;
        padding: 0.95rem 1.05rem;
        height: 100%;
    }
    .treat-card.warn {
        border-left-color: #F59E0B;
    }
    .treat-card.alert {
        border-left-color: #EF4444;
    }
    .treat-heading {
        font-size: 0.84rem;
        font-weight: 700;
        color: #ECFDF5;
        margin: 0 0 0.45rem 0;
        letter-spacing: 0.02em;
    }
    .treat-list {
        margin: 0;
        padding-left: 1.15rem;
        color: #BDD8C7;
        font-size: 0.86rem;
        line-height: 1.55;
    }
    .treat-list li {
        margin-bottom: 0.28rem;
    }

    /* Legend dots */
    .legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        font-size: 0.8rem;
        color: #A7C7B4;
        margin-top: 0.35rem;
    }
    .dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 0.35rem;
        vertical-align: middle;
    }

    /* Clean image captions */
    .img-cap {
        font-size: 0.78rem;
        font-weight: 600;
        color: #9AC0A9;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }

    /* Prominent main-page uploader & button polish */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(16, 27, 20, 0.88);
        border: 1.5px dashed rgba(52, 211, 153, 0.42);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #22C55E;
        background: rgba(20, 40, 28, 0.92);
    }
    .input-deck-label {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #86EFAC;
        margin: 0 0 0.4rem 0;
    }
    .input-deck-hint {
        font-size: 0.82rem;
        color: #8FB39D;
        margin: 0.2rem 0 0.55rem 0;
    }

    /* Subtle footer */
    .app-footer {
        margin-top: 1.8rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(52, 211, 153, 0.12);
        font-size: 0.78rem;
        color: #70937D;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Treatment knowledge base
# ---------------------------------------------------------------------------

CLASS_META: dict[str, dict[str, Any]] = {
    "Healthy": {
        "color": "#22C55E",
        "accent_class": "",
        "scientific": "No pathogen signatures detected",
        "summary": (
            "Foliage exhibits uniform chlorophyll pigmentation, smooth cellular texture, "
            "and negligible chlorotic or necrotic tissue."
        ),
        "immediate": [
            "No curative spray required—avoid unnecessary fungicide applications.",
            "Continue current irrigation and nutrient regime.",
            "Log this scan as a healthy baseline for seasonal crop monitoring.",
        ],
        "organic": [
            "Maintain soil microbial health with well-decomposed compost or vermicompost.",
            "Optional preventive seaweed or neem leaf-shine foliar tonic every 3–4 weeks.",
            "Encourage beneficial insects around field borders.",
        ],
        "chemical": [
            "None recommended for healthy foliage.",
            "If regional disease pressure rises during humid weather, consult local extension guidelines before preventive spraying.",
        ],
        "preventive": [
            "Water at the root zone in the morning to keep foliage dry.",
            "Maintain recommended plant spacing for steady canopy airflow.",
            "Scout lower leaves weekly after rainfall or heavy dew.",
            "Rotate host crop families across seasons to break pathogen cycles.",
        ],
        "monitor_interval": "Re-scan in 7–10 days (or sooner after prolonged rain).",
    },
    "Early Blight": {
        "color": "#F59E0B",
        "accent_class": "warn",
        "scientific": "Alternaria solani (concentric target-spot blight)",
        "summary": (
            "Large necrotic brown patches with concentric ring texture and surrounding "
            "chlorotic yellow halos match classic Early Blight symptoms."
        ),
        "immediate": [
            "Prune and bag heavily infected lower leaves; do not compost diseased debris.",
            "Disinfect shears with 70% isopropyl alcohol or 10% bleach solution between cuts.",
            "Switch from overhead watering to drip or base-only irrigation immediately.",
        ],
        "organic": [
            "Apply copper octanoate (copper soap) or fixed copper fungicide every 7–10 days.",
            "Use Bacillus subtilis or Trichoderma harzianum bio-fungicide sprays early in the morning.",
            "Mulch soil beneath plants with straw to prevent fungal spore splash-up.",
        ],
        "chemical": [
            "Apply a protectant fungicide such as chlorothalonil or mancozeb per label rates.",
            "For advancing infections, rotate FRAC groups (e.g., azoxystrobin or difenoconazole) to slow resistance.",
            "Observe pre-harvest intervals (PHI) and wear appropriate PPE during application.",
        ],
        "preventive": [
            "Stake or trellis plants to lift lower foliage off damp soil.",
            "Ensure balanced fertilization (avoid excessive nitrogen; keep potassium adequate).",
            "Follow a 2–3 year rotation away from tomato, potato, and eggplant.",
            "Clear all fallen crop residue at the end of the growing season.",
        ],
        "monitor_interval": "Re-scan every 3–5 days to track halo expansion and treatment response.",
    },
    "Leaf Spot": {
        "color": "#EF4444",
        "accent_class": "alert",
        "scientific": "Septoria / Cercospora-type foliar leaf spot",
        "summary": (
            "Multiple discrete dark-rimmed circular spots scattered across the leaf blade "
            "indicate fungal or bacterial Leaf Spot pressure."
        ),
        "immediate": [
            "Remove spotted leaves starting from the bottom of the canopy to halt spore spread.",
            "Avoid working in fields when leaves are wet from dew or rain.",
            "Isolate severely affected plants in greenhouse or container setups.",
        ],
        "organic": [
            "Spray sulfur- or copper-based organic fungicides on a 7-day schedule during humid spells.",
            "Apply potassium bicarbonate or diluted neem oil solution covering both leaf surfaces.",
            "Apply a clean organic mulch barrier to reduce soil-borne spore splash.",
        ],
        "chemical": [
            "Use broad-spectrum protectants (chlorothalonil or mancozeb) on susceptible crops.",
            "If bacterial leaf spot is suspected (water-soaked dark margins), copper bactericide tank-mixed as labeled may help.",
            "Rotate active ingredients across sprays to preserve efficacy.",
        ],
        "preventive": [
            "Thin dense canopies and weed around rows to speed morning leaf drying.",
            "Irrigate early in the day strictly at ground level.",
            "Plant certified disease-free seed and resistant cultivars where available.",
            "Sanitize stakes, cages, and seed trays before the next planting cycle.",
        ],
        "monitor_interval": "Re-scan every 3–4 days until new spot emergence stops.",
    },
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    severity: str
    severity_color: str
    drivers: list[str]
    features: dict[str, float]
    hist_hue: np.ndarray
    hist_rgb: dict[str, np.ndarray]
    rgb_resized: np.ndarray
    overlay_heatmap: np.ndarray
    overlay_annotated: np.ndarray
    leaf_mask: np.ndarray
    lesion_mask: np.ndarray
    halo_mask: np.ndarray
    roi_mode: str


# ---------------------------------------------------------------------------
# Image preprocessing & CV feature extraction
# ---------------------------------------------------------------------------

def resize_for_analysis(rgb: np.ndarray, max_dim: int = 640) -> np.ndarray:
    """Resize RGB image preserving aspect ratio so the largest side <= max_dim."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        new_w = max(64, int(round(w * scale)))
        new_h = max(64, int(round(h * scale)))
        return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb.copy()


def segment_leaf(rgb: np.ndarray) -> tuple[np.ndarray, str]:
    """Segment the crop leaf from background while preserving internal lesions.

    Combines border-background LAB distance with vegetation hue cues, then fills
    enclosed holes so dark/brown disease spots remain inside the leaf ROI.
    """
    h, w = rgb.shape[:2]
    total_px = h * w
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Sample the outer border frame to estimate background appearance
    bw = max(4, min(h, w) // 25)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    border_lab = lab[border_mask]
    bg_median = np.median(border_lab, axis=0)
    bg_std = np.std(border_lab, axis=0)
    border_is_uniform = float(np.mean(bg_std)) < 26.0

    # Vegetation cue (green, yellow-green, olive, warm brown/tan leaf hues)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    veg_mask = ((hue >= 8) & (hue <= 95) & (sat >= 28) & (val >= 22)).astype(np.uint8)

    if border_is_uniform:
        dist = np.linalg.norm(lab - bg_median[None, None, :], axis=-1)
        # Adaptive threshold: tighter on clean studio backgrounds, wider on textured ones
        thresh = max(16.0, min(34.0, float(np.mean(bg_std)) * 2.1 + 12.0))
        fg_dist = (dist > thresh).astype(np.uint8)
        # Combine with vegetation mask, excluding very faint shadows that share bg hue
        cand = np.where((fg_dist == 1) & ((veg_mask == 1) | (sat > 38) | (val < 115)), 1, 0).astype(np.uint8)
    else:
        # Textured/natural background: rely primarily on vegetation color cues
        cand = veg_mask.copy()

    # Clean noise and close minor margin breaks
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k_small)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k_med)

    # Keep the largest connected component (or components >= 20% of largest)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if num_labels <= 1:
        return np.ones((h, w), dtype=np.uint8), "Full-frame ROI"

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    if max_area < total_px * 0.04:
        return np.ones((h, w), dtype=np.uint8), "Full-frame ROI"

    clean = np.zeros((h, w), dtype=np.uint8)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= max_area * 0.35:
            clean[labels == idx] = 1

    # Fill internal holes so necrotic/pale spots inside the leaf stay included
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)

    # Reject stray soft drop shadows along border using slightly tighter saturation check
    coverage = float(filled.sum()) / total_px
    if coverage > 0.92:
        return np.ones((h, w), dtype=np.uint8), "Full-frame ROI"
    return filled, "Segmented leaf"


def _compute_concentric_score(gray: np.ndarray, lesion_mask: np.ndarray, stats: np.ndarray, labels: np.ndarray, valid_ids: list[int]) -> float:
    """Measure internal concentric ring / radial intensity variation inside large lesions."""
    if not valid_ids:
        return 0.0
    lap = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3))
    ring_scores: list[float] = []

    for cid in valid_ids:
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 450:
            continue
        comp = (labels == cid).astype(np.uint8)
        # Erode inward so we measure interior ring texture, not just outer lesion border
        inner = cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        if inner.sum() < 120:
            continue

        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        max_d = float(dist.max())
        if max_d < 8.0:
            continue

        # Bin radial distance into 6 shells and check non-monotonic intensity oscillation
        shells = np.linspace(0.0, max_d * 0.92, 7)
        means = []
        for s0, s1 in zip(shells[:-1], shells[1:]):
            shell_mask = (dist >= s0) & (dist < s1) & (comp == 1)
            if shell_mask.sum() >= 15:
                means.append(float(gray[shell_mask].mean()))

        radial_osc = 0.0
        if len(means) >= 4:
            diffs = np.diff(means)
            # Sign changes correspond to alternating dark/tan rings
            sign_flips = int(np.sum(np.diff(np.sign(diffs[np.abs(diffs) > 1.8])) != 0))
            radial_osc = min(1.0, (np.std(diffs) / 14.0) * (1.0 + 0.35 * sign_flips))

        interior_energy = min(1.0, float(lap[inner == 1].mean()) / 24.0)
        ring_scores.append(0.58 * radial_osc + 0.42 * interior_energy)

    if not ring_scores:
        return 0.0
    return float(np.clip(np.mean(ring_scores), 0.0, 1.0))


def extract_features_and_visuals(
    rgb_raw: np.ndarray,
    sensitivity: float = 1.0,
    overlay_opacity: float = 0.46,
    show_boxes: bool = True,
) -> tuple[dict[str, float], np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, list[dict[str, Any]]]:
    """Run full segmentation, histogram, texture, and spot feature extraction."""
    rgb = resize_for_analysis(rgb_raw, max_dim=640)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    leaf_mask, roi_mode = segment_leaf(rgb)
    # Slightly erode mask for interior pixel statistics to ignore anti-aliased border fringe
    inner_leaf = cv2.erode(leaf_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if inner_leaf.sum() < 500:
        inner_leaf = leaf_mask
    leaf_bool = inner_leaf > 0
    leaf_area = float(max(1, leaf_bool.sum()))

    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    r_f = rgb[:, :, 0].astype(np.float32)
    g_f = rgb[:, :, 1].astype(np.float32)
    b_f = rgb[:, :, 2].astype(np.float32)

    # Sensitivity shifts detection thresholds gently around 1.0
    sens_delta = (sensitivity - 1.0) * 18.0

    # --- Color zone classification inside leaf ---
    # Healthy green foliage
    green_mask = (hue >= 34) & (hue <= 89) & (sat >= 36) & (val >= 36) & leaf_bool

    # Yellow / chlorotic tissue (halos and stress yellowing)
    # Higher red relative to green compared to healthy chlorophyll
    ex_green_px = (2.0 * g_f - r_f - b_f) / 255.0
    rg_ratio = r_f / np.maximum(g_f, 1.0)
    yellow_mask = (
        (hue >= 17)
        & (hue <= 35)
        & (sat >= max(30, 52 - sens_delta))
        & (val >= 75)
        & (rg_ratio >= max(0.72, 0.88 - sens_delta * 0.005))
        & leaf_bool
    )

    # Necrotic brown / tan / rust tissue
    brown_mask = (
        ((hue <= 22) | (hue >= 165))
        & (sat >= max(16, 26 - sens_delta * 0.5))
        & (val >= 18)
        & (val <= 205)
        & (rg_ratio >= 0.88)
        & leaf_bool
    )

    # Deep dark necrotic spots / purplish-black rims
    dark_mask = (val <= max(44, 68 + sens_delta * 0.6)) & (ex_green_px < 0.08) & leaf_bool

    # Ash-gray / pale tan centers common in Septoria / Cercospora leaf spots
    gray_spot_mask = (
        (sat <= max(36, 48 + sens_delta * 0.4))
        & (val >= 70)
        & (val <= 215)
        & (rg_ratio >= 0.86)
        & (ex_green_px < 0.06)
        & leaf_bool
    )

    # Combine necrotic lesion components
    raw_lesion = (brown_mask | dark_mask | gray_spot_mask).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lesion_clean = cv2.morphologyEx(raw_lesion, cv2.MORPH_OPEN, k_open)
    lesion_clean = cv2.morphologyEx(lesion_clean, cv2.MORPH_CLOSE, k_close)
    lesion_clean = (lesion_clean & inner_leaf).astype(np.uint8)

    # Filter out tiny pixel specks (keep lesions >= 0.045% of leaf area and >= 20 px)
    min_spot_px = max(20, int(leaf_area * 0.00045))
    num_cc, cc_labels, cc_stats, cc_centroids = cv2.connectedComponentsWithStats(lesion_clean, connectivity=8)
    lesion_mask = np.zeros_like(lesion_clean)
    spot_areas: list[int] = []
    spot_circularities: list[float] = []
    valid_ids: list[int] = []
    spot_records: list[dict[str, Any]] = []

    for cid in range(1, num_cc):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < min_spot_px:
            continue
        comp = (cc_labels == cid).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        perim = float(cv2.arcLength(contours[0], True))
        circ = float(np.clip(4.0 * np.pi * area / max(perim * perim, 1.0), 0.0, 1.0))

        # Ignore ultra-thin stray edge slivers along the leaf margin
        x, y, bw, bh = (
            int(cc_stats[cid, cv2.CC_STAT_LEFT]),
            int(cc_stats[cid, cv2.CC_STAT_TOP]),
            int(cc_stats[cid, cv2.CC_STAT_WIDTH]),
            int(cc_stats[cid, cv2.CC_STAT_HEIGHT]),
        )
        lesion_mask[comp == 1] = 1
        valid_ids.append(cid)
        spot_areas.append(area)
        spot_circularities.append(circ)
        spot_records.append({
            "id": len(valid_ids),
            "area_px": area,
            "area_pct": round(100.0 * area / leaf_area, 2),
            "circularity": round(circ, 2),
            "bbox": (x, y, bw, bh),
            "centroid": (int(cc_centroids[cid][0]), int(cc_centroids[cid][1])),
            "contour": contours[0],
        })

    # Clean chlorotic halo mask (exclude necrotic lesion pixels)
    halo_raw = (yellow_mask & (lesion_mask == 0)).astype(np.uint8)
    halo_mask = cv2.morphologyEx(halo_raw, cv2.MORPH_OPEN, k_open)
    halo_mask = (halo_mask & inner_leaf).astype(np.uint8)

    # Measure how much yellow chlorosis directly surrounds lesions (ring band)
    if lesion_mask.sum() > 0:
        dil_band = cv2.dilate(lesion_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        halo_ring_px = float(((dil_band == 1) & (lesion_mask == 0) & (halo_mask == 1)).sum())
        halo_to_lesion_ratio = float(np.clip(halo_ring_px / max(float(lesion_mask.sum()), 1.0), 0.0, 5.0))
    else:
        halo_to_lesion_ratio = 0.0

    # --- Color histogram features (computed strictly inside leaf mask) ---
    hist_hue = cv2.calcHist([hsv], [0], inner_leaf, [36], [0, 180]).flatten()
    hist_hue = hist_hue / max(hist_hue.sum(), 1e-6)

    hist_rgb = {}
    for ch_idx, ch_name in enumerate(("R", "G", "B")):
        h_ch = cv2.calcHist([rgb], [ch_idx], inner_leaf, [32], [0, 256]).flatten()
        hist_rgb[ch_name] = h_ch / max(h_ch.sum(), 1e-6)

    hue_vals = hue[leaf_bool].astype(np.float32)
    sat_vals = sat[leaf_bool].astype(np.float32)
    val_vals = val[leaf_bool].astype(np.float32)
    p_nz = hist_hue[hist_hue > 1e-6]
    hue_entropy = float(-np.sum(p_nz * np.log2(p_nz)))

    # --- Texture features ---
    gray_f = gray.astype(np.float32)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    laplacian_var = float(np.var(lap[leaf_bool]))

    grad_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    gradient_mean = float(grad_mag[leaf_bool].mean())

    # Local intensity standard deviation (11x11 neighborhood)
    mean_local = cv2.blur(gray_f, (11, 11))
    sq_mean_local = cv2.blur(gray_f * gray_f, (11, 11))
    local_std = np.sqrt(np.maximum(sq_mean_local - mean_local * mean_local, 0.0))
    local_std_mean = float(local_std[leaf_bool].mean())

    concentric_score = _compute_concentric_score(gray, lesion_mask, cc_stats, cc_labels, valid_ids)

    # --- Aggregate numeric metrics ---
    lesion_px = float(lesion_mask.sum())
    halo_px = float(halo_mask.sum())
    affected_mask = np.clip(lesion_mask | halo_mask, 0, 1).astype(np.uint8)
    affected_px = float(affected_mask.sum())

    lesion_area_pct = 100.0 * lesion_px / leaf_area
    chlorosis_pct = 100.0 * halo_px / leaf_area
    affected_area_pct = 100.0 * affected_px / leaf_area
    healthy_green_pct = 100.0 * float((green_mask & (affected_mask == 0)).sum()) / leaf_area

    spot_count = len(spot_areas)
    avg_spot_pct = (100.0 * float(np.mean(spot_areas)) / leaf_area) if spot_areas else 0.0
    max_spot_pct = (100.0 * float(np.max(spot_areas)) / leaf_area) if spot_areas else 0.0
    mean_circ = float(np.mean(spot_circularities)) if spot_circularities else 0.0
    spot_density = 10000.0 * spot_count / leaf_area
    exg_mean = float(ex_green_px[leaf_bool].mean())

    features: dict[str, float] = {
        "healthy_green_pct": round(healthy_green_pct, 2),
        "chlorosis_pct": round(chlorosis_pct, 2),
        "lesion_area_pct": round(lesion_area_pct, 2),
        "affected_area_pct": round(affected_area_pct, 2),
        "spot_count": float(spot_count),
        "avg_spot_pct": round(avg_spot_pct, 2),
        "max_spot_pct": round(max_spot_pct, 2),
        "mean_circularity": round(mean_circ, 3),
        "spot_density": round(spot_density, 2),
        "halo_to_lesion_ratio": round(halo_to_lesion_ratio, 2),
        "concentric_score": round(concentric_score, 3),
        "exg_mean": round(exg_mean, 3),
        "hue_mean": round(float(hue_vals.mean()), 1),
        "hue_std": round(float(hue_vals.std()), 2),
        "hue_entropy": round(hue_entropy, 2),
        "sat_mean": round(float(sat_vals.mean()), 1),
        "val_mean": round(float(val_vals.mean()), 1),
        "laplacian_var": round(laplacian_var, 1),
        "local_std_mean": round(local_std_mean, 2),
        "gradient_mean": round(gradient_mean, 2),
    }

    # --- Build visual overlays ---
    overlay_heatmap = _render_heatmap_overlay(rgb, leaf_mask, lesion_mask, halo_mask, opacity=overlay_opacity)
    overlay_annotated = _render_annotated_overlay(rgb, leaf_mask, spot_records, halo_mask, show_boxes=show_boxes)

    return (
        features,
        hist_hue,
        hist_rgb,
        rgb,
        overlay_heatmap,
        overlay_annotated,
        leaf_mask,
        lesion_mask,
        halo_mask,
        roi_mode,
        spot_records,
    )


def _render_heatmap_overlay(
    rgb: np.ndarray,
    leaf_mask: np.ndarray,
    lesion_mask: np.ndarray,
    halo_mask: np.ndarray,
    opacity: float = 0.46,
) -> np.ndarray:
    """Blend crimson/red highlights over necrotic lesions and amber over yellow halos."""
    canvas = rgb.astype(np.float32)
    # Softly dim non-leaf background so leaf pops cleanly
    bg_bool = leaf_mask == 0
    canvas[bg_bool] = canvas[bg_bool] * 0.42 + np.array([6.0, 14.0, 9.0], dtype=np.float32) * 0.58

    alpha = float(np.clip(opacity, 0.15, 0.85))

    # Amber highlight for chlorotic halo
    halo_color = np.array([250.0, 194.0, 32.0], dtype=np.float32)
    h_bool = halo_mask > 0
    canvas[h_bool] = canvas[h_bool] * (1.0 - alpha * 0.80) + halo_color * (alpha * 0.80)

    # Crimson/coral highlight for necrotic lesions
    lesion_color = np.array([239.0, 62.0, 62.0], dtype=np.float32)
    l_bool = lesion_mask > 0
    canvas[l_bool] = canvas[l_bool] * (1.0 - alpha * 1.05) + lesion_color * (alpha * 1.05)

    # Subtle emerald contour tracing the segmented leaf perimeter
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    leaf_contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, leaf_contours, -1, (52, 211, 153), 2)
    return out


def _render_annotated_overlay(
    rgb: np.ndarray,
    leaf_mask: np.ndarray,
    spot_records: list[dict[str, Any]],
    halo_mask: np.ndarray,
    show_boxes: bool = True,
) -> np.ndarray:
    """Annotate detected lesions with crisp contours, bounding boxes, and ID badges."""
    out = rgb.copy()
    leaf_contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, leaf_contours, -1, (34, 197, 94), 2)

    # Faint yellow contour around chlorotic halo boundary
    if halo_mask.sum() > 150:
        halo_contours, _ = cv2.findContours(halo_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, halo_contours, -1, (245, 196, 56), 1)

    for rec in sorted(spot_records, key=lambda r: r["area_px"], reverse=True)[:24]:
        cv2.drawContours(out, [rec["contour"]], -1, (248, 86, 86), 2)
        if show_boxes:
            x, y, bw, bh = rec["bbox"]
            pad = 3
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(out.shape[1] - 1, x + bw + pad), min(out.shape[0] - 1, y + bh + pad)
            cv2.rectangle(out, (x0, y0), (x1, y1), (255, 128, 64), 1)
            label = f"#{rec['id']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            ty = max(th + 4, y0)
            cv2.rectangle(out, (x0, ty - th - 4), (x0 + tw + 4, ty), (18, 28, 22), -1)
            cv2.putText(out, label, (x0 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (253, 224, 71), 1, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Interpretable multi-class classifier
# ---------------------------------------------------------------------------

def classify_leaf(f: dict[str, float]) -> tuple[str, float, dict[str, float], str, str, list[str]]:
    """Classify leaf condition from extracted color, texture, and spot features."""
    lesion_pct = f["lesion_area_pct"]
    chlorosis_pct = f["chlorosis_pct"]
    affected_pct = f["affected_area_pct"]
    green_pct = f["healthy_green_pct"]
    spots = f["spot_count"]
    avg_spot = f["avg_spot_pct"]
    max_spot = f["max_spot_pct"]
    circ = f["mean_circularity"]
    halo_ratio = f["halo_to_lesion_ratio"]
    concentric = f["concentric_score"]
    hue_std = f["hue_std"]
    exg = f["exg_mean"]

    # Disease evidence (0 = clearly healthy, 1+ = strong visible pathology)
    disease_signal = (
        max(0.0, (lesion_pct - 0.8) / 3.5)
        + max(0.0, (affected_pct - 2.5) / 8.0)
        + max(0.0, (spots - 1.5) / 6.0) * 0.55
        + max(0.0, (hue_std - 11.5) / 10.0) * 0.45
    )

    # Raw affinity logits for each class
    healthy_score = (
        2.6 * np.clip((green_pct - 72.0) / 24.0, -1.2, 1.3)
        + 1.4 * np.clip((exg - 0.14) / 0.22, -1.0, 1.2)
        - 2.4 * min(disease_signal, 2.2)
        + 0.7
    )

    # Early Blight: fewer large lesions, broad yellow halos, concentric ring texture
    blight_score = (
        -0.8
        + 1.65 * np.clip(max_spot / 2.6, 0.0, 1.6)
        + 1.35 * np.clip(avg_spot / 1.45, 0.0, 1.6)
        + 1.45 * np.clip(halo_ratio / 1.4, 0.0, 1.5)
        + 1.15 * np.clip(chlorosis_pct / 16.0, 0.0, 1.5)
        + 1.25 * concentric
        + 0.85 * np.clip(disease_signal / 1.3, 0.0, 1.2)
        - 0.75 * np.clip((spots - 9.0) / 8.0, 0.0, 1.2)
    )

    # Leaf Spot: many small-to-medium discrete circular spots, tighter halos
    spot_score = (
        -0.8
        + 2.15 * np.clip((spots - 3.0) / 9.0, -0.3, 1.6)
        + 1.10 * np.clip(circ / 0.72, 0.0, 1.3) * (1.0 if spots >= 4 else 0.15)
        + 1.15 * np.clip((1.1 - avg_spot) / 0.9, -0.4, 1.2) * (1.0 if spots >= 4 else 0.15)
        + 0.80 * np.clip((1.2 - halo_ratio) / 1.0, 0.0, 1.0) * (1.0 if spots >= 3 else 0.1)
        + 0.85 * np.clip(disease_signal / 1.3, 0.0, 1.2)
        - 0.75 * np.clip((max_spot - 3.2) / 3.0, 0.0, 1.1)
    )

    # Temperature-scaled softmax for intuitive probabilities
    labels = ["Healthy", "Early Blight", "Leaf Spot"]
    raw = np.array([healthy_score, blight_score, spot_score], dtype=np.float64)
    raw = raw - np.max(raw)
    exp_vals = np.exp(raw * 1.12)
    probs = exp_vals / np.sum(exp_vals)

    prob_dict = {lbl: round(float(p * 100.0), 1) for lbl, p in zip(labels, probs)}
    # Ensure displayed sum is cleanly 100.0
    best_idx = int(np.argmax(probs))
    pred = labels[best_idx]
    diff = round(100.0 - sum(prob_dict.values()), 1)
    prob_dict[pred] = round(prob_dict[pred] + diff, 1)
    confidence = prob_dict[pred]

    # Severity tier
    if pred == "Healthy" or affected_pct < 2.0:
        severity, sev_color = "Minimal / Healthy", "#22C55E"
    elif affected_pct < 12.0 and lesion_pct < 4.5:
        severity, sev_color = "Low", "#84CC16"
    elif affected_pct < 28.0 and lesion_pct < 11.0:
        severity, sev_color = "Moderate", "#F59E0B"
    elif affected_pct < 45.0:
        severity, sev_color = "High", "#F97316"
    else:
        severity, sev_color = "Severe", "#EF4444"

    # Human-readable diagnostic drivers
    drivers: list[str] = []
    if pred == "Healthy":
        drivers.append(f"{green_pct:.1f}% uniform healthy green area")
        drivers.append(f"Low hue spread (σ = {hue_std:.1f})")
        drivers.append(f"Minimal necrotic area ({lesion_pct:.1f}%)")
        if exg > 0.16:
            drivers.append(f"Strong Excess Green Index ({exg:.2f})")
    elif pred == "Early Blight":
        drivers.append(f"Large primary lesion ({max_spot:.1f}% of leaf)")
        if chlorosis_pct > 2.5:
            drivers.append(f"Broad chlorotic yellow halo ({chlorosis_pct:.1f}%)")
        if concentric > 0.25:
            drivers.append(f"Concentric ring texture score ({concentric:.2f})")
        drivers.append(f"Halo-to-lesion ratio ({halo_ratio:.2f}x)")
    else:
        drivers.append(f"{int(spots)} discrete necrotic spots detected")
        drivers.append(f"Avg. spot size {avg_spot:.2f}% of leaf")
        drivers.append(f"Spot circularity ({circ:.2f})")
        drivers.append(f"Compact halo-to-lesion ratio ({halo_ratio:.2f}x)")

    return pred, confidence, prob_dict, severity, sev_color, drivers


def analyze_image(
    pil_img: Image.Image,
    sensitivity: float = 1.0,
    overlay_opacity: float = 0.46,
    show_boxes: bool = True,
) -> AnalysisResult:
    """Complete end-to-end analysis pipeline for a PIL Image."""
    pil_fixed = ImageOps.exif_transpose(pil_img).convert("RGB")
    rgb_raw = np.array(pil_fixed)

    (
        features,
        hist_hue,
        hist_rgb,
        rgb_resized,
        overlay_heatmap,
        overlay_annotated,
        leaf_mask,
        lesion_mask,
        halo_mask,
        roi_mode,
        _,
    ) = extract_features_and_visuals(
        rgb_raw,
        sensitivity=sensitivity,
        overlay_opacity=overlay_opacity,
        show_boxes=show_boxes,
    )

    pred, conf, probs, sev, sev_color, drivers = classify_leaf(features)

    return AnalysisResult(
        predicted_class=pred,
        confidence=conf,
        probabilities=probs,
        severity=sev,
        severity_color=sev_color,
        drivers=drivers,
        features=features,
        hist_hue=hist_hue,
        hist_rgb=hist_rgb,
        rgb_resized=rgb_resized,
        overlay_heatmap=overlay_heatmap,
        overlay_annotated=overlay_annotated,
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
        halo_mask=halo_mask,
        roi_mode=roi_mode,
    )


# ---------------------------------------------------------------------------
# Dark-themed Matplotlib charts
# ---------------------------------------------------------------------------

def plot_probability_chart(probs: dict[str, float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 2.55), dpi=130)
    fig.patch.set_facecolor("#101B14")
    ax.set_facecolor("#101B14")

    labels = list(probs.keys())
    values = [probs[k] for k in labels]
    colors = [CLASS_META[k]["color"] for k in labels]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, height=0.52, color=colors, edgecolor="none", alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#DCFCE7", fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Model Score (%)", color="#82A690", fontsize=8.5)
    ax.tick_params(axis="x", colors="#82A690", labelsize=8)
    ax.grid(axis="x", color="#1E3527", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#213B2C")

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 2.0, 99.0),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            color="#F0FDF4",
            fontsize=8.8,
            fontweight="bold",
        )

    plt.tight_layout(pad=0.9)
    return fig


def plot_color_histograms(hist_hue: np.ndarray, hist_rgb: dict[str, np.ndarray]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.55), dpi=130)
    fig.patch.set_facecolor("#101B14")

    # Left: HSV Hue histogram with colorized bins
    ax0 = axes[0]
    ax0.set_facecolor("#101B14")
    hue_centers = np.linspace(0, 180, len(hist_hue), endpoint=False) + 2.5
    bar_colors = []
    for h_val in hue_centers:
        swatch = np.uint8([[[int(h_val), 210, 215]]])
        rgb_sw = cv2.cvtColor(swatch, cv2.COLOR_HSV2RGB)[0, 0] / 255.0
        bar_colors.append(rgb_sw)
    ax0.bar(hue_centers, hist_hue * 100.0, width=4.6, color=bar_colors, alpha=0.92)
    ax0.set_title("Leaf HSV Hue Distribution", color="#D1FAE5", fontsize=9.5, fontweight="bold", pad=8)
    ax0.set_xlabel("Hue Angle (0–180 OpenCV)", color="#82A690", fontsize=8)
    ax0.set_ylabel("% Leaf Pixels", color="#82A690", fontsize=8)
    ax0.tick_params(colors="#82A690", labelsize=7.5)
    ax0.set_xlim(0, 180)
    ax0.grid(axis="y", color="#1E3527", linestyle="--", linewidth=0.6)

    # Right: RGB channel distributions
    ax1 = axes[1]
    ax1.set_facecolor("#101B14")
    bins = np.linspace(0, 255, len(hist_rgb["R"]))
    channel_styles = [("R", "#F87171"), ("G", "#34D399"), ("B", "#60A5FA")]
    for ch_name, ch_color in channel_styles:
        vals = hist_rgb[ch_name] * 100.0
        ax1.plot(bins, vals, color=ch_color, linewidth=1.7, label=ch_name)
        ax1.fill_between(bins, vals, color=ch_color, alpha=0.14)
    ax1.set_title("Leaf RGB Channel Histogram", color="#D1FAE5", fontsize=9.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Pixel Intensity (0–255)", color="#82A690", fontsize=8)
    ax1.set_ylabel("% Leaf Pixels", color="#82A690", fontsize=8)
    ax1.tick_params(colors="#82A690", labelsize=7.5)
    ax1.set_xlim(0, 255)
    ax1.grid(axis="y", color="#1E3527", linestyle="--", linewidth=0.6)
    ax1.legend(frameon=False, labelcolor="#DCFCE7", fontsize=7.8, loc="upper right")

    for ax in axes:
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#213B2C")

    plt.tight_layout(pad=0.95)
    return fig


def plot_tissue_breakdown(f: dict[str, float]) -> plt.Figure:
    """Horizontal stacked bar showing healthy, chlorotic, and necrotic leaf ratios."""
    fig, ax = plt.subplots(figsize=(5.2, 1.05), dpi=130)
    fig.patch.set_facecolor("#101B14")
    ax.set_facecolor("#101B14")

    healthy = max(0.0, f["healthy_green_pct"])
    chlorosis = max(0.0, f["chlorosis_pct"])
    lesion = max(0.0, f["lesion_area_pct"])
    other = max(0.0, 100.0 - (healthy + chlorosis + lesion))

    segments = [
        ("Healthy Green", healthy, "#22C55E"),
        ("Chlorotic Halo", chlorosis, "#F59E0B"),
        ("Necrotic Lesion", lesion, "#EF4444"),
        ("Other / Margin", other, "#334E3F"),
    ]
    left = 0.0
    for name, val, color in segments:
        if val <= 0.05:
            continue
        ax.barh([0], [val], left=left, height=0.52, color=color, edgecolor="#101B14", linewidth=1.2)
        if val >= 10.0:
            ax.text(left + val / 2, 0, f"{val:.0f}%", va="center", ha="center", color="#07120B", fontsize=8, fontweight="bold")
        left += val

    ax.set_xlim(0, max(100.0, left))
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color="#82A690", fontsize=7.5)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#213B2C")
    plt.tight_layout(pad=0.45)
    return fig


# ---------------------------------------------------------------------------
# Sample loading helper
# ---------------------------------------------------------------------------

@st.cache_resource
def ensure_samples() -> dict[str, Path]:
    return generate_all_samples(output_dir=DEFAULT_OUTPUT_DIR, force=False)


# ---------------------------------------------------------------------------
# Main dashboard layout
# ---------------------------------------------------------------------------

def _select_sample(label: str) -> None:
    """Ensure sample images exist and switch the active view to the clicked sample."""
    sample_paths = generate_all_samples(output_dir=DEFAULT_OUTPUT_DIR, force=False)
    if label in sample_paths:
        st.session_state["active_source"] = "sample"
        st.session_state["selected_sample"] = label


def main() -> None:
    sample_paths = ensure_samples()

    # Initialize session state so sample buttons and uploads switch cleanly
    st.session_state.setdefault("active_source", "sample")
    st.session_state.setdefault("selected_sample", "Early Blight")
    st.session_state.setdefault("last_upload_id", None)

    # Hero header
    st.markdown(
        """
        <div class="hero-bar">
            <div>
                <h1 class="hero-title">🌿 AgriScan &middot; Crop Leaf Disease Detector</h1>
                <p class="hero-sub">
                    Self-contained OpenCV &amp; NumPy diagnostic prototype for foliar health screening,
                    lesion highlighting, and field treatment planning.
                </p>
            </div>
            <span class="status-pill">● CV ENGINE READY &middot; OFFLINE MODE</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Prominent main-page input deck: file uploader + 3 clickable sample buttons
    with st.container(border=True):
        deck_left, deck_right = st.columns([1.25, 1.0], gap="large")

        with deck_left:
            st.markdown(
                '<div class="input-deck-label">Upload a Leaf Image (.jpg / .png)</div>',
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "Upload a .jpg or .png crop leaf image for instant diagnosis",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                key="main_leaf_uploader",
                help="Place a single leaf on a plain light or neutral background for best segmentation.",
            )
            # Switch to upload mode automatically whenever a new file is uploaded
            if uploaded is not None:
                upload_id = (uploaded.name, uploaded.size)
                if st.session_state["last_upload_id"] != upload_id:
                    st.session_state["last_upload_id"] = upload_id
                    st.session_state["active_source"] = "upload"
            else:
                st.session_state["last_upload_id"] = None
                if st.session_state["active_source"] == "upload":
                    st.session_state["active_source"] = "sample"

        with deck_right:
            st.markdown(
                '<div class="input-deck-label">Or Test Instantly With a Generated Sample</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="input-deck-hint">'
                "Each button auto-generates the sample if missing and runs full disease analysis."
                "</div>",
                unsafe_allow_html=True,
            )
            active_sample = (
                st.session_state["selected_sample"]
                if st.session_state["active_source"] == "sample"
                else None
            )
            b1, b2, b3 = st.columns(3)
            with b1:
                st.button(
                    "Healthy Leaf",
                    key="btn_sample_healthy",
                    type="primary" if active_sample == "Healthy" else "secondary",
                    width="stretch",
                    on_click=_select_sample,
                    args=("Healthy",),
                )
            with b2:
                st.button(
                    "Early Blight",
                    key="btn_sample_blight",
                    type="primary" if active_sample == "Early Blight" else "secondary",
                    width="stretch",
                    on_click=_select_sample,
                    args=("Early Blight",),
                )
            with b3:
                st.button(
                    "Leaf Spot",
                    key="btn_sample_spot",
                    type="primary" if active_sample == "Leaf Spot" else "secondary",
                    width="stretch",
                    on_click=_select_sample,
                    args=("Leaf Spot",),
                )

    # Resolve the active image based on session state
    selected_image: Image.Image | None = None
    source_label = ""
    if st.session_state["active_source"] == "upload" and uploaded is not None:
        selected_image = Image.open(io.BytesIO(uploaded.getvalue()))
        source_label = f"Uploaded · {uploaded.name}"
    else:
        sample_choice = st.session_state["selected_sample"]
        sample_paths = generate_all_samples(output_dir=DEFAULT_OUTPUT_DIR, force=False)
        img_path = sample_paths[sample_choice]
        selected_image = Image.open(img_path)
        source_label = f"Sample · {sample_choice} ({img_path.name})"

    # Sidebar controls
    with st.sidebar:
        st.markdown("## Active Leaf Preview")
        st.image(selected_image, caption=source_label, width="stretch")

        st.markdown("---")
        st.markdown("## Visual & Detection Settings")
        sensitivity = st.slider(
            "Lesion Sensitivity",
            min_value=0.6,
            max_value=1.5,
            value=1.0,
            step=0.05,
            help="Higher values flag fainter yellow halos and subtle spots.",
        )
        overlay_opacity = st.slider(
            "Highlight Overlay Opacity",
            min_value=0.20,
            max_value=0.80,
            value=0.46,
            step=0.02,
        )
        show_boxes = st.checkbox("Show Bounding Boxes & IDs", value=True)

        st.markdown("---")
        if st.button("Regenerate Sample Images", width="stretch"):
            ensure_samples.clear()
            generate_all_samples(output_dir=DEFAULT_OUTPUT_DIR, force=True)
            st.toast("Sample leaf images regenerated!", icon="✅")
            st.rerun()

        st.caption(
            "No large external datasets or GPU required. "
            "Features extracted live with OpenCV, PIL, and NumPy."
        )

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # Run CV analysis pipeline
    result = analyze_image(
        selected_image,
        sensitivity=sensitivity,
        overlay_opacity=overlay_opacity,
        show_boxes=show_boxes,
    )
    meta = CLASS_META[result.predicted_class]
    f = result.features

    # Top KPI summary strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top: 3px solid {meta['color']};">
                <div class="kpi-label">Detected Condition</div>
                <div class="kpi-value" style="color:{meta['color']};">{result.predicted_class}</div>
                <div class="kpi-note">{meta['scientific']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Confidence Score</div>
                <div class="kpi-value">{result.confidence:.1f}%</div>
                <div class="kpi-note">Severity: <strong style="color:{result.severity_color};">{result.severity}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Affected Leaf Area</div>
                <div class="kpi-value">{f['affected_area_pct']:.1f}%</div>
                <div class="kpi-note">Necrotic {f['lesion_area_pct']:.1f}% &middot; Halo {f['chlorosis_pct']:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Lesions Detected</div>
                <div class="kpi-value">{int(f['spot_count'])}</div>
                <div class="kpi-note">Mode: {result.roi_mode}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Diagnostic summary + key visual drivers strip
    chips_html = "".join(f'<span class="driver-chip">✓ {d}</span>' for d in result.drivers)
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">Diagnostic Assessment &middot; {source_label}</div>
            <p style="margin:0 0 0.55rem 0; color:#D9F0E2; font-size:0.93rem;">
                {meta['summary']}
            </p>
            <div>{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main visual inspection panel
    tab_visual, tab_masks, tab_features = st.tabs([
        "Visual Detection Views",
        "Segmentation Masks",
        "Extracted Feature Vector",
    ])

    with tab_visual:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="img-cap">1. Original Leaf</div>', unsafe_allow_html=True)
            st.image(result.rgb_resized, width="stretch")
        with c2:
            st.markdown('<div class="img-cap">2. Affected Area Highlight</div>', unsafe_allow_html=True)
            st.image(result.overlay_heatmap, width="stretch")
        with c3:
            st.markdown('<div class="img-cap">3. Annotated Lesions</div>', unsafe_allow_html=True)
            st.image(result.overlay_annotated, width="stretch")

        st.markdown(
            """
            <div class="legend-row">
                <span><span class="dot" style="background:#22C55E;"></span>Leaf Perimeter Mask</span>
                <span><span class="dot" style="background:#F5C438;"></span>Chlorotic / Yellow Halo</span>
                <span><span class="dot" style="background:#EF4444;"></span>Necrotic Spot / Blight Tissue</span>
                <span><span class="dot" style="background:#FF8040;"></span>Lesion Bounding Box</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_masks:
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown('<div class="img-cap">Leaf ROI Mask</div>', unsafe_allow_html=True)
            st.image(result.leaf_mask * 255, clamp=True, width="stretch")
        with m2:
            st.markdown('<div class="img-cap">Chlorotic Halo Mask</div>', unsafe_allow_html=True)
            st.image(result.halo_mask * 255, clamp=True, width="stretch")
        with m3:
            st.markdown('<div class="img-cap">Necrotic Lesion Mask</div>', unsafe_allow_html=True)
            st.image(result.lesion_mask * 255, clamp=True, width="stretch")

    with tab_features:
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            st.markdown("**Color & Chlorophyll Features**")
            st.json({
                "healthy_green_pct": f["healthy_green_pct"],
                "chlorosis_pct": f["chlorosis_pct"],
                "lesion_area_pct": f["lesion_area_pct"],
                "exg_mean": f["exg_mean"],
                "hue_mean": f["hue_mean"],
                "hue_std": f["hue_std"],
                "hue_entropy": f["hue_entropy"],
            })
        with fc2:
            st.markdown("**Spot Morphology Features**")
            st.json({
                "spot_count": int(f["spot_count"]),
                "avg_spot_pct": f["avg_spot_pct"],
                "max_spot_pct": f["max_spot_pct"],
                "mean_circularity": f["mean_circularity"],
                "spot_density_per_10k_px": f["spot_density"],
                "halo_to_lesion_ratio": f["halo_to_lesion_ratio"],
            })
        with fc3:
            st.markdown("**Texture & Edge Features**")
            st.json({
                "concentric_ring_score": f["concentric_score"],
                "laplacian_variance": f["laplacian_var"],
                "local_std_mean": f["local_std_mean"],
                "sobel_gradient_mean": f["gradient_mean"],
                "sat_mean": f["sat_mean"],
                "val_mean": f["val_mean"],
            })

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Charts row: Probability breakdown + tissue ratio | Color histograms
    ch_left, ch_right = st.columns([1.0, 1.38])
    with ch_left:
        st.markdown('<div class="panel-title">Classification Probabilities</div>', unsafe_allow_html=True)
        fig_prob = plot_probability_chart(result.probabilities)
        st.pyplot(fig_prob, width="stretch")
        plt.close(fig_prob)

        st.markdown('<div class="panel-title" style="margin-top:0.55rem;">Leaf Tissue Composition</div>', unsafe_allow_html=True)
        fig_comp = plot_tissue_breakdown(f)
        st.pyplot(fig_comp, width="stretch")
        plt.close(fig_comp)

    with ch_right:
        st.markdown('<div class="panel-title">Color Histograms (Segmented Leaf ROI)</div>', unsafe_allow_html=True)
        fig_hist = plot_color_histograms(result.hist_hue, result.hist_rgb)
        st.pyplot(fig_hist, width="stretch")
        plt.close(fig_hist)

        # Quick numeric reference strip beneath histogram
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("ExG Index", f"{f['exg_mean']:.2f}")
        s2.metric("Hue Spread (σ)", f"{f['hue_std']:.1f}")
        s3.metric("Ring Score", f"{f['concentric_score']:.2f}")
        s4.metric("Laplacian Var", f"{f['laplacian_var']:.0f}")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Treatment recommendations section
    st.markdown(
        f'<div class="panel-title" style="font-size:0.96rem;">Recommended Farming Treatment Steps &middot; {result.predicted_class}</div>',
        unsafe_allow_html=True,
    )
    accent = meta["accent_class"]
    t1, t2 = st.columns(2)
    with t1:
        imm_items = "".join(f"<li>{item}</li>" for item in meta["immediate"])
        st.markdown(
            f"""
            <div class="treat-card {accent}">
                <div class="treat-heading">1. Immediate Field Actions</div>
                <ul class="treat-list">{imm_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t2:
        org_items = "".join(f"<li>{item}</li>" for item in meta["organic"])
        st.markdown(
            f"""
            <div class="treat-card {accent}">
                <div class="treat-heading">2. Organic &amp; Biological Options</div>
                <ul class="treat-list">{org_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    t3, t4 = st.columns(2)
    with t3:
        chem_items = "".join(f"<li>{item}</li>" for item in meta["chemical"])
        st.markdown(
            f"""
            <div class="treat-card {accent}">
                <div class="treat-heading">3. Conventional / Chemical Control</div>
                <ul class="treat-list">{chem_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with t4:
        prev_items = "".join(f"<li>{item}</li>" for item in meta["preventive"])
        st.markdown(
            f"""
            <div class="treat-card">
                <div class="treat-heading">4. Preventive Cultural Practices</div>
                <ul class="treat-list">{prev_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(f"**Monitoring Schedule:** {meta['monitor_interval']}")

    st.markdown(
        """
        <div class="app-footer">
            <strong>Prototype Disclaimer:</strong> AgriScan is a self-contained computer-vision prototype
            using deterministic OpenCV/NumPy color histogram, texture, and lesion-morphology heuristics.
            It is designed for rapid testing and educational demonstration—not as a substitute for
            laboratory plant pathology testing or licensed agronomic advice. Always read product labels
            before applying crop protection chemicals.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
