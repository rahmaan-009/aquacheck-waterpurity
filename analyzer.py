"""
AI Water Purity & pH Colorimetric Analyzer (Class 12 CBSE Project — Enhanced v2)
Uses Pillow (PIL) and NumPy for:
  1. Center-ROI color feature extraction (RGB, HSV, Color Neutrality)
  2. Optical turbidity & salt-crystal/micro-bubble specular haze estimation
  3. Weighted k-NN interpolation in perceptual RGB space against a calibrated
     14-point Universal Indicator pH reference dataset
  4. Hybrid Vision + Optional TDS/Source evaluation aligned with BIS IS 10500:2012
     (pH 6.5-8.5, Turbidity <= 1/5 NTU, TDS <= 500/2000 mg/L)
"""

import colorsys
import io
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PH_ANCHORS: List[Tuple[float, Tuple[int, int, int], str]] = [
    (1.0, (217, 38, 44), "Strong Acid (Red)"),
    (2.0, (235, 84, 40), "Acidic (Red-Orange)"),
    (3.0, (245, 130, 32), "Acidic (Orange)"),
    (4.0, (250, 175, 24), "Acidic (Amber-Yellow)"),
    (5.0, (244, 215, 36), "Weakly Acidic (Yellow)"),
    (6.0, (184, 214, 52), "Slightly Acidic (Yellow-Green)"),
    (7.0, (68, 178, 72), "Neutral (Green)"),
    (8.0, (24, 158, 128), "Slightly Alkaline (Teal)"),
    (9.0, (32, 138, 184), "Alkaline (Cyan-Blue)"),
    (10.0, (46, 98, 178), "Alkaline (Blue)"),
    (11.0, (76, 68, 158), "Strongly Alkaline (Indigo)"),
    (12.0, (114, 54, 148), "Strongly Alkaline (Violet)"),
    (13.0, (146, 48, 132), "Very Strongly Alkaline (Purple)"),
    (14.0, (122, 34, 96), "Extreme Alkaline (Deep Magenta)"),
]


def _rgb_to_hsv_deg(r: float, g: float, b: float) -> Tuple[float, float, float]:
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return round(h * 360.0, 1), round(s * 100.0, 1), round(v * 100.0, 1)


def _weighted_knn_ph(r: float, g: float, b: float, k: int = 2) -> Tuple[float, str, float]:
    """Weighted k-NN in perceptual redmean RGB space."""
    distances = []
    for ph, (ar, ag, ab), label in PH_ANCHORS:
        rmean = 0.5 * (r + ar)
        dr = r - ar
        dg = g - ag
        db = b - ab
        dist = math.sqrt(
            (2.0 + rmean / 256.0) * (dr * dr)
            + 4.0 * (dg * dg)
            + (2.0 + (255.0 - rmean) / 256.0) * (db * db)
        )
        distances.append((dist, ph, label))

    distances.sort(key=lambda x: x[0])
    nearest = distances[:k]

    if nearest[0][0] < 1e-3:
        return nearest[0][1], nearest[0][2], 99.0

    weights = [1.0 / (d + 1e-6) ** 2 for d, _, _ in nearest]
    total_w = sum(weights)
    est_ph = sum(w * ph for w, (_, ph, _) in zip(weights, nearest)) / total_w
    est_ph = round(max(1.0, min(14.0, est_ph)), 1)
    confidence = round(max(45.0, min(98.0, 100.0 - (nearest[0][0] / 4.5))), 1)
    return est_ph, nearest[0][2], confidence


def _estimate_water_sample_ph(h: float, s: float, v: float) -> float:
    """Estimate optical pH for direct water sample photos."""
    if s < 10.0 and v >= 72.0:
        return 7.2
    # Coastal / saline aqua-cyan scatter tends slightly alkaline (7.8-8.3)
    if 165.0 <= h <= 220.0:
        return round(min(8.6, 7.4 + (s / 35.0)), 1)
    if 15.0 <= h < 65.0:
        return round(max(4.5, 6.6 - (s / 45.0)), 1)
    if h < 15.0 or h >= 330.0:
        return round(max(4.0, 6.2 - (s / 40.0)), 1)
    if 65.0 <= h < 165.0:
        return round(min(9.2, 7.6 + (s / 55.0)), 1)
    return round(min(9.5, 7.7 + (s / 50.0)), 1)


def analyze_water_image(
    image_bytes: bytes,
    mode: str = "auto",
    tds_ppm: Optional[float] = None,
    source_type: str = "unknown",
) -> Dict:
    """
    Analyze an uploaded water sample or pH strip image with optional TDS & source context.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((320, 320))
    arr = np.asarray(img, dtype=np.float32)

    h_px, w_px, _ = arr.shape
    y0, y1 = int(h_px * 0.30), max(int(h_px * 0.70), int(h_px * 0.30) + 1)
    x0, x1 = int(w_px * 0.30), max(int(w_px * 0.70), int(w_px * 0.30) + 1)
    roi = arr[y0:y1, x0:x1]

    mean_rgb = roi.mean(axis=(0, 1))
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    h_deg, s_pct, v_pct = _rgb_to_hsv_deg(r, g, b)
    hex_color = f"#{int(round(r)):02x}{int(round(g)):02x}{int(round(b)):02x}"

    gray = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    std_luma = float(np.std(gray))
    median_luma = float(np.median(gray))
    gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    texture_score = float(gx + gy)

    # Specular / salt-crystal / micro-bubble haze ratio: bright outlier pixels > median + 18
    specular_ratio = float(np.mean(gray > (median_luma + 18.0)) * 100.0)
    # Estimated optical turbidity in NTU (heuristic proxy)
    est_ntu = round(max(0.2, (std_luma * 0.35) + (texture_score * 0.6) + max(0.0, s_pct - 8.0) * 0.25), 1)

    detected_mode = mode
    if mode == "auto":
        detected_mode = "strip" if s_pct >= 42.0 else "water"

    saline_cue = False
    if detected_mode == "strip":
        est_ph, color_label, confidence = _weighted_knn_ph(r, g, b, k=2)
        if 6.5 <= est_ph <= 8.5:
            purity_score = round(max(82.0, 98.0 - abs(est_ph - 7.2) * 8.0), 1)
            clarity_status = "Neutral / Safe pH Band"
        elif 5.5 <= est_ph < 6.5 or 8.5 < est_ph <= 9.2:
            dev = min(abs(est_ph - 6.5), abs(est_ph - 8.5))
            purity_score = round(max(45.0, 72.0 - dev * 20.0), 1)
            clarity_status = "Mildly Off-Neutral pH"
        else:
            dev = min(abs(est_ph - 6.5), abs(est_ph - 8.5))
            purity_score = round(max(8.0, 42.0 - dev * 8.0), 1)
            clarity_status = "Extreme Acidic / Alkaline pH"
    else:
        est_ph = _estimate_water_sample_ph(h_deg, s_pct, v_pct)
        # Detect saline / seawater / cloudy-salt optical cues:
        # 1) Cyan-aqua mineral scatter (165-220 deg, S >= 10%)
        # 2) Milky/crystalline salt haze (specular_ratio >= 8% or std_luma >= 9 with low-to-mid saturation)
        if (165.0 <= h_deg <= 220.0 and s_pct >= 10.0) or (specular_ratio >= 8.0 and std_luma >= 8.5):
            saline_cue = True

        color_label = (
            "Clear / Neutral"
            if s_pct < 10.0 and v_pct >= 72.0 and not saline_cue
            else ("Saline / Mineral Scatter" if saline_cue else "Tinted / Discolored")
        )
        sat_penalty = min(55.0, s_pct * 1.15)
        dark_penalty = max(0.0, (72.0 - v_pct) * 0.75)
        turbidity_penalty = min(30.0, max(0.0, (std_luma - 5.0) * 1.1 + (texture_score - 2.0) * 1.4))
        saline_penalty = 18.0 if saline_cue else 0.0
        purity_score = round(max(5.0, min(98.0, 100.0 - sat_penalty - dark_penalty - turbidity_penalty - saline_penalty)), 1)
        confidence = round(max(58.0, 92.0 - turbidity_penalty * 0.7), 1)

        if purity_score >= 78.0 and est_ntu <= 5.0:
            clarity_status = f"Optically Clear (~{est_ntu} NTU)"
        elif purity_score >= 50.0:
            clarity_status = f"Slightly Turbid / Hazy (~{est_ntu} NTU)"
        else:
            clarity_status = f"High Turbidity / Discolored (~{est_ntu} NTU)"

    # Apply explicit source_type & TDS overrides (BIS IS 10500:2012: TDS <= 500 acceptable, <= 2000 permissible)
    if source_type == "seawater":
        purity_score = min(purity_score, 12.0)
        est_ph = max(est_ph, 8.1)
        verdict = "NOT DRINKABLE (SALT WATER)"
        verdict_level = "unsafe"
        advice = (
            "Source identified as Sea / Salt Water (~35,000 ppm TDS). Far exceeds BIS IS 10500:2012 "
            "permissible TDS limit (2,000 mg/L). Do NOT drink—requires desalination (RO / distillation)."
        )
    elif tds_ppm is not None and tds_ppm > 2000:
        purity_score = min(purity_score, 18.0)
        verdict = "NOT DRINKABLE (HIGH SALINITY / TDS)"
        verdict_level = "unsafe"
        advice = (
            f"Measured TDS ({tds_ppm:.0f} ppm) exceeds the BIS IS 10500:2012 maximum permissible limit "
            "(2,000 mg/L). High dissolved salts/minerals—unsafe for drinking without RO desalination."
        )
    elif tds_ppm is not None and tds_ppm > 500:
        purity_score = min(purity_score, 62.0)
        verdict = "CAUTION (HIGH TDS — RO NEEDED)"
        verdict_level = "caution"
        advice = (
            f"Measured TDS ({tds_ppm:.0f} ppm) exceeds the BIS IS 10500:2012 acceptable limit (500 mg/L). "
            "Use Reverse Osmosis (RO) filtration before regular drinking."
        )
    else:
        ph_ok = 6.5 <= est_ph <= 8.5
        if not (5.8 <= est_ph <= 9.0) or purity_score < 48.0:
            verdict = "NOT DRINKABLE"
            verdict_level = "unsafe"
            advice = (
                f"Unsafe profile: purity score {purity_score}% and estimated pH {est_ph} "
                "(outside BIS IS 10500:2012 safe band 6.5–8.5 or heavily turbid/contaminated). "
                "Do NOT consume; requires full treatment or an alternate source."
            )
        elif saline_cue and detected_mode == "water":
            verdict = "CAUTION (POSSIBLE SALINITY / HAZE)"
            verdict_level = "caution"
            advice = (
                f"Detected mineral scatter / salt-haze cues (Purity {purity_score}%, est. pH {est_ph}). "
                "If this is salt or coastal water, do NOT drink—dissolved NaCl cannot be fully measured by camera alone; "
                "verify with a TDS meter (< 500 ppm)."
            )
        elif ph_ok and purity_score >= 78.0:
            if tds_ppm is not None:
                verdict = "DRINKABLE"
                verdict_level = "safe"
                advice = (
                    f"Verified safe: estimated pH ({est_ph}) is within 6.5–8.5, optical clarity is high ({purity_score}%), "
                    f"and TDS ({tds_ppm:.0f} ppm) meets BIS IS 10500:2012 acceptable limits (≤ 500 mg/L)."
                )
            else:
                verdict = "OPTICALLY CLEAR (VERIFY TDS)"
                verdict_level = "safe"
                advice = (
                    f"Optically clear ({purity_score}% purity, est. pH {est_ph} within 6.5–8.5). "
                    "Note: Dissolved salt (NaCl) and clear chemicals are invisible to a camera—confirm TDS < 500 ppm "
                    "before drinking if the source is unknown."
                )
        elif (5.8 <= est_ph <= 9.0) and purity_score >= 48.0:
            verdict = "CAUTION (BOIL / FILTER)"
            verdict_level = "caution"
            advice = (
                f"Water shows moderate discoloration/turbidity ({purity_score}% purity) or borderline pH ({est_ph}). "
                "Do not drink directly—filter through activated carbon / RO and boil before consumption."
            )
        else:
            verdict = "NOT DRINKABLE"
            verdict_level = "unsafe"
            advice = (
                f"Unsafe profile: purity score {purity_score}% and estimated pH {est_ph} "
                "(outside BIS IS 10500:2012 safe band 6.5–8.5 or heavily turbid/contaminated). "
                "Do NOT consume; requires full treatment or an alternate source."
            )

    return {
        "mode_used": detected_mode,
        "purity_score": purity_score,
        "estimated_ph": est_ph,
        "estimated_ntu": est_ntu,
        "specular_haze_pct": round(specular_ratio, 1),
        "saline_cue": saline_cue,
        "verdict": verdict,
        "verdict_level": verdict_level,
        "clarity_status": clarity_status,
        "color_label": color_label,
        "confidence_pct": confidence,
        "advice": advice,
        "dominant_rgb": [int(round(r)), int(round(g)), int(round(b))],
        "dominant_hex": hex_color,
        "hsv": {"h": h_deg, "s": s_pct, "v": v_pct},
    }
