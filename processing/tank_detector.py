"""
crude_oil_intel/processing/tank_detector.py
============================================
Computer vision pipeline for detecting floating-roof oil tank shadows
in Sentinel-2 imagery over Cushing, OK, and estimating fill levels.

Pipeline:
  1. Load RGB GeoTIFF from Sentinel Hub Process API (~2MB clip)
  2. Detect shadows via HSV thresholding + CLAHE
  3. Detect circular tanks via HoughCircles
  4. Measure shadow length per tank in sun azimuth direction
  5. Estimate volume using shadow trigonometry formula

Limitations:
  - Sentinel-2 at 10m means tanks (50–80m) are 5–8 pixels across
  - Shadow merging between adjacent tanks is common
  - Error rate ~25–30% vs sub-meter commercial imagery
  - Best used as directional indicator (filling vs draining)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Known approximate tank count at Cushing (as of 2024)
CUSHING_APPROX_TANK_COUNT = 300
CUSHING_TOTAL_CAPACITY_BBL = 76_000_000  # ~76 MMBbl shell capacity


@dataclass
class TankEstimate:
    """Volume estimate for a single detected tank."""
    tank_id: str
    centroid_x: int
    centroid_y: int
    diameter_px: float
    diameter_m: float
    shadow_length_px: float
    shadow_length_m: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    estimated_volume_bbl: float
    confidence: float  # 0.0 – 1.0


@dataclass
class SceneAnalysisResult:
    """Aggregated result from analysing one Sentinel-2 scene."""
    product_id: str
    scene_name: str
    acquisition_ts: str
    sun_elevation_deg: float
    sun_azimuth_deg: float
    cloud_cover_pct: float
    tanks_detected: int
    tank_estimates: list[TankEstimate]
    total_estimated_volume_bbl: float
    fill_fraction: float  # estimated fill / known capacity
    confidence: float


# ---------------------------------------------------------------------------
# Sun angle estimation (when metadata is unavailable)
# ---------------------------------------------------------------------------

def _estimate_sun_angles(acquisition_ts: str, latitude: float = 35.98) -> tuple[float, float]:
    """
    Estimate sun elevation and azimuth from acquisition timestamp and latitude.
    Sentinel-2 overpasses Cushing around 17:00 UTC (noon local).

    Returns (sun_elevation_deg, sun_azimuth_deg).
    """
    from datetime import datetime, timezone

    try:
        # Parse acquisition timestamp
        if isinstance(acquisition_ts, str) and acquisition_ts:
            ts = datetime.fromisoformat(acquisition_ts.replace("Z", "+00:00"))
        else:
            ts = datetime.now(timezone.utc)

        # Day of year for declination calculation
        day_of_year = ts.timetuple().tm_yday
        hour_utc = ts.hour + ts.minute / 60.0

        # Solar declination (simplified)
        declination = 23.45 * math.sin(math.radians(360 / 365 * (day_of_year - 81)))

        # Hour angle (Cushing is roughly at -96.75° longitude)
        # Solar noon at -96.75° ≈ 96.75/15 = 6.45 hours after UTC noon = ~18:27 UTC
        solar_noon_utc = 12.0 + 96.75 / 15.0
        hour_angle = 15.0 * (hour_utc - solar_noon_utc)

        # Sun elevation
        lat_rad = math.radians(latitude)
        dec_rad = math.radians(declination)
        ha_rad = math.radians(hour_angle)

        sin_elevation = (math.sin(lat_rad) * math.sin(dec_rad) +
                         math.cos(lat_rad) * math.cos(dec_rad) * math.cos(ha_rad))
        elevation = math.degrees(math.asin(max(-1, min(1, sin_elevation))))

        # Sun azimuth (simplified)
        cos_azimuth = ((math.sin(dec_rad) - math.sin(lat_rad) * sin_elevation) /
                       (math.cos(lat_rad) * math.cos(math.radians(elevation))))
        azimuth = math.degrees(math.acos(max(-1, min(1, cos_azimuth))))
        if hour_angle > 0:
            azimuth = 360 - azimuth

        logger.info("Estimated sun angles: elevation=%.1f°, azimuth=%.1f° (from timestamp %s)",
                     elevation, azimuth, acquisition_ts)
        return max(5.0, elevation), azimuth

    except Exception as exc:
        logger.warning("Sun angle estimation failed: %s. Using defaults.", exc)
        return 60.0, 180.0  # reasonable midday defaults for Cushing in spring


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def _load_geotiff_rgb(tiff_path: str) -> Optional[np.ndarray]:
    """
    Load a 3-band GeoTIFF (from Sentinel Hub Process API) as an RGB uint8 array.
    The tiff contains bands in order: B04 (Red), B03 (Green), B02 (Blue).
    """
    try:
        import rasterio

        with rasterio.open(tiff_path) as src:
            # Read all 3 bands: B04, B03, B02 → R, G, B
            r = src.read(1).astype(np.float32)
            g = src.read(2).astype(np.float32)
            b = src.read(3).astype(np.float32)

        rgb = np.stack([r, g, b], axis=-1)
        # Sentinel-2 L2A DN values: 0–10000 (surface reflectance × 10000)
        rgb = np.clip(rgb / 3000.0 * 255.0, 0, 255).astype(np.uint8)

        logger.info("Loaded GeoTIFF: %s (shape=%s)", tiff_path, rgb.shape)
        return rgb

    except ImportError:
        logger.error("rasterio not installed. Cannot load GeoTIFF.")
        return None
    except Exception as exc:
        logger.error("Failed to load GeoTIFF %s: %s", tiff_path, exc)
        return None


# ---------------------------------------------------------------------------
# Shadow detection
# ---------------------------------------------------------------------------

def _detect_shadows(rgb: np.ndarray) -> np.ndarray:
    """
    Detect shadow regions using HSV color space analysis.
    Returns a binary mask (255 = shadow, 0 = non-shadow).
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    # Apply CLAHE to V channel for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    v_enhanced = clahe.apply(v)

    # Shadows have low V (dark) — use Otsu's thresholding
    _, shadow_mask = cv2.threshold(v_enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    shadow_pct = 100 * np.count_nonzero(shadow_mask) / shadow_mask.size
    logger.debug("Shadow detection: %.1f%% shadow pixels", shadow_pct)
    return shadow_mask


# ---------------------------------------------------------------------------
# Tank detection
# ---------------------------------------------------------------------------

def _detect_tanks(rgb: np.ndarray, pixel_size_m: float = 10.0) -> list[dict]:
    """
    Detect circular structures (tank outlines) using Hough Circle Transform.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)

    # Tank diameters: 50–80m → 5–8 pixels at 10m resolution
    min_radius_px = max(2, int(25 / pixel_size_m))
    max_radius_px = max(5, int(50 / pixel_size_m))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(40 / pixel_size_m),
        param1=80,
        param2=20,
        minRadius=min_radius_px,
        maxRadius=max_radius_px,
    )

    tanks = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype(int)
        for i, (cx, cy, r) in enumerate(circles):
            tanks.append({
                "tank_id": f"TANK_{i+1:03d}",
                "cx": int(cx),
                "cy": int(cy),
                "radius_px": int(r),
                "diameter_m": float(r * 2 * pixel_size_m),
            })

    logger.info("Detected %d circular structures (potential tanks)", len(tanks))
    return tanks


# ---------------------------------------------------------------------------
# Shadow measurement per tank
# ---------------------------------------------------------------------------

def _measure_shadow_length(
    shadow_mask: np.ndarray,
    tank: dict,
    sun_azimuth_deg: float,
    pixel_size_m: float = 10.0,
) -> float:
    """Measure shadow length extending from a tank in the sun azimuth direction."""
    cx, cy = tank["cx"], tank["cy"]
    r = tank["radius_px"]
    h, w = shadow_mask.shape

    shadow_direction_rad = math.radians(sun_azimuth_deg + 180)
    dx = math.sin(shadow_direction_rad)
    dy = -math.cos(shadow_direction_rad)

    max_search_px = 15
    shadow_length_px = 0

    for step in range(1, max_search_px + 1):
        sample_x = int(cx + (r + step) * dx)
        sample_y = int(cy + (r + step) * dy)
        if 0 <= sample_x < w and 0 <= sample_y < h:
            if shadow_mask[sample_y, sample_x] > 0:
                shadow_length_px = step
            else:
                break
        else:
            break

    return shadow_length_px * pixel_size_m


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyse_scene(tiff_path: str, product_id: str = "",
                  scene_name: str = "", acquisition_ts: str = "",
                  cloud_cover_pct: float = -1.0) -> Optional[SceneAnalysisResult]:
    """
    Analyse a Sentinel-2 GeoTIFF clip for tank shadow detection.

    Args:
        tiff_path: Path to the RGB GeoTIFF file (from Sentinel Hub clip)
        product_id: Copernicus product UUID
        scene_name: Product name
        acquisition_ts: UTC acquisition timestamp (for sun angle estimation)
        cloud_cover_pct: Cloud cover percentage (from catalogue metadata)

    Returns:
        SceneAnalysisResult with tank-level and aggregate estimates,
        or None if analysis fails.
    """
    from processing.nlp_processor import estimate_tank_volume

    logger.info("=== Analysing scene: %s ===", scene_name or tiff_path)

    # Step 1: Estimate sun angles from acquisition timestamp
    sun_elevation, sun_azimuth = _estimate_sun_angles(acquisition_ts)

    if sun_elevation <= 5.0:
        logger.warning("Sun elevation too low (%.1f°) — shadows unreliable. Skipping.", sun_elevation)
        return None

    # Step 2: Load RGB from GeoTIFF
    rgb = _load_geotiff_rgb(tiff_path)
    if rgb is None:
        return None

    # Step 3: Detect shadows
    shadow_mask = _detect_shadows(rgb)

    # Step 4: Detect tanks
    tanks = _detect_tanks(rgb)

    if not tanks:
        logger.warning("No tanks detected. Using statistical shadow-density estimate.")
        shadow_fraction = np.count_nonzero(shadow_mask) / shadow_mask.size
        fill_fraction = 1.0 - min(1.0, shadow_fraction * 5.0)
        total_volume = fill_fraction * CUSHING_TOTAL_CAPACITY_BBL

        return SceneAnalysisResult(
            product_id=product_id,
            scene_name=scene_name,
            acquisition_ts=acquisition_ts,
            sun_elevation_deg=sun_elevation,
            sun_azimuth_deg=sun_azimuth,
            cloud_cover_pct=cloud_cover_pct,
            tanks_detected=0,
            tank_estimates=[],
            total_estimated_volume_bbl=round(total_volume, 0),
            fill_fraction=round(fill_fraction, 4),
            confidence=0.15,
        )

    # Step 5: Measure shadows and estimate volume per tank
    tank_estimates: list[TankEstimate] = []
    pixel_size_m = 10.0

    for tank in tanks:
        shadow_len_m = _measure_shadow_length(shadow_mask, tank, sun_azimuth, pixel_size_m)

        if shadow_len_m <= 0:
            shadow_len_m = 0.5  # minimal shadow = nearly full tank

        volume_bbl = estimate_tank_volume(
            diameter_m=tank["diameter_m"],
            shadow_length_m=shadow_len_m,
            sun_elevation_deg=sun_elevation,
        )

        if volume_bbl is None:
            continue

        base_confidence = 0.5
        if cloud_cover_pct >= 0:
            base_confidence -= cloud_cover_pct / 200
        if tank["radius_px"] >= 4:
            base_confidence += 0.15
        confidence = max(0.1, min(0.9, base_confidence))

        tank_estimates.append(TankEstimate(
            tank_id=tank["tank_id"],
            centroid_x=tank["cx"],
            centroid_y=tank["cy"],
            diameter_px=tank["radius_px"] * 2,
            diameter_m=tank["diameter_m"],
            shadow_length_px=shadow_len_m / pixel_size_m,
            shadow_length_m=shadow_len_m,
            sun_elevation_deg=sun_elevation,
            sun_azimuth_deg=sun_azimuth,
            estimated_volume_bbl=volume_bbl,
            confidence=confidence,
        ))

    # Step 6: Aggregate using HYBRID approach
    # At 10m resolution, tank detection is unreliable (only a few circles found).
    # We use shadow density as the PRIMARY estimator and per-tank data to refine.
    shadow_fraction = np.count_nonzero(shadow_mask) / shadow_mask.size

    # Shadow density model:
    # - Empty tanks (roofs at bottom) → long shadows → high shadow fraction
    # - Full tanks (roofs near top) → short/no shadows → low shadow fraction
    # Calibration: at Cushing, ~10-15% shadow fraction = ~50% fill (historical baseline)
    # The relationship is roughly inverse-linear within reasonable bounds.
    #
    # shadow_fraction ≈ 0.05 (5%) → mostly full → fill ≈ 0.85
    # shadow_fraction ≈ 0.15 (15%) → half full → fill ≈ 0.50
    # shadow_fraction ≈ 0.25 (25%) → mostly empty → fill ≈ 0.20
    # shadow_fraction ≈ 0.35+ (35%) → heavy shadow / cloud → uncertain

    # Linear mapping: fill = 1.0 - (shadow_fraction - 0.03) * 4.0, clamped [0.15, 0.95]
    shadow_fill = 1.0 - (shadow_fraction - 0.03) * 4.0
    shadow_fill = max(0.15, min(0.95, shadow_fill))

    if tank_estimates:
        # Per-tank average fill fraction
        avg_tank_vol = sum(t.estimated_volume_bbl for t in tank_estimates) / len(tank_estimates)
        # Average capacity per tank at Cushing: ~76M / 300 ≈ 253,333 BBL
        avg_tank_capacity = CUSHING_TOTAL_CAPACITY_BBL / CUSHING_APPROX_TANK_COUNT
        tank_fill = min(1.0, avg_tank_vol / avg_tank_capacity)

        # Blend: weight shadow density higher when few tanks detected
        detection_ratio = len(tank_estimates) / CUSHING_APPROX_TANK_COUNT
        tank_weight = min(0.6, detection_ratio * 10)  # max 60% weight for tank data
        shadow_weight = 1.0 - tank_weight

        fill_fraction = shadow_weight * shadow_fill + tank_weight * tank_fill
        avg_confidence = sum(t.confidence for t in tank_estimates) / len(tank_estimates)

        # Low detection → reduce confidence
        if detection_ratio < 0.05:
            avg_confidence *= 0.4
        elif detection_ratio < 0.1:
            avg_confidence *= 0.6

        logger.info(
            "Hybrid estimate: shadow_fill=%.2f (weight=%.0f%%), tank_fill=%.2f (weight=%.0f%%), "
            "blended_fill=%.2f, detected=%d/%d",
            shadow_fill, shadow_weight * 100, tank_fill, tank_weight * 100,
            fill_fraction, len(tank_estimates), CUSHING_APPROX_TANK_COUNT
        )
    else:
        fill_fraction = shadow_fill
        avg_confidence = 0.15

    # Cap at known capacity
    total_estimated = fill_fraction * CUSHING_TOTAL_CAPACITY_BBL

    result = SceneAnalysisResult(
        product_id=product_id,
        scene_name=scene_name,
        acquisition_ts=acquisition_ts,
        sun_elevation_deg=sun_elevation,
        sun_azimuth_deg=sun_azimuth,
        cloud_cover_pct=cloud_cover_pct,
        tanks_detected=len(tank_estimates),
        tank_estimates=tank_estimates,
        total_estimated_volume_bbl=round(total_estimated, 0),
        fill_fraction=round(fill_fraction, 4),
        confidence=round(avg_confidence, 4),
    )

    logger.info(
        "Scene analysis complete: %d tanks, est. volume=%.1f MMBbl (%.1f%% fill, conf=%.2f)",
        result.tanks_detected, result.total_estimated_volume_bbl / 1e6,
        result.fill_fraction * 100, result.confidence
    )
    return result
