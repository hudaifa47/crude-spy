"""
crude_oil_intel/processing/nlp_processor.py
============================================
Sentiment analysis pipeline for crude oil / geopolitical headlines.

Strategy (two-stage with fallback):
  1. Attempt FinBERT inference (best accuracy for financial text).
  2. If FinBERT unavailable (GPU/memory constrained env), fall back to VADER.
  3. Composite score = 0.7 * finbert + 0.3 * vader (when both available).
  4. Fear index derived from negative sentiment magnitude and keyword boosting.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Geopolitical / supply-disruption keyword booster
# ---------------------------------------------------------------------------

_FEAR_BOOSTERS: dict[str, float] = {
    # Supply disruption events → raise fear
    "hurricane":      0.30, "cyclone":       0.25, "storm":         0.15,
    "pipeline":       0.10, "sabotage":      0.35, "attack":        0.30,
    "sanction":       0.25, "embargo":       0.30, "cut production": 0.20,
    "opec cut":       0.20, "output cut":    0.20, "supply shock":   0.40,
    "war":            0.35, "conflict":      0.25, "iran":           0.15,
    "blockade":       0.30, "explosion":     0.35, "shutdown":       0.20,
    "drawdown":       0.10, "deficit":       0.10,
    # Supply glut / calming → reduce fear
    "surplus":       -0.15, "build":        -0.10, "increase supply": -0.15,
    "ceasefire":     -0.20, "deal":         -0.10, "agreement":     -0.10,
    "record production": -0.20,
}

_STOP_WORDS = frozenset({"a", "an", "the", "and", "or", "but", "in", "on",
                          "at", "to", "for", "of", "with", "by", "from"})


@dataclass
class SentimentResult:
    """Output contract for the NLP processor."""
    headline: str

    # Raw model scores (None if model unavailable)
    finbert_score: Optional[float]      # −1 (very bearish) … +1 (very bullish)
    finbert_label: Optional[str]        # 'positive' | 'negative' | 'neutral'
    vader_compound: Optional[float]     # −1 … +1

    # Derived
    composite_score: float              # weighted blend
    fear_index: float                   # 0.0 (calm) … 1.0 (extreme fear)
    alert_level: str                    # 'NONE' | 'WATCH' | 'WARNING' | 'CRITICAL'
    keyword_boost: float                # additive fear boost from domain keywords
    tags: list[str]                     # matched geopolitical tags


# ---------------------------------------------------------------------------
# Lazy model loading helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_finbert():
    """
    Load ProsusAI/finbert once and cache.  Returns (tokenizer, model, pipeline)
    or (None, None, None) if transformers is not installed / GPU OOM.
    """
    try:
        from transformers import pipeline as hf_pipeline
        logger.info("Loading FinBERT — this may take ~30s on first run...")
        pipe = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            top_k=None,               # return all class probabilities
            device=-1,                # CPU (-1); set to 0 for CUDA GPU
            truncation=True,
            max_length=512,
        )
        logger.info("FinBERT loaded successfully.")
        return pipe
    except Exception as exc:  # noqa: BLE001
        logger.warning("FinBERT unavailable (%s). Falling back to VADER.", exc)
        return None


@lru_cache(maxsize=1)
def _load_vader():
    """Load VADER SentimentIntensityAnalyzer."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except ImportError:
        logger.error("vaderSentiment not installed. Run: pip install vaderSentiment")
        return None


# ---------------------------------------------------------------------------
# Core NLP functions
# ---------------------------------------------------------------------------

def _finbert_score(text: str) -> tuple[Optional[float], Optional[str]]:
    """
    Run FinBERT and return (score, label).
    Score is mapped: positive=+prob, negative=−prob, neutral=0.
    """
    pipe = _load_finbert()
    if pipe is None:
        return None, None
    try:
        results = pipe(text[:512])          # truncate at token limit
        # results: [[{'label': 'positive', 'score': 0.9}, ...]]
        scores = {r["label"]: r["score"] for r in results[0]}
        pos  = scores.get("positive", 0.0)
        neg  = scores.get("negative", 0.0)
        # neu  = scores.get("neutral", 0.0)  # not used in blend
        sentiment_score = pos - neg         # range −1 … +1
        dominant_label  = max(scores, key=scores.__getitem__)
        return round(sentiment_score, 4), dominant_label
    except Exception as exc:  # noqa: BLE001
        logger.warning("FinBERT inference error: %s", exc)
        return None, None


def _vader_score(text: str) -> Optional[float]:
    """Return VADER compound score (−1 … +1)."""
    analyser = _load_vader()
    if analyser is None:
        return None
    scores = analyser.polarity_scores(text)
    return round(scores["compound"], 4)


def _keyword_fear_boost(text: str) -> tuple[float, list[str]]:
    """
    Scan headline for supply-disruption keywords and compute an additive
    fear boost in the range [−0.5, +0.5].
    Also returns matched tags for the geopolitical_events table.
    """
    lower = text.lower()
    boost  = 0.0
    tags: list[str] = []
    for phrase, weight in _FEAR_BOOSTERS.items():
        if phrase in lower:
            boost += weight
            tags.append(phrase.upper().replace(" ", "_"))
    # Clip
    boost = max(-0.5, min(0.5, boost))
    return round(boost, 4), list(set(tags))


def _compute_fear_index(composite: float, keyword_boost: float) -> float:
    """
    Map composite sentiment + keyword boost to a [0, 1] fear index.
    Bearish sentiment (negative composite) + high keyword boost = high fear.
    """
    # Sentiment contribution: bearish → fear, bullish → calm
    sentiment_fear = (-composite + 1.0) / 2.0          # maps −1→1.0, +1→0.0

    # Keyword contribution: positive boost (disruption words) → fear
    kw_fear = (keyword_boost + 0.5) / 1.0              # maps −0.5→0.0, +0.5→1.0

    fear = 0.65 * sentiment_fear + 0.35 * kw_fear
    return round(max(0.0, min(1.0, fear)), 4)


def _alert_level(fear_index: float) -> str:
    if fear_index >= 0.80:
        return "CRITICAL"
    if fear_index >= 0.60:
        return "WARNING"
    if fear_index >= 0.40:
        return "WATCH"
    return "NONE"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyse_headline(headline: str) -> SentimentResult:
    """
    Main entry-point.  Takes a raw news headline string and returns a
    fully-populated SentimentResult.

    Usage:
        result = analyse_headline("OPEC+ agrees surprise 1mb/d output cut")
        print(result.fear_index)          # e.g. 0.73
        print(result.alert_level)         # 'WARNING'
        print(result.composite_score)     # e.g. -0.45
    """
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("headline must be a non-empty string")

    # --- Run models ---
    fb_score, fb_label = _finbert_score(headline)
    vd_score           = _vader_score(headline)
    kw_boost, tags     = _keyword_fear_boost(headline)

    # --- Composite score ---
    if fb_score is not None and vd_score is not None:
        composite = round(0.70 * fb_score + 0.30 * vd_score, 4)
    elif fb_score is not None:
        composite = fb_score
    elif vd_score is not None:
        composite = vd_score
    else:
        # Both models failed — neutral default
        composite = 0.0
        logger.error("Both NLP models unavailable for headline: %s", headline[:80])

    fear_idx    = _compute_fear_index(composite, kw_boost)
    alert_lvl   = _alert_level(fear_idx)

    return SentimentResult(
        headline        = headline,
        finbert_score   = fb_score,
        finbert_label   = fb_label,
        vader_compound  = vd_score,
        composite_score = composite,
        keyword_boost   = kw_boost,
        fear_index      = fear_idx,
        alert_level     = alert_lvl,
        tags            = tags,
    )


def batch_analyse(headlines: list[str]) -> list[SentimentResult]:
    """
    Process a list of headlines.  Skips blanks and logs errors without
    crashing the pipeline.
    """
    results = []
    for h in headlines:
        if not h or not h.strip():
            continue
        try:
            results.append(analyse_headline(h))
        except Exception as exc:  # noqa: BLE001
            logger.error("NLP error on headline '%s': %s", h[:60], exc)
    return results


def compute_aggregate_fear(results: list[SentimentResult]) -> float:
    """
    Aggregate fear index across a batch — exponentially weights recent
    high-fear signals (useful for dashboard 'Geopolitical Fear Index' widget).
    """
    if not results:
        return 0.0
    # Weighted average: higher-fear items get exponentially more weight
    total_weight = 0.0
    weighted_sum = 0.0
    for r in results:
        w = math.exp(r.fear_index * 3)   # e^(3f): fear=0→1.0, fear=1→20.1
        weighted_sum += r.fear_index * w
        total_weight += w
    return round(weighted_sum / total_weight, 4) if total_weight else 0.0


# ---------------------------------------------------------------------------
# Satellite volume formula (placeholder)
# ---------------------------------------------------------------------------

import math  # noqa: E402

def estimate_tank_volume(
    diameter_m: float,
    shadow_length_m: float,
    sun_elevation_deg: float,
) -> Optional[float]:
    """
    Estimate crude oil tank volume from satellite-derived shadow geometry.

    Formula:  V = π · (d/2)² · (s · tan(θ))
    where:
        d  = tank diameter in metres
        s  = shadow length in metres (Sentinel-2 derived)
        θ  = sun elevation angle in degrees at time of acquisition

    Returns volume in barrels (1 m³ = 6.2898 BBL), or None if inputs invalid.

    IMPORTANT: This is a simplified model.  Real implementations require:
      - Accurate shadow detection with subpixel precision
      - Atmospheric correction of sun angle
      - Tank geometry pre-classification (fixed vs floating roof)
      - Parallax correction for satellite off-nadir angle

    Reference: Anthropic-style stub — hook into your computer-vision pipeline
    that processes Sentinel-2 B04/B03/B02 bands at 10m GSD.
    """
    if any(v is None or v <= 0 for v in [diameter_m, shadow_length_m, sun_elevation_deg]):
        logger.warning("estimate_tank_volume: invalid inputs — returning None")
        return None
    if sun_elevation_deg >= 90 or sun_elevation_deg <= 0:
        logger.warning("estimate_tank_volume: sun elevation out of range")
        return None

    radius_m    = diameter_m / 2.0
    theta_rad   = math.radians(sun_elevation_deg)
    # Estimated oil level height from shadow trigonometry
    oil_height_m = shadow_length_m * math.tan(theta_rad)
    volume_m3    = math.pi * (radius_m ** 2) * oil_height_m
    volume_bbl   = volume_m3 * 6.2898          # SI → barrels

    logger.debug(
        "Tank vol estimate: d=%.1fm, s=%.1fm, θ=%.1f° → h=%.2fm → %.0f BBL",
        diameter_m, shadow_length_m, sun_elevation_deg, oil_height_m, volume_bbl
    )
    return round(volume_bbl, 2)
