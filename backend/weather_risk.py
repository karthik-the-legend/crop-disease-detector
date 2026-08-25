# ================================================================
# backend\weather_risk.py
# Phase 6 (Advanced Agriculture) — Section 26/72: weather-risk extension
#
# Section 26 explicitly says: "Do not add live weather dependency unless
# necessary for the current implementation. If implemented, keep it
# modular and fail safely if unavailable." There is no weather API
# wired into this project, and adding one is out of scope for what this
# module needs to prove useful -- so this takes weather readings as
# plain arguments the CALLER supplies (from wherever they get them),
# and fails safely (an explicit "insufficient_data" status, not a
# guess) when they're not given.
#
# What this predicts: a coarse, general risk band for foliar fungal and
# bacterial disease *spread*, not a disease-specific epidemiological
# model. Precise thresholds (e.g. "late blight needs exactly 90%
# humidity for 48 hours") vary by pathogen and aren't something this
# pipeline has verified sourcing for -- claiming that precision would
# violate Section 77 ("do not claim features without validation").
# Instead this encodes one well-established, general fact: most foliar
# fungal and bacterial pathogens spread fastest in warm, humid
# conditions with extended leaf wetness (rain or high humidity), and
# are comparatively suppressed by dry conditions. That's the extent of
# what's claimed here.
# ================================================================
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class RiskLevel(str, Enum):
    LOW              = "low"
    MODERATE         = "moderate"
    HIGH             = "high"
    NOT_APPLICABLE   = "not_applicable"    # e.g. viral diseases -- vector-borne, not weather-driven
    INSUFFICIENT_DATA = "insufficient_data" # no weather reading supplied


@dataclass
class WeatherRiskResult:
    risk   : RiskLevel
    reason : str


# Keyword-based pathogen-type categorization from the class name itself
# (e.g. "Tomato___Late_blight" -> contains "blight" -> fungal/oomycete).
# This is a coarse heuristic, not a verified taxonomy lookup -- documented
# as such rather than presented as authoritative.
_FUNGAL_OOMYCETE_KEYWORDS = ["blight", "mildew", "rust", "rot", "scab", "spot", "mold", "leaf_mold", "esca", "haunglongbing"]
_BACTERIAL_KEYWORDS       = ["bacterial"]
_VIRAL_KEYWORDS           = ["virus", "curl_virus", "mosaic"]


def _categorize(disease_name: str) -> str:
    lowered = disease_name.lower()
    if any(k in lowered for k in _VIRAL_KEYWORDS):
        return "viral"
    if any(k in lowered for k in _BACTERIAL_KEYWORDS):
        return "bacterial"
    if any(k in lowered for k in _FUNGAL_OOMYCETE_KEYWORDS):
        return "fungal_oomycete"
    return "unknown"


def assess_weather_risk(
    disease_name       : str,
    temperature_c      : Optional[float] = None,
    humidity_pct       : Optional[float] = None,
    recent_rainfall_mm : Optional[float] = None,
) -> WeatherRiskResult:
    """
    Estimate a coarse spread-risk band from caller-supplied weather
    readings. Never calls a live weather service -- if temperature_c or
    humidity_pct is missing, returns INSUFFICIENT_DATA rather than
    guessing (Section 81's core principle, applied here too).
    """
    if "healthy" in disease_name.lower():
        return WeatherRiskResult(RiskLevel.NOT_APPLICABLE, "Plant is healthy; no disease to assess spread risk for.")

    category = _categorize(disease_name)
    if category == "viral":
        return WeatherRiskResult(
            RiskLevel.NOT_APPLICABLE,
            "This is a virus, typically spread by insect vectors (e.g. whitefly, aphids) rather than "
            "directly by weather conditions. Vector management is the primary control measure."
        )

    if temperature_c is None or humidity_pct is None:
        return WeatherRiskResult(
            RiskLevel.INSUFFICIENT_DATA,
            "Temperature and humidity readings are required to estimate spread risk; none were supplied."
        )

    if category == "unknown":
        return WeatherRiskResult(
            RiskLevel.NOT_APPLICABLE,
            "This disease's pathogen type could not be determined from its name; no general risk rule applies."
        )

    wet_conditions = humidity_pct >= 85 or (recent_rainfall_mm or 0) > 5
    warm_range     = 15 <= temperature_c <= 30

    if wet_conditions and warm_range:
        risk = RiskLevel.HIGH
    elif humidity_pct >= 70 or warm_range:
        risk = RiskLevel.MODERATE
    else:
        risk = RiskLevel.LOW

    return WeatherRiskResult(
        risk,
        f"Based on general conditions favoring {category.replace('_', '/')} pathogen spread "
        f"(warm, humid, prolonged leaf wetness) — not a disease-specific epidemiological model."
    )
