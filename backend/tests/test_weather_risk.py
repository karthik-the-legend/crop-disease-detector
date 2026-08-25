# ================================================================
# backend\tests\test_weather_risk.py
# Phase 6 (Advanced Agriculture) — Section 26/72 weather-risk tests.
# Run: pytest backend/tests/test_weather_risk.py -v
# ================================================================
from backend.weather_risk import assess_weather_risk, RiskLevel


def test_missing_weather_data_is_insufficient_not_a_guess():
    result = assess_weather_risk("Tomato___Late_blight")
    assert result.risk == RiskLevel.INSUFFICIENT_DATA

    result2 = assess_weather_risk("Tomato___Late_blight", temperature_c=20.0)  # humidity still missing
    assert result2.risk == RiskLevel.INSUFFICIENT_DATA


def test_healthy_plant_is_not_applicable():
    result = assess_weather_risk("Tomato___healthy", temperature_c=25, humidity_pct=90)
    assert result.risk == RiskLevel.NOT_APPLICABLE


def test_viral_disease_is_not_applicable_regardless_of_weather():
    result = assess_weather_risk("Tomato__Tomato_mosaic_virus", temperature_c=25, humidity_pct=90)
    assert result.risk == RiskLevel.NOT_APPLICABLE
    assert "vector" in result.reason.lower()


def test_warm_humid_conditions_are_high_risk_for_fungal_disease():
    result = assess_weather_risk("Tomato___Late_blight", temperature_c=20, humidity_pct=90)
    assert result.risk == RiskLevel.HIGH


def test_recent_rainfall_counts_as_wet_conditions_even_at_lower_humidity():
    result = assess_weather_risk("Potato___Early_blight", temperature_c=25, humidity_pct=75, recent_rainfall_mm=10)
    assert result.risk == RiskLevel.HIGH


def test_dry_conditions_are_low_risk():
    result = assess_weather_risk("Tomato___Late_blight", temperature_c=32, humidity_pct=30)
    assert result.risk == RiskLevel.LOW


def test_bacterial_disease_uses_the_same_general_rule():
    result = assess_weather_risk("Tomato___Bacterial_spot", temperature_c=28, humidity_pct=88)
    assert result.risk == RiskLevel.HIGH


def test_never_calls_a_live_weather_service():
    # Purely a code-shape guard: assess_weather_risk must not perform network I/O.
    import inspect
    from backend import weather_risk
    source = inspect.getsource(weather_risk)
    assert "requests." not in source
    assert "urlopen" not in source
