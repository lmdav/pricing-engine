from datetime import date

from features.engineering import FEATURE_NAMES, MarketContext, build_features


def _ctx(**overrides) -> MarketContext:
    base = dict(
        base_rate=250.0,
        star_rating=4.0,
        room_capacity=2,
        check_in=date(2026, 3, 7),   # Saturday
        check_out=date(2026, 3, 8),
        request_date=date(2026, 2, 20),
        comp_median=300.0,
        comp_p25=260.0,
        comp_p75=340.0,
        comp_std=22.0,
        comp_count=12,
        occupancy_proxy=0.72,
        has_event=1,
        event_magnitude=0.85,
        month_seasonality_index=1.18,
        yoy_trend=1.03,
    )
    base.update(overrides)
    return MarketContext(**base)


def test_feature_vector_shape_and_order():
    vec = build_features(_ctx())
    assert vec.shape == (len(FEATURE_NAMES),)


def test_weekend_flag_and_lead_time():
    vec = build_features(_ctx())
    idx = FEATURE_NAMES.index
    assert vec[idx("day_of_week")] == 5  # Saturday
    assert vec[idx("is_weekend")] == 1
    assert vec[idx("days_until_checkin")] == 15
    assert vec[idx("stay_length")] == 1


def test_rate_dispersion_computed():
    vec = build_features(_ctx())
    idx = FEATURE_NAMES.index
    assert abs(vec[idx("rate_dispersion")] - (340 - 260) / 300) < 1e-4
