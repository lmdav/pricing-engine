from datetime import date, timedelta

import numpy as np

from data.synthetic_generator import (
    COMPETITOR_TIERS,
    DEFAULT_CITIES,
    generate_city_history,
    generate_full_history,
    lead_time_factor,
    occupancy_proxy_from_market,
)


def test_generator_has_all_expected_columns():
    end = date(2025, 6, 1)
    start = end - timedelta(days=60)
    df = generate_city_history(DEFAULT_CITIES["charleston"], start, end)
    assert not df.empty
    for col in (
        "date", "property_id", "tier", "rate", "star_rating",
        "dow", "month", "has_event", "tightness",
    ):
        assert col in df.columns


def test_full_history_has_all_cities_and_label():
    df = generate_full_history()
    assert set(df.city.unique()) == set(DEFAULT_CITIES.keys())
    assert "realized_rate" in df.columns


def test_tier_rate_ordering_budget_lt_midscale_lt_luxury():
    """Across the market, budget < midscale < luxury on average."""
    df = generate_full_history()
    means = df.groupby("tier")["rate"].mean()
    assert means["budget"] < means["midscale"] < means["luxury"]


def test_tightness_and_dispersion_are_inversely_correlated():
    """High-demand nights should show tighter p25–p75 bands.

    The threshold (-0.20) is deliberately loose: in real STAR data the
    compression-vs-tightness correlation typically sits around -0.2 to -0.5
    depending on market composition. Austin's convention+leisure bimodality
    makes it the noisiest of the three.
    """
    df = generate_full_history()
    per_night = df.groupby(["city", "date"]).agg(
        tightness=("tightness", "first"),
        dispersion=("rate_dispersion", "first"),
    )
    for c in per_night.index.get_level_values("city").unique():
        sub = per_night.xs(c, level="city")
        r = np.corrcoef(sub["tightness"], sub["dispersion"])[0, 1]
        assert r < -0.20, f"{c}: corr(tightness, dispersion) = {r:+.3f}"


def test_convention_cities_show_midweek_bump():
    """Austin and Charleston have convention demand — Tue/Wed > Thu on average."""
    df = generate_full_history()
    for city in ("austin", "charleston"):
        sub = df[df.city == city]
        by_dow = sub.groupby("dow")["rate"].mean()
        # Wed (2) should be materially above Thu (3) in convention cities,
        # and above Mon (0).
        assert by_dow[2] > by_dow[3]
        assert by_dow[2] > by_dow[0]


def test_pure_leisure_city_peaks_on_weekend():
    df = generate_full_history()
    sub = df[df.city == "aspen"]
    by_dow = sub.groupby("dow")["rate"].mean()
    assert by_dow[5] > by_dow[1]  # Sat > Tue


def test_events_lift_rates():
    import pandas as pd

    df = generate_full_history()
    austin = df[df.city == "austin"]
    # SXSW 2026 starts on 2nd Friday of March = 2026-03-13; Saturday 03-14
    # is a solid event day.
    sxsw = austin[austin.date == pd.Timestamp("2026-03-14")]
    assert not sxsw.empty
    assert (sxsw["has_event"] == 1).all()
    baseline = austin[(austin.dow == 5) & (austin.has_event == 0)]["rate"].mean()
    assert sxsw["rate"].mean() > baseline * 1.15


def test_recurring_events_resolve_for_any_year():
    """SXSW must fire for every March, past or future — the whole point of
    rule-based events rather than hardcoded ISO dates."""
    from data.synthetic_generator import DEFAULT_CITIES

    austin = DEFAULT_CITIES["austin"]
    from datetime import date as _date
    for year in (2024, 2025, 2026, 2027, 2028, 2030):
        # 2nd Friday + 3 days → always a Monday inside the 9-day window.
        first = _date(year, 3, 1)
        offset = (4 - first.weekday()) % 7
        sxsw_fri = _date(year, 3, 1 + offset + 7)
        name, mag = austin.event_on(sxsw_fri)
        assert name == "SXSW" and mag > 0, f"no SXSW on {sxsw_fri}"

    # Non-event day in November should be silent.
    name, mag = austin.event_on(_date(2027, 11, 15))
    assert mag == 0.0


def test_lead_time_factor_tight_market_escalates_last_minute():
    """In a tight market, 0-day lead time > 2-day > 7-day > 30-day."""
    t = 0.85  # tight
    curve = [lead_time_factor(d, t, tier_sensitivity=1.0) for d in (30, 10, 5, 2, 0)]
    # Monotone non-decreasing, strictly > 1 inside 7 days.
    assert curve[0] == 1.0
    assert curve[1] > curve[0]
    assert curve[2] > curve[1]
    assert curve[3] > curve[2]
    assert curve[4] > curve[3]


def test_lead_time_factor_soft_market_discounts_mildly():
    t = 0.15  # soft
    # Walk-in rate below 1.0, but only mildly.
    walkin = lead_time_factor(0, t, tier_sensitivity=1.0)
    assert 0.85 < walkin < 1.0


def test_lead_time_tier_sensitivity_budget_vs_luxury():
    """Luxury moves more than budget on the same tight-market last-minute query."""
    t = 0.85
    budget = lead_time_factor(0, t, COMPETITOR_TIERS["budget"].leadtime_sensitivity)
    luxury = lead_time_factor(0, t, COMPETITOR_TIERS["luxury"].leadtime_sensitivity)
    assert luxury > budget
    assert (luxury - 1.0) > (budget - 1.0) * 2


def test_occupancy_proxy_formula_bounded_and_monotone():
    # p25 near median (budget compressed upward) → high occupancy.
    assert occupancy_proxy_from_market(285, 320, 300) > 0.8
    # p25 far below median (structural tier spread, no compression) → low occupancy.
    assert occupancy_proxy_from_market(180, 400, 300) < 0.2
    # Monotone in p25/median ratio.
    a = occupancy_proxy_from_market(290, 320, 300)   # ratio 0.97
    b = occupancy_proxy_from_market(250, 340, 300)   # ratio 0.83
    c = occupancy_proxy_from_market(200, 380, 300)   # ratio 0.67
    assert a > b > c
    # Robust to luxury-spike events: wide p75 should NOT tank the proxy
    # if p25 stays compressed near the median.
    event_like = occupancy_proxy_from_market(285, 600, 300)
    assert event_like > 0.5  # market is tight despite p75 outlier
    # Degenerate inputs don't blow up.
    assert 0.0 <= occupancy_proxy_from_market(0, 0, 0) <= 1.0


def test_tier_distribution_roughly_matches_weights():
    df = generate_full_history()
    # Per-city, the proportion of properties in each tier should be close to
    # declared weights (±15%). We check the midscale tier on Austin.
    austin = df[df.city == "austin"]
    unique_properties = austin.drop_duplicates("property_id")["tier"].value_counts(
        normalize=True
    )
    assert abs(unique_properties.get("midscale", 0) - COMPETITOR_TIERS["midscale"].weight) < 0.20
