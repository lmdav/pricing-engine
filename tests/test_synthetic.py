from datetime import date, timedelta

from data.synthetic_generator import DEFAULT_CITIES, generate_city_history, generate_full_history


def test_generator_produces_expected_columns():
    end = date(2025, 6, 1)
    start = end - timedelta(days=60)
    df = generate_city_history(DEFAULT_CITIES["charleston"], start, end)
    assert not df.empty
    for col in ("date", "property_id", "rate", "star_rating", "dow", "month", "has_event"):
        assert col in df.columns


def test_full_history_has_all_cities_and_label():
    df = generate_full_history()
    assert set(df.city.unique()) == set(DEFAULT_CITIES.keys())
    assert "realized_rate" in df.columns
    # Weekend leisure rates should exceed weekday rates in Charleston on average.
    ch = df[df.city == "charleston"]
    wknd = ch[ch.is_weekend == 1].rate.mean()
    wkdy = ch[ch.is_weekend == 0].rate.mean()
    assert wknd > wkdy
