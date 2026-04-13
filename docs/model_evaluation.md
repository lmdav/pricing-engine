# Model Evaluation

_Generated: `2026-04-13T23:17:38+00:00`_  
_Model trained: `2026-04-13T23:17:09.880440+00:00`_

> Regenerate with `python -m scripts.benchmark`. This file is checked in so reviewers can see the numbers without running the code.

## Headline

- **Holdout RMSE**: $36.49 (7.97% of mean rate)
- **Holdout MAPE**: 4.56%
- **Scenario checks**: 5/5 passed
- **Monotonicity checks**: 5/5 passed

---

## 1. Holdout evaluation

Holdout data is a fresh synthetic history generated with seed `1337` — distinct from the training seed (`42`). Per-property noise realizations and tier assignments are new instances the model has never seen. Structural signals (seasonality, DOW profiles, event calendars) are unchanged, so this tests generalization to new instances of the same distribution. Distribution-shift evaluation requires real OTA data and is scoped in the roadmap.

| Metric | Training (val split) | Holdout |
|---|---:|---:|
| N samples | 35,511 | 177,552 |
| RMSE | $16.54 | $36.49 |
| RMSE % of mean | 3.59% | 7.97% |
| MAPE | 3.15% | 4.56% |

Error distribution on holdout:

- Median absolute error: **$9.70**
- p90 absolute error: **$39.53**
- Max absolute error: **$1528.62**

## 2. Scenario sanity checks

Five hand-picked comparisons where the directionally-correct move is obvious to a domain expert. Each scenario is run through the real in-process pipeline (Coordinator → 3 agents → feature builder → model), so lead-time effects flow through the provider the same way they would in production.

| Scenario | A | B | A rate | B rate | Δ | Result |
|---|---|---|---:|---:|---:|:---:|
| Weekend vs weekday | Sat 2026-07-18 | Tue 2026-07-14 | $651.27 | $604.43 | $+46.84 (+7.7%) | **PASS** |
| Event vs no event | SXSW 2027-03-13 | 2027-04-10 | $560.04 | $268.37 | $+291.67 (+108.7%) | **PASS** |
| High season vs low season (ski market) | 2026-12-26 | 2026-05-09 | $2610.52 | $837.89 | $+1772.63 (+211.6%) | **PASS** |
| Luxury vs budget | Luxury ★4.8, base $650 | Budget ★2.9, base $140 | $767.36 | $350.68 | $+416.68 (+118.8%) | **PASS** |
| Short lead time vs long | 1 day before | 30 days before | $625.64 | $560.04 | $+65.60 (+11.7%) | **PASS** |

### Scenario context

- **Weekend vs weekday** — Same luxury property in Charleston, same week; only day-of-week differs.
- **Event vs no event** — Austin Saturday during SXSW vs a clean Saturday a month later. The 2027 dates deliberately exercise the recurring-event resolver — no hardcoded ISO dates for SXSW exist in the repo.
- **High season vs low season (ski market)** — Aspen Christmas week vs May shoulder.
- **Luxury vs budget** — Same Charleston Saturday night, two different operators.
- **Short lead time vs long** — Austin SXSW 2027-03-13 — 1 day vs 30 days out. Tight-market last-minute markup.

## 3. Monotonicity checks

Directional relationships the model must have learned from the training data. Each is a minimal A/B that isolates a single variable so "pass" is unambiguous. The ski-market check (winter > summer for Aspen) is deliberate: if the model had memorized "summer = high" it would fail here.

| Check | A rate | B rate | Result |
|---|---:|---:|:---:|
| Saturday > Tuesday | $505.36 | $460.68 | **PASS** |
| Event > no event | $560.04 | $268.37 | **PASS** |
| 3-day lead > 30-day lead | $598.15 | $560.04 | **PASS** |
| Summer > winter (leisure market) | $505.36 | $246.70 | **PASS** |
| Winter > summer (ski market) | $2610.52 | $837.89 | **PASS** |

### Check context

- **Saturday > Tuesday** — Charleston leisure market, same week, no event, 30 days out.
- **Event > no event** — Austin Saturday SXSW vs a non-event Saturday a month later.
- **3-day lead > 30-day lead** — Austin SXSW — tight-market last-minute markup via provider lead_time_factor.
- **Summer > winter (leisure market)** — Charleston July vs January — classic leisure seasonality.
- **Winter > summer (ski market)** — Aspen December vs May — inverted seasonality; signals the model isn't just memorizing 'summer = high'.

## 4. Interpretation

When holdout RMSE tracks training RMSE, the model is not overfitting — it generalizes to unseen instances at roughly the accuracy validation predicts. The directional checks confirm that the model has internalized the core revenue-management signals (day-of-week, event, seasonality, tier via star-rating+base-rate, lead-time-via-market-quotes) rather than memorizing surface patterns.

### Known limitations

- **`yoy_trend` is constant 1.0 in synthetic history.** A live provider would compute this from a rolling lookback and the feature would gain signal.
- **Synthetic ground truth.** The supervised label is the property's *own* per-night rate from the generator — which incorporates tier, event, seasonality, compression, and lead-time effects by construction. It is *not* an observed booking outcome. Real-world validation requires A/B rate testing against booking conversion, which is roadmapped.
- **Lead-time is trained via data augmentation** (each training row emitted at `days_until_checkin` ∈ {0, 7, 30} with market aggregates and label scaled by the same per-property `lead_time_factor`). A production deployment on real data would instead observe genuine booking-window rate traces from an OTA feed or warehouse.
