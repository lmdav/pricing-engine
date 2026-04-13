# Model Evaluation

_Generated: `2026-04-13T22:48:29+00:00`_  
_Model trained: `2026-04-13T22:47:16.240037+00:00`_

> Regenerate with `python -m scripts.benchmark`. This file is checked in so reviewers can see the numbers without running the code.

## Headline

- **Holdout RMSE**: $42.88 (9.60% of mean rate)
- **Holdout MAPE**: 5.15%
- **Scenario checks**: 5/5 passed
- **Monotonicity checks**: 5/5 passed

---

## 1. Holdout evaluation

Holdout data is a fresh synthetic history generated with seed `1337` — distinct from the training seed (`42`). Per-property noise realizations and tier assignments are new instances the model has never seen. Structural signals (seasonality, DOW profiles, event calendars) are unchanged, so this tests generalization to new instances of the same distribution. Distribution-shift evaluation requires real OTA data and is scoped in the roadmap.

| Metric | Training (val split) | Holdout |
|---|---:|---:|
| N samples | 35,511 | 177,552 |
| RMSE | $15.98 | $42.88 |
| RMSE % of mean | 3.56% | 9.60% |
| MAPE | 3.16% | 5.15% |

Error distribution on holdout:

- Median absolute error: **$10.00**
- p90 absolute error: **$48.72**
- Max absolute error: **$1252.72**

## 2. Scenario sanity checks

Five hand-picked comparisons where the directionally-correct move is obvious to a domain expert. Each scenario is run through the real in-process pipeline (Coordinator → 3 agents → feature builder → model), so lead-time effects flow through the provider the same way they would in production.

| Scenario | A | B | A rate | B rate | Δ | Result |
|---|---|---|---:|---:|---:|:---:|
| Weekend vs weekday | Sat 2026-07-18 | Tue 2026-07-14 | $684.07 | $629.83 | $+54.24 (+8.6%) | **PASS** |
| Event vs no event | SXSW 2026-03-07 | 2026-04-04 | $566.83 | $278.03 | $+288.80 (+103.9%) | **PASS** |
| High season vs low season (ski market) | 2026-12-26 | 2026-05-09 | $1451.88 | $834.66 | $+617.22 (+73.9%) | **PASS** |
| Luxury vs budget | Luxury ★4.8, base $650 | Budget ★2.9, base $140 | $772.37 | $343.73 | $+428.64 (+124.7%) | **PASS** |
| Short lead time vs long | 1 day before | 30 days before | $580.55 | $566.83 | $+13.72 (+2.4%) | **PASS** |

### Scenario context

- **Weekend vs weekday** — Same luxury property in Charleston, same week; only day-of-week differs.
- **Event vs no event** — Austin Saturday during SXSW vs a clean Saturday a month later.
- **High season vs low season (ski market)** — Aspen Christmas week vs May shoulder.
- **Luxury vs budget** — Same Charleston Saturday night, two different operators.
- **Short lead time vs long** — Austin SXSW — 1 day before vs 30 days before. Tight-market last-minute markup.

## 3. Monotonicity checks

Directional relationships the model must have learned from the training data. Each is a minimal A/B that isolates a single variable so "pass" is unambiguous. The ski-market check (winter > summer for Aspen) is deliberate: if the model had memorized "summer = high" it would fail here.

| Check | A rate | B rate | Result |
|---|---:|---:|:---:|
| Saturday > Tuesday | $500.51 | $457.90 | **PASS** |
| Event > no event | $566.83 | $278.03 | **PASS** |
| 3-day lead > 30-day lead | $589.80 | $566.83 | **PASS** |
| Summer > winter (leisure market) | $500.51 | $246.83 | **PASS** |
| Winter > summer (ski market) | $1451.88 | $834.66 | **PASS** |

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
