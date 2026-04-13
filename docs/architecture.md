# Architecture

This document is the first thing to read when joining the project. It covers how the system is laid out, how a request flows through it, and the key abstractions you'll touch most often. If something here drifts from the code, fix the code first or update this doc — don't leave both in an inconsistent state.

## What this service does

Given a property and a stay window, return a revenue-optimal nightly rate with a confidence interval and the top reasons behind the recommendation. The engine works for any market we have a `DataProvider` for. The default build ships with a synthetic provider so the whole system runs end-to-end without external credentials.

## System layout

```mermaid
flowchart LR
    Client((Client))

    subgraph API["api/"]
        Route["routes.py<br/>(/price, /health, /model/info)"]
        Schema["schemas.py<br/>(Pydantic I/O)"]
    end

    subgraph Orchestration["agents/"]
        Coord["Coordinator<br/>(asyncio.gather + timeout + defaults)"]
        MR["MarketRatesAgent"]
        EV["EventsAgent"]
        SE["SeasonalityAgent"]
    end

    subgraph DataLayer["data/"]
        Loc["locations.py<br/>(resolver + alias registry)"]
        Base["providers/base.py<br/>(DataProvider ABC)"]
        Syn["providers/synthetic.py"]
        Serp["providers/serpapi.py"]
        Gen["synthetic_generator.py<br/>(tiers, tightness, lead-time)"]
    end

    subgraph ML["features + model"]
        Feat["features/engineering.py<br/>(MarketContext → np.ndarray)"]
        Predict["model/predict.py"]
        Artifact[("model/artifacts/<br/>model.pkl")]
    end

    Client -->|POST /price| Route
    Route --> Schema
    Route --> Loc
    Route --> Coord
    Coord --> MR & EV & SE
    MR & EV & SE --> Base
    Base --> Syn
    Base -.-> Serp
    Syn --> Gen
    Coord --> Route
    Route --> Feat
    Feat --> Predict
    Predict --> Artifact
    Predict --> Route
    Route -->|PriceResponse| Client
```

The service is a standard Python FastAPI app. There is no background worker, no queue, no database. One request in, one response out. The model artifact is loaded once on startup (FastAPI lifespan hook) and stays in memory.

## Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant R as api/routes.py
    participant L as locations.py
    participant K as Coordinator
    participant M as MarketRatesAgent
    participant E as EventsAgent
    participant S as SeasonalityAgent
    participant P as DataProvider
    participant F as features/engineering.py
    participant X as model/predict.py

    C->>R: POST /price (property, dates, base_rate, ...)
    R->>L: resolve("Austin, TX")
    L-->>R: "austin" (or raises UnknownLocationError → 404)
    R->>K: gather(RequestContext)
    par parallel fan-out
        K->>M: run(ctx)
        M->>P: competitor_rates(loc, ci, co, as_of=request_date)
        P-->>M: list[CompetitorRate]
    and
        K->>E: run(ctx)
        E->>P: local_events(loc, ci, co)
        P-->>E: list[EventSignal]
    and
        K->>S: run(ctx)
        S->>P: historical_rates(loc, lookback_days=540)
        P-->>S: list[CompetitorRate]
    end
    K-->>R: merged dict + list[AgentResult]
    R->>F: build_features(MarketContext)
    F-->>R: np.ndarray(19,)
    R->>X: predict(features)
    X-->>R: PriceRecommendation(rate, lo, hi, top_features)
    R-->>C: PriceResponse
```

Three things to notice:

1. **Location is resolved once, at the boundary.** Everything downstream works with a canonical key, never a free-form string.
2. **Agents fan out in parallel.** The coordinator uses `asyncio.gather` with a per-agent 3 s timeout. Partial failures degrade gracefully (documented defaults merge into the context); total loss of competitor data surfaces as 404.
3. **The model is called once, on a pre-built feature vector.** No per-feature preprocessing inside the prediction path.

## Module tour

```
api/
  main.py       FastAPI app + lifespan (trains model if no artifact, loads on boot)
  routes.py     the three endpoints; the only place that knows HTTP
  schemas.py    Pydantic request/response models
agents/
  base.py       PricingAgent Protocol, RequestContext, AgentResult dataclasses
  coordinator.py   asyncio.gather fan-out with per-agent timeout + degraded defaults
  market_rates.py  distribution stats + occupancy_proxy from comp quotes
  events.py        flattens EventSignal list → (has_event, event_magnitude, names)
  seasonality.py   month_seasonality_index + yoy_trend from historical lookback
data/
  locations.py         canonical registry, aliases, UnknownLocationError
  providers/base.py    DataProvider ABC (3 methods: competitor_rates, local_events, historical_rates)
  providers/synthetic.py   default in-memory provider; applies lead_time_factor at query time
  providers/serpapi.py     live-source stub showing the contract
  synthetic_generator.py   everything the synthetic provider serves: tiers, tightness,
                           lead-time curve, compression, DOW/seasonality/event primitives
features/
  engineering.py   MarketContext dataclass + build_features pure function; 19 features
model/
  train.py         one-shot training pipeline; invoked by lifespan if artifact missing
  predict.py       load(), is_loaded(), metrics(), predict(), predict_batch()
  artifacts/       model.pkl, feature_names.json, metrics.json (gitignored)
scripts/
  demo.py          three-scenario smoke test against a running server
  benchmark.py     offline eval → docs/model_evaluation.md
tests/             pytest; one file per concern
```

If you only read five files to understand the system, read in this order: `api/routes.py`, `agents/coordinator.py`, `agents/base.py`, `data/providers/base.py`, `features/engineering.py`. That's the full request path.

## Key abstractions

### `PricingAgent` protocol (`agents/base.py`)

```python
class PricingAgent(Protocol):
    name: str
    async def run(self, ctx: RequestContext) -> AgentResult: ...
```

Any agent implementing this can be dropped into the coordinator's agent list. Agents are expected to:

- catch all exceptions internally and return `AgentResult(ok=False, error=...)` — let the coordinator surface the failure, not crash the request
- populate `latency_ms` so observability is automatic
- contribute only the fields listed in `Coordinator.DEFAULTS[name]` so a partial failure has a clean fallback

Adding a new agent is a local change: create the class, register it in `api/main.py`'s lifespan, add its defaults to `DEFAULTS`, extend `MarketContext` + `FEATURE_NAMES` if you're introducing new features.

### `DataProvider` ABC (`data/providers/base.py`)

```python
class DataProvider(ABC):
    async def competitor_rates(self, location, check_in, check_out, *, as_of=None) -> list[CompetitorRate]: ...
    async def local_events   (self, location, check_in, check_out)               -> list[EventSignal]: ...
    async def historical_rates(self, location, lookback_days)                     -> list[CompetitorRate]: ...
```

Three methods, three agents — a clean 1:1 mapping. Every provider implementation goes through `data.locations.resolve()` first so callers can send free-form strings.

`as_of` on `competitor_rates` is the observation date. In the synthetic provider it drives lead-time markup; in a real provider it's "show me the rate I'd see if I searched on this date" — usually today for live calls, arbitrary for back-tests.

### `Coordinator` (`agents/coordinator.py`)

Takes a list of agents, fans them out with `asyncio.gather`, merges their data into a single dict, and raises `MissingMarketDataError` if the critical minimum (competitor_rates) is empty. Everything else is graceful degradation.

Read `Coordinator.DEFAULTS` to see what a downstream consumer (the feature builder) can assume even when an agent has failed.

### `MarketContext` + `build_features` (`features/engineering.py`)

`MarketContext` is the single typed structure that flows from the coordinator to the feature builder. Adding a feature is a two-step change: add a field to `MarketContext`, add a slot to `FEATURE_NAMES`. The assertion in `build_features` guards against drift.

The feature builder is a **pure function** of `MarketContext`. Do not reach into external state from inside it. This is the boundary between "system state" and "model input" — keeping it pure makes the model trivially testable.

### Model artifact (`model/predict.py`)

Loaded exactly once on startup via `predict_mod.load()`. After that `predict(features)` and `predict_batch(features)` are synchronous and stateless. The artifact encodes both `model.pkl` and the feature-name order the model was trained against — `load()` asserts those names match the current `FEATURE_NAMES` list and refuses to boot if not. Retrain on any schema change.

## Data source abstraction

The entire interface between the engine and the outside world is the `DataProvider` ABC. Everything else — agents, coordinator, features, model — has no idea whether competitor rates came from a synthetic generator, SerpAPI, a Booking.com affiliate feed, or a nightly warehouse snapshot.

### How the default synthetic provider works

`SyntheticProvider` serves data from an in-memory DataFrame produced once by `synthetic_generator.generate_full_history()`. The dataframe represents "baseline advertised rates" at the time of stay. When the provider is queried for a future stay date, it applies `lead_time_factor(days_until_checkin, tightness, tier_sensitivity)` on top of the stored rate — so the rate a caller sees today for a stay next weekend differs from the rate they'd see the same stay queried a month ago. This mirrors how live OTA search APIs actually behave.

This layering is what lets the engine exercise lead-time mechanics even though the underlying history is a flat snapshot.

### Swapping in a real provider

Implementing a real data source is a single-file change. The steps:

1. Create `data/providers/myprovider.py` implementing the three ABC methods.
2. Normalize input: `location = resolve(location)` at the top of each method.
3. Raise `UnknownLocationError` if your source doesn't have data for the canonical location.
4. In `api/main.py`, replace `SyntheticProvider()` with `MyProvider()` in the lifespan hook.

Nothing else needs to change. The agents, coordinator, features, model, tests, and API layer are all provider-agnostic.

```mermaid
flowchart LR
    subgraph Before
        A1[api/main.py] --> A2[SyntheticProvider]
        A2 --> A3[in-memory DataFrame<br/>from synthetic_generator]
    end
    subgraph After
        B1[api/main.py] --> B2[SerpAPIProvider]
        B2 --> B3[SerpAPI google_hotels<br/>+ google_events]
        B2 --> B4[rate warehouse<br/>for historical_rates]
    end
```

See `data/providers/serpapi.py` for a stub that shows the contract concretely, including hints on how Google Hotels' hotel-class fields map to the tier enum and where to plug in a historical-rate warehouse.

### What the provider is *not* responsible for

- Feature engineering — that's `features/engineering.py`.
- The occupancy-proxy formula — computed by `MarketRatesAgent` using `occupancy_proxy_from_market`, which is the single source of truth shared with training.
- Lead-time modeling — a real provider returns quotes *as the live system shows them*; lead-time effects are already baked into those quotes. `lead_time_factor` exists only in the synthetic provider to compensate for its frozen baseline.

A provider's job is narrow: fetch current (or historical) quotes and map them into `CompetitorRate`/`EventSignal`. Keep it that way.

## Development loop

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload           # first boot trains the model (~20s)
python -m scripts.demo                   # three-scenario sanity check
pytest                                   # 47 tests
ruff check .                             # lint
python -m scripts.benchmark              # regenerates docs/model_evaluation.md
```

The model artifact is gitignored and retrained on every fresh clone. If you change `features/engineering.py`, `data/synthetic_generator.py`, or `model/train.py`, delete `model/artifacts/model.pkl` and restart — the lifespan hook will retrain on the next boot.

## Extending the system — common tasks

**Add a city.** Append a `LocationEntry` to `data/locations.REGISTRY` and a `CityProfile` to `data/synthetic_generator.DEFAULT_CITIES`. If the city has a convention center, set `is_convention=True`. Retrain.

**Add a feature to the model.** (1) Add the field to `MarketContext`, (2) append to `FEATURE_NAMES`, (3) populate it in `build_features`, (4) source it in an agent (or add a new one), (5) extend `_history_to_training_matrix` to supply it during training, (6) retrain. The assertion in `build_features` will fail loudly if any step is missed.

**Add an agent.** Implement `PricingAgent`, register in `api/main.py`'s coordinator instantiation, and add a row to `Coordinator.DEFAULTS`. If the agent produces new fields the model should see, follow the "Add a feature" steps above.

**Change the label or training objective.** Edit `model/train._history_to_training_matrix` and `model/train.train()`. Run `python -m scripts.benchmark` — the monotonicity checks will tell you if the new objective broke any directional relationships the old one had. Update `docs/model_evaluation.md` is auto-regenerated by the benchmark.

## See also

- [`docs/model_evaluation.md`](model_evaluation.md) — holdout metrics, scenario checks, monotonicity verification.
- [`README.md`](../README.md) — the "Modeling the market" section explains the revenue-management mechanics the synthetic generator reproduces (tiers, tightness, compression, lead-time curves, DOW overlays).
