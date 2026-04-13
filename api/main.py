from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from agents.coordinator import Coordinator
from agents.events import EventsAgent
from agents.market_rates import MarketRatesAgent
from agents.seasonality import SeasonalityAgent
from api.routes import router
from data.providers.synthetic import SyntheticProvider
from model import predict as predict_mod
from model.train import MODEL_PATH, train

logger = logging.getLogger("pricing_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        logger.info("No model artifact found — training on synthetic history (one-time)...")
        train()
    predict_mod.load()
    logger.info("Model loaded.")

    provider = SyntheticProvider()
    app.state.coordinator = Coordinator(
        agents=[
            MarketRatesAgent(provider),
            EventsAgent(provider),
            SeasonalityAgent(provider),
        ]
    )
    logger.info("Coordinator ready with %d agents.", len(app.state.coordinator.agents))
    yield


app = FastAPI(
    title="pricing-engine",
    version="0.1.0",
    description="Agent-orchestrated dynamic pricing for independent hospitality operators.",
    lifespan=lifespan,
)
app.include_router(router)
