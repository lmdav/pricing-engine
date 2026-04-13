"""Three-scenario demo against a running instance.

Start the server first:
    uvicorn api.main:app

Then:
    python -m scripts.demo
"""
from __future__ import annotations

import asyncio
from datetime import date

import httpx

BASE = "http://127.0.0.1:8000"


def _fmt_date(d: date) -> str:
    return d.isoformat()


SCENARIOS = [
    {
        "label": "Weekend getaway — Charleston, mid-summer Saturday",
        "payload": {
            "property_id": "charleston_p99",
            "location": "charleston",
            "check_in": _fmt_date(date(2026, 7, 18)),
            "check_out": _fmt_date(date(2026, 7, 19)),
            "room_type": "suite",
            "base_rate": 320.0,
            "star_rating": 4.3,
            "capacity": 2,
        },
    },
    {
        "label": "Shoulder season — Aspen, off-peak Tuesday",
        "payload": {
            "property_id": "aspen_p99",
            "location": "aspen",
            "check_in": _fmt_date(date(2026, 5, 12)),
            "check_out": _fmt_date(date(2026, 5, 13)),
            "room_type": "standard",
            "base_rate": 480.0,
            "star_rating": 4.0,
            "capacity": 2,
        },
    },
    {
        "label": "Event weekend — Austin during SXSW (2027)",
        "payload": {
            # SXSW 2027 runs the 2nd Friday of March onward: Mar 12–20.
            # This future-dated request demonstrates that recurring events
            # resolve for any year, not just ones hardcoded in the registry.
            "property_id": "austin_p99",
            "location": "austin",
            "check_in": _fmt_date(date(2027, 3, 13)),
            "check_out": _fmt_date(date(2027, 3, 15)),
            "room_type": "deluxe",
            "base_rate": 260.0,
            "star_rating": 4.1,
            "capacity": 2,
        },
    },
]


async def run() -> None:
    async with httpx.AsyncClient(base_url=BASE, timeout=30.0) as client:
        health = await client.get("/health")
        print(f"health → {health.json()}\n")

        for s in SCENARIOS:
            print("─" * 78)
            print(s["label"])
            r = await client.post("/price", json=s["payload"])
            if r.status_code != 200:
                print(f"  ERROR {r.status_code}: {r.text}")
                continue
            body = r.json()
            ci = body["confidence_interval"]
            print(f"  property        {body['property_id']}  ({body['location']})")
            print(f"  stay            {body['check_in']} → {body['check_out']}")
            print(f"  base_rate       ${s['payload']['base_rate']:.2f}")
            print(
                f"  recommended     ${body['recommended_rate']:.2f}  "
                f"(CI ${ci['lo']:.2f}–${ci['hi']:.2f})"
            )
            mc = body["reasoning"]["market_context"]
            ev = body["reasoning"]["event_factors"]
            print(
                f"  market          median=${mc['comp_median']:.2f} "
                f"p25=${mc['comp_p25']:.2f} p75=${mc['comp_p75']:.2f} "
                f"count={mc['comp_count']}"
            )
            print(f"  occupancy_proxy {mc['occupancy_proxy']:.3f}")
            if ev["has_event"]:
                print(
                    f"  event           {', '.join(ev['event_names'])}  "
                    f"(magnitude={ev['event_magnitude']:.2f})"
                )
            print("  top drivers:")
            for name, contrib in body["reasoning"]["top_feature_contributions"][:3]:
                sign = "+" if contrib >= 0 else ""
                print(f"    {name:30s} {sign}{contrib:>7.2f}")
        print("─" * 78)


if __name__ == "__main__":
    asyncio.run(run())
