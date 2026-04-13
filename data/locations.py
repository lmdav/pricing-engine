"""Location resolver.

Inputs to `/price` come from operators typing into forms and from upstream
systems that hand us strings like "Austin, TX", "austin texas", or "ATX".
A strict lowercase exact-match is production-broken — it silently routes
those queries to "no market data" rather than recognizing them as the same
place. This module gives every provider a single normalization layer, so
callers can pass whatever the operator wrote.

Adding a new city is a one-line registry entry — no provider code changes.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field


class UnknownLocationError(ValueError):
    """Raised when a raw location string cannot be mapped to a known market."""


@dataclass(frozen=True)
class LocationEntry:
    canonical: str          # stable key used internally (e.g. "austin")
    display: str            # reviewer-facing name (e.g. "Austin, TX")
    aliases: tuple[str, ...] = field(default_factory=tuple)


_US_STATE_CODES = frozenset(
    {
        "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id",
        "il", "in", "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms",
        "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok",
        "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv",
        "wi", "wy", "dc",
    }
)
_US_STATE_NAMES = frozenset(
    {
        "alabama", "alaska", "arizona", "arkansas", "california", "colorado",
        "connecticut", "delaware", "florida", "georgia", "hawaii", "idaho",
        "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
        "maine", "maryland", "massachusetts", "michigan", "minnesota",
        "mississippi", "missouri", "montana", "nebraska", "nevada", "new",
        "hampshire", "jersey", "mexico", "york", "north", "carolina", "dakota",
        "ohio", "oklahoma", "oregon", "pennsylvania", "rhode", "island",
        "south", "tennessee", "texas", "utah", "vermont", "virginia",
        "washington", "west", "wisconsin", "wyoming",
    }
)
_COUNTRY_TOKENS = frozenset({"usa", "us", "u.s.", "u.s.a.", "america", "united", "states"})


def _normalize(raw: str) -> str:
    """Canonicalize a free-form location string for lookup.

    Lowercases, strips punctuation, collapses whitespace, and drops trailing
    US state codes / names and country suffixes. Non-destructive: returns
    the cleaned token stream, which the resolver then matches against
    canonical keys, display names, and aliases.
    """
    s = raw.strip().lower()
    s = re.sub(r"[.,;/\\]", " ", s)
    s = re.sub(r"\s+", " ", s)
    tokens = [t for t in s.split() if t]

    # Drop trailing country/state tokens (they disambiguate but aren't the key).
    drop = _US_STATE_CODES | _US_STATE_NAMES | _COUNTRY_TOKENS
    while tokens and tokens[-1] in drop:
        tokens.pop()

    return " ".join(tokens)


class LocationResolver:
    def __init__(self, entries: Iterable[LocationEntry]) -> None:
        self._canonical: dict[str, LocationEntry] = {}
        self._index: dict[str, str] = {}
        for entry in entries:
            if entry.canonical in self._canonical:
                raise ValueError(f"duplicate canonical location: {entry.canonical}")
            self._canonical[entry.canonical] = entry
            self._register(entry.canonical, entry.canonical)
            self._register(entry.display, entry.canonical)
            for alias in entry.aliases:
                self._register(alias, entry.canonical)

    def _register(self, raw: str, canonical: str) -> None:
        key = _normalize(raw)
        if not key:
            return
        existing = self._index.get(key)
        if existing and existing != canonical:
            raise ValueError(
                f"location alias {raw!r} → {canonical!r} collides with {existing!r}"
            )
        self._index[key] = canonical

    def resolve(self, raw: str | None) -> str:
        if raw is None:
            raise UnknownLocationError("location is required")
        key = _normalize(raw)
        if not key:
            raise UnknownLocationError(f"could not parse location {raw!r}")
        if key in self._index:
            return self._index[key]
        raise UnknownLocationError(
            f"unknown location {raw!r}. Known: {', '.join(self.known)}"
        )

    def display(self, canonical: str) -> str:
        return self._canonical[canonical].display

    @property
    def known(self) -> list[str]:
        return sorted(self._canonical)


REGISTRY = LocationResolver(
    [
        LocationEntry(
            canonical="austin",
            display="Austin, TX",
            aliases=("atx", "austin tx", "austin texas"),
        ),
        LocationEntry(
            canonical="charleston",
            display="Charleston, SC",
            aliases=("chs", "charleston sc", "charleston south carolina"),
        ),
        LocationEntry(
            canonical="aspen",
            display="Aspen, CO",
            aliases=("aspen co", "aspen colorado"),
        ),
    ]
)


def resolve(raw: str | None) -> str:
    """Module-level shortcut over the default REGISTRY."""
    return REGISTRY.resolve(raw)
