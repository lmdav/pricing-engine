import pytest

from data.locations import (
    REGISTRY,
    LocationEntry,
    LocationResolver,
    UnknownLocationError,
    resolve,
)


@pytest.mark.parametrize(
    "raw,canonical",
    [
        ("austin", "austin"),
        ("Austin", "austin"),
        ("AUSTIN", "austin"),
        ("Austin, TX", "austin"),
        ("austin tx", "austin"),
        ("Austin Texas", "austin"),
        ("Austin, Texas, USA", "austin"),
        ("ATX", "austin"),
        (" Austin ", "austin"),
        ("Charleston, SC", "charleston"),
        ("charleston south carolina", "charleston"),
        ("CHS", "charleston"),
        ("Aspen, CO", "aspen"),
        ("aspen colorado", "aspen"),
    ],
)
def test_resolve_common_forms(raw, canonical):
    assert resolve(raw) == canonical


@pytest.mark.parametrize("raw", ["atlantis", "", None, "   ", "Paris", "Austin, XX"])
def test_resolve_rejects_unknown(raw):
    with pytest.raises(UnknownLocationError):
        resolve(raw)


def test_error_message_lists_known_locations():
    try:
        resolve("nowheresville")
    except UnknownLocationError as e:
        msg = str(e)
        assert "austin" in msg
        assert "charleston" in msg
        assert "aspen" in msg


def test_registry_detects_alias_collision():
    with pytest.raises(ValueError):
        LocationResolver(
            [
                LocationEntry("a", "Alpha", aliases=("x",)),
                LocationEntry("b", "Beta", aliases=("x",)),
            ]
        )


def test_registry_known_is_sorted():
    assert REGISTRY.known == ["aspen", "austin", "charleston"]
