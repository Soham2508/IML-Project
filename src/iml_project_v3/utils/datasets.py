"""The data sets of Work 3: explicit attribute roles and accepted name aliases (one source of truth)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["DATASET_ALIASES", "DATASET_SPECS", "DatasetSpec", "canonical_dataset_name"]


@dataclass(frozen=True)
class DatasetSpec:
    """Explicit attribute roles that override the header and the type inference."""

    name: str
    categorical: tuple[str, ...] = ()
    ordinal: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
    description: str = ""
    aliases: tuple[str, ...] = ()


DATASET_SPECS: dict[str, DatasetSpec] = {
    "cmc": DatasetSpec(
        "cmc",
        ordinal=("weducation", "heducation", "living_index"),
        description="Contraceptive method choice: 2 numeric + 7 nominal (3 ordinal, 3 binary) "
        "attributes, 1473 rows, 3 classes. Mixed.",
    ),
    "grid": DatasetSpec(
        "grid",
        description="TAO-Grid: 2 numeric attributes, 1888 rows, 2 classes. Numeric only.",
        aliases=("tao-grid",),
    ),
    "heart-statlog": DatasetSpec(
        "heart-statlog",
        # The coded categorical attributes (sex, chest, ...) are found by the type
        # inference. ``number_of_major_vessels`` (0-3 vessels coloured by
        # fluoroscopy) looks like a low-cardinality code but is a count.
        numeric=("number_of_major_vessels",),
        description="Heart-Statlog: 6 numeric + 7 coded categorical attributes (all declared "
        "REAL, types inferred), 270 rows, 2 classes. Mixed.",
        aliases=("heart",),
    ),
}

#: Every accepted name (canonical names and aliases) -> canonical name.
DATASET_ALIASES: dict[str, str] = {
    name: spec.name
    for spec in DATASET_SPECS.values()
    for name in (spec.name, *spec.aliases)
}


def canonical_dataset_name(name: str) -> str:
    """Canonical name of ``name`` (case-insensitive, ``_`` read as ``-``); unknown names pass through."""
    normalized = name.lower().replace("_", "-")
    return DATASET_ALIASES.get(normalized, normalized)
