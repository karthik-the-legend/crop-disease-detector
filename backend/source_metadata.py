# ================================================================
# backend\source_metadata.py
# Phase 3 (RAG Safety) — source authority classification
#
# Derives organization/tier/category from the source PDF's FILENAME only.
# This is deliberately conservative: we do not have per-document
# publication dates, review dates, or verified organizational metadata
# anywhere in the pipeline, and Section 30/32 of the upgrade plan are
# explicit that metadata must never be invented. Filenames like
# "01_icar_tomato_diseases.pdf" already encode a naming convention the
# project's own author chose (numbered, organization-prefixed) — reading
# that convention is not fabrication, it's using the one real signal
# that exists. Anything genuinely unknown (dates, region) stays None
# rather than being guessed.
# ================================================================
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

TIER_ICAR_GOVT = 1   # ICAR / Indian government agricultural bodies / agri universities
TIER_FAO_INTL  = 2   # FAO / recognized international agricultural institutions
TIER_OTHER     = 3   # everything else — not verified against a known-authority list

_ORG_PREFIXES = {
    "icar": ("ICAR", TIER_ICAR_GOVT),
    "fao" : ("FAO", TIER_FAO_INTL),
}


@dataclass
class SourceMetadata:
    filename       : str
    organization   : Optional[str]   # None if not identifiable from the filename
    source_tier    : int             # TIER_ICAR_GOVT / TIER_FAO_INTL / TIER_OTHER
    category       : str             # best-effort topic, from the filename's remaining words
    publication_date: Optional[str] = None   # always None — not available anywhere in the pipeline


def classify_source(filename: str) -> SourceMetadata:
    """
    Parse a PDF filename like "01_icar_tomato_diseases.pdf" into
    organization/tier/category. Falls back to TIER_OTHER with
    organization=None for filenames that don't match the "NN_org_topic"
    convention — never guesses an organization it can't identify.
    """
    stem = Path(filename).stem
    parts = stem.split("_")

    # Drop a leading numeric ordering prefix ("01", "02", ...) if present.
    if parts and parts[0].isdigit():
        parts = parts[1:]

    if not parts:
        return SourceMetadata(filename=filename, organization=None, source_tier=TIER_OTHER, category="unspecified")

    org_key = parts[0].lower()
    if org_key in _ORG_PREFIXES:
        organization, tier = _ORG_PREFIXES[org_key]
        category_words = parts[1:]
    else:
        organization, tier = None, TIER_OTHER
        category_words = parts

    category = " ".join(category_words) if category_words else "unspecified"
    return SourceMetadata(
        filename     = filename,
        organization = organization,
        source_tier  = tier,
        category     = category,
    )
