# ================================================================
# backend\farm_history.py
# Phase 6 (Advanced Agriculture) — Section 57: farm history
#
# THIS IS AN EXTENSION POINT, NOT A WORKING FEATURE. There is no
# database, no consent UI, and no retention policy anywhere in this
# project -- building actual persistent storage here without those
# would let the app silently start collecting farmer data with no real
# consent mechanism behind the "consent" it would claim to have, and no
# way to honor a deletion request. That's worse than not having the
# feature. Per Section 57's own instruction ("with explicit user
# consent, prepare support for...") and Section 78's phased approach,
# this defines the intended schema and rules so a real implementation
# has a clear target, without pretending the target is already built.
#
# To make this real, at minimum: a storage backend with per-farmer
# access control, an explicit opt-in consent flow (not a checkbox
# buried in settings), a retention/deletion policy, and encryption of
# anything identifying -- none of which exist yet.
# ================================================================
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class FarmHistoryRecord:
    """
    One diagnosis event a farmer has explicitly opted to keep.

    Deliberately excludes anything not needed for the stated purpose
    (tracking a crop's disease history over a season) -- see Section 59
    (privacy): no farmer name, phone number, address, or exact GPS
    coordinates belongs in this record. `farmer_ref` is meant to be an
    opaque, anonymized identifier (e.g. a random UUID the app generates
    locally), never a real name or phone number.
    """
    farmer_ref     : str                  # opaque/anonymized identifier, NOT a name or phone number
    crop           : str
    planting_date  : Optional[str] = None # ISO date, if the farmer chooses to record it
    diagnoses      : List[str]     = field(default_factory=list)   # disease_name history, oldest first
    severities     : List[str]     = field(default_factory=list)   # matching severity per diagnosis
    treatment_notes: List[str]     = field(default_factory=list)   # what was applied, if the farmer records it


def consent_required_notice() -> str:
    """
    The disclosure that MUST be shown and explicitly accepted before any
    farm-history record could legally/ethically be created. Exists so
    the exact wording is defined once a real consent flow is built --
    calling this function does not itself record or imply consent.
    """
    return (
        "Saving your farm history lets this app track a crop's condition over time. "
        "It will store the crop, disease diagnoses, and any notes you add — never your "
        "name, phone number, or exact location. You can delete this history at any time. "
        "Do you want to turn this on?"
    )
