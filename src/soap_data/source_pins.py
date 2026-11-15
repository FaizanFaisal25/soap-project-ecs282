"""Immutable upstream revisions used by the acquisition and parser layers."""

import re

ACI_DATASET = "mkieffer/ACI-Bench"
ACI_REVISION = "211dde0fcc7b4e7770b92c56f782452af09fd580"
PRIMOCK57_REVISION = "cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5"
OMI_REVISION = "9d5d62558de21193e9ba4a7500f42edfe94027c3"

SOURCE_REVISIONS = {
    "aci_bench": ACI_REVISION,
    "primock57": PRIMOCK57_REVISION,
    "omi_health": OMI_REVISION,
}

if any(not re.fullmatch(r"[0-9a-f]{40}", revision) for revision in SOURCE_REVISIONS.values()):
    raise RuntimeError("Dataset source revisions must be full immutable 40-character commit IDs")
