"""Locked identity constants for M21.1a evidence corrections."""

from __future__ import annotations

M21_1A_MILESTONE = "M21.1a"
M21_1A_REPORT_DATE = "2026-12-27"
M21_1A_STARTING_CHECKPOINT = "890adc5bde11cac33d956ec30726cb585d82b95e"

M21_CONFIG_SHA256 = "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
M21_EXPECTED_FINGERPRINT = "99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0"
M21_1_CONFIG_SHA256 = "e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259"
M21_1_EXPECTED_FINGERPRINT = "acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38"
M21_1_IMPLEMENTATION_COMBINED_SHA256 = "2ba698946956e67a9aaebe4e06c18880553abd67c16137a3e5382510d32bce31"

PROVENANCE_CORRECTED_REPORTS = (
    "m21_1a_ab_complementarity.json",
    "m21_1a_ab_margin_decomposition.json",
    "m21_1a_reference_core_pre_survival.json",
    "m21_1a_reference_reconstruction.json",
)

IDENTITY_FIELDS = ("config_sha256", "experiment_fingerprint")
