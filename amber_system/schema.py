"""Shared column-name constants for the amber deposit analysis pipeline.

All modules that reference dataset column names should import from here so
that a rename is a one-line change rather than a grep-and-replace across the
entire codebase.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------

#: Columns that must be present for the pipeline to function.
REQUIRED_COLUMNS: list[str] = [
    "well_id",
    "x",
    "y",
    "H0",
    "H1",
    "H2",
    "H3",
    "amber_content_kg_m3",
]

#: Columns produced by the generator that are optional in real uploaded data.
OPTIONAL_COLUMNS: list[str] = [
    "rock_density_t_m3",
    "moisture_percent",
    "sand_content_percent",
    "clay_content_percent",
    "silt_content_percent",
    "sample_mass_kg",
    "prospectivity_score",
    "prospectivity_class",
    "is_anomaly",
    "anomaly_type",
    "productive_thickness_m",
    "overburden_thickness_m",
    "underlying_thickness_m",
    "is_valid_depth_order",
]

#: Columns that must contain numeric (float-coercible) values when present.
NUMERIC_COLUMNS: list[str] = [
    "x", "y",
    "H0", "H1", "H2", "H3",
    "amber_content_kg_m3",
    "rock_density_t_m3",
    "moisture_percent",
    "sand_content_percent",
    "clay_content_percent",
    "silt_content_percent",
    "sample_mass_kg",
    "prospectivity_score",
    "productive_thickness_m",
    "overburden_thickness_m",
    "underlying_thickness_m",
]

# ---------------------------------------------------------------------------
# Reserve calculation output columns
# ---------------------------------------------------------------------------

#: Columns added by calculate_reserves().
RESERVE_COLUMNS: list[str] = [
    "zone_area_m2",
    "overburden_volume_m3",
    "productive_volume_m3",
    "estimated_reserve_kg",
]

# ---------------------------------------------------------------------------
# AI pipeline output columns
# ---------------------------------------------------------------------------

#: Columns added by run_full_ai_pipeline().
AI_OUTPUT_COLUMNS: list[str] = [
    "predicted_anomaly",
    "anomaly_score",
    "anomaly_method",
    "anomaly_explanation",
    "cluster_id",
    "prospectivity_class_predicted",
    "amber_content_predicted_kg_m3",
]
