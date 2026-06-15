"""Validation helpers for generated or uploaded exploration-well datasets.

A valid dataset must contain the eight required columns with numeric, non-NaN
values, unique well identifiers, and the physical depth ordering H0 > H1 > H2 > H3.
Optional columns and composition checks produce warnings, not critical errors.

The validator is intentionally **non-mutating**: it never modifies the input
DataFrame.  It also accepts minimal real CSV/Excel files that do not carry
AI-label columns — those are treated as absent optional columns with a warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .schema import REQUIRED_COLUMNS, OPTIONAL_COLUMNS, NUMERIC_COLUMNS

__all__ = [
    "REQUIRED_COLUMNS",
    "OPTIONAL_COLUMNS",
    "NUMERIC_COLUMNS",
    "ValidationIssue",
    "validate_dataframe",
    "has_critical_issues",
]


# ---------------------------------------------------------------------------
# Issue data class
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding with row context, column, severity and message.

    Attributes
    ----------
    row:
        Integer DataFrame index of the affected row, or ``None`` for dataset-
        level findings (e.g. a missing required column).
    column:
        Name of the column involved, or ``None`` for row-independent findings.
    severity:
        Either ``'critical'`` (blocks calculation) or ``'warning'`` (informational).
    message:
        Human-readable description of the issue.
    """

    row: int | None
    column: str | None
    severity: str
    message: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _issue(
    row: int | None,
    column: str | None,
    severity: str,
    message: str,
) -> ValidationIssue:
    """Convenience constructor for :class:`ValidationIssue`.

    Parameters
    ----------
    row:
        Affected row index, or ``None``.
    column:
        Affected column name, or ``None``.
    severity:
        ``'critical'`` or ``'warning'``.
    message:
        Descriptive message.

    Returns
    -------
    ValidationIssue
    """
    return ValidationIssue(row=row, column=column, severity=severity, message=message)


def _existing(columns: Iterable[str], df: pd.DataFrame) -> list[str]:
    """Return the subset of *columns* that are present in *df*.

    Parameters
    ----------
    columns:
        Candidate column names to check.
    df:
        Target DataFrame.

    Returns
    -------
    list[str]
        Names that appear in ``df.columns``.
    """
    return [col for col in columns if col in df.columns]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_dataframe(
    df: pd.DataFrame,
    *,
    width: float | None = None,
    height: float | None = None,
    composition_tolerance: float = 0.15,
) -> pd.DataFrame:
    """Return a table of all validation issues found in *df*.

    Checks applied (in order):

    1. Required columns present.
    2. Optional columns absent (warning only).
    3. Non-numeric values in numeric columns.
    4. Duplicate ``well_id`` values.
    5. Physical depth ordering: H0 > H1 > H2 > H3 (NaN rows treated as violations).
    6. Negative amber content.
    7. Missing values in required numeric columns.
    8. Well coordinates outside deposit bounds (when *width* / *height* given).
    9. Soil composition fractions not summing to ≈ 100 % (warning only).

    Parameters
    ----------
    df:
        Input DataFrame to validate.  The DataFrame is not modified.
    width:
        Expected deposit width in metres.  When provided, wells with ``x``
        outside ``[0, width]`` generate a coordinate warning.
    height:
        Expected deposit height in metres.  Same logic for ``y``.
    composition_tolerance:
        Maximum allowed deviation from 100 % for the sand + clay + silt sum
        before a warning is issued.  Default is 0.15 %.

    Returns
    -------
    pd.DataFrame
        Table with columns: ``row``, ``column``, ``severity``, ``message``.
        An empty DataFrame means no issues were found.
    """
    issues: list[ValidationIssue] = []

    # 1. Required columns
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            issues.append(_issue(None, col, "critical", f"Missing required column: {col}"))

    # 2. Optional columns (warning only)
    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            issues.append(
                _issue(None, col, "warning", f"Optional column is not present: {col}")
            )

    # 3. Non-numeric values
    for col in _existing(NUMERIC_COLUMNS, df):
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad_mask = coerced.isna() & df[col].notna()
        for row_idx in df.index[bad_mask].tolist():
            issues.append(
                _issue(int(row_idx), col, "critical", f"Non-numeric value in column '{col}'")
            )

    # 4. Duplicate well_id
    if "well_id" in df.columns:
        dup_mask = df["well_id"].duplicated(keep=False)
        for row_idx in df.index[dup_mask].tolist():
            issues.append(_issue(int(row_idx), "well_id", "critical", "Duplicate well_id"))

    # Only run further checks when all required columns are present
    if all(col in df.columns for col in REQUIRED_COLUMNS):
        numeric = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")

        # 5. Depth ordering (only rows where all four H values are present —
        #    NaN rows are already caught by check 7 as missing values)
        complete_h = numeric[["H0", "H1", "H2", "H3"]].notna().all(axis=1)
        bad_order = complete_h & ~(
            (numeric["H0"] > numeric["H1"])
            & (numeric["H1"] > numeric["H2"])
            & (numeric["H2"] > numeric["H3"])
        )
        for row_idx in df.index[bad_order].tolist():
            issues.append(
                _issue(
                    int(row_idx), "H0/H1/H2/H3", "critical",
                    "Invalid depth order — expected H0 > H1 > H2 > H3"
                )
            )

        # 6. Negative amber content
        neg_content = numeric["amber_content_kg_m3"] < 0
        for row_idx in df.index[neg_content.fillna(False)].tolist():
            issues.append(
                _issue(
                    int(row_idx), "amber_content_kg_m3", "critical",
                    "Amber content must be non-negative"
                )
            )

        # 7. Missing required numeric values
        missing_vals = numeric.isna()
        for flat_pos, col_pos in zip(*np.where(missing_vals.to_numpy())):
            issues.append(
                _issue(
                    int(df.index[flat_pos]),
                    str(numeric.columns[col_pos]),
                    "critical",
                    "Missing required numeric value",
                )
            )

        # 8. Coordinate bounds
        if width is not None:
            out_x = (numeric["x"] < 0) | (numeric["x"] > width)
            for row_idx in df.index[out_x.fillna(False)].tolist():
                issues.append(
                    _issue(
                        int(row_idx), "x", "warning",
                        f"x coordinate is outside expected [0, {width}] bounds"
                    )
                )
        if height is not None:
            out_y = (numeric["y"] < 0) | (numeric["y"] > height)
            for row_idx in df.index[out_y.fillna(False)].tolist():
                issues.append(
                    _issue(
                        int(row_idx), "y", "warning",
                        f"y coordinate is outside expected [0, {height}] bounds"
                    )
                )

    # 9. Soil composition (warning only)
    comp_cols = ["sand_content_percent", "clay_content_percent", "silt_content_percent"]
    if all(col in df.columns for col in comp_cols):
        comp_sum = df[comp_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        bad_comp = (comp_sum - 100.0).abs() > composition_tolerance
        for row_idx in df.index[bad_comp.fillna(False)].tolist():
            issues.append(
                _issue(
                    int(row_idx), "sand/clay/silt", "warning",
                    "Soil composition fractions do not sum to approximately 100 %"
                )
            )

    return pd.DataFrame(
        [issue.__dict__ for issue in issues],
        columns=["row", "column", "severity", "message"],
    )


def has_critical_issues(issues: pd.DataFrame) -> bool:
    """Return ``True`` if *issues* contains at least one critical-severity entry.

    Parameters
    ----------
    issues:
        Issues DataFrame returned by :func:`validate_dataframe`.

    Returns
    -------
    bool
    """
    return not issues.empty and (issues["severity"] == "critical").any()
