"""Deterministic reserve-estimation calculations for amber exploration-well datasets.

This module implements the core BURSHTIN-inspired reserve-estimation pipeline:

    overburden_thickness_m  = H0 - H1
    productive_thickness_m  = H1 - H2
    underlying_thickness_m  = H2 - H3
    zone_area_m2            = S_i  (nearest-neighbour grid approximation)
    overburden_volume_m3    = V0_i = S_i × (H0 - H1)
    productive_volume_m3    = V1_i = S_i × (H1 - H2)
    estimated_reserve_kg    = M_i  = V1_i × Q_i

where Q_i is the amber_content_kg_m3 of well i and S_i is the influence-zone area
computed by the nearest-neighbour Voronoi grid approximation described in BURSHTIN:

    S_i = A_i × s,  s = dx × dy

A_i is the set of grid cells whose centre is closer to well i than to any other well.

References
----------
BURSHTIN system documentation (Chapter 5): reserve-estimation subsystem logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _calculation_bounds(
    df: pd.DataFrame,
    width: float | None,
    height: float | None,
) -> tuple[float, float, float, float]:
    """Derive axis-aligned bounding box for the deposit area.

    Parameters
    ----------
    df:
        DataFrame containing at least ``x`` and ``y`` well coordinate columns.
    width:
        Deposit width in metres.  When provided, the x-axis spans ``[0, width]``.
        When ``None``, the bounds are derived from the well coordinates with a
        5 % padding to avoid boundary wells having zero-area zones.
    height:
        Deposit height in metres.  When provided, the y-axis spans ``[0, height]``.
        When ``None``, same padding logic as for width applies.

    Returns
    -------
    tuple[float, float, float, float]
        ``(x_min, x_max, y_min, y_max)`` in metres.

    Raises
    ------
    ValueError
        If the derived bounds produce a degenerate (zero-area) rectangle.
    """
    if width is not None:
        x_min, x_max = 0.0, float(width)
    else:
        x_min, x_max = float(df["x"].min()), float(df["x"].max())
        pad = max((x_max - x_min) * 0.05, 1.0)
        x_min -= pad
        x_max += pad

    if height is not None:
        y_min, y_max = 0.0, float(height)
    else:
        y_min, y_max = float(df["y"].min()), float(df["y"].max())
        pad = max((y_max - y_min) * 0.05, 1.0)
        y_min -= pad
        y_max += pad

    if x_max <= x_min or y_max <= y_min:
        raise ValueError(
            "Cannot calculate zones for an empty or degenerate spatial area.  "
            "Check that the 'x' and 'y' columns contain distinct coordinate values."
        )

    return x_min, x_max, y_min, y_max


def _build_nearest_index(
    df: pd.DataFrame,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    grid_resolution: int,
) -> tuple[np.ndarray, float]:
    """Return the flat nearest-well index for every grid cell and the cell area.

    The deposit is divided into a ``grid_resolution × grid_resolution`` regular
    grid.  Each cell is represented by its centre point.  For every centre the
    nearest well (by squared Euclidean distance) is identified with a vectorised
    broadcast operation — O(grid_resolution² × n_wells).

    Parameters
    ----------
    df:
        DataFrame with ``x`` and ``y`` columns.
    x_min, x_max, y_min, y_max:
        Deposit bounding box in metres.
    grid_resolution:
        Number of grid lines in each spatial direction.

    Returns
    -------
    nearest : np.ndarray, shape (grid_resolution²,)
        Positional index (0-based row position in df) of the closest well for
        each grid cell, in row-major order.
    cell_area : float
        Area of one grid cell in m².
    """
    dx = (x_max - x_min) / grid_resolution
    dy = (y_max - y_min) / grid_resolution

    xs = np.linspace(x_min, x_max, grid_resolution, endpoint=False) + dx / 2.0
    ys = np.linspace(y_min, y_max, grid_resolution, endpoint=False) + dy / 2.0

    xx, yy = np.meshgrid(xs, ys)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])   # shape (n_cells, 2)
    well_points = df[["x", "y"]].astype(float).to_numpy()     # shape (n_wells, 2)

    # squared distances, shape (n_cells, n_wells) — no sqrt needed for argmin
    dist_sq = ((grid_points[:, None, :] - well_points[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argmin(dist_sq, axis=1)

    return nearest, dx * dy


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_grid_zone_areas(
    df: pd.DataFrame,
    *,
    width: float | None = None,
    height: float | None = None,
    grid_resolution: int = 160,
) -> pd.Series:
    """Approximate each well's influence-zone area with a nearest-neighbour grid.

    The deposit rectangle is divided into ``grid_resolution²`` equal cells.
    Every cell is assigned to its spatially closest well (Voronoi approximation).
    The influence-zone area of well *i* is:

        S_i = count_of_cells_assigned_to_well_i × cell_area,   cell_area = dx × dy

    The sum of all zone areas equals the total deposit area (up to rounding).

    Parameters
    ----------
    df:
        DataFrame with at least ``x`` and ``y`` columns.
    width:
        Deposit width in metres.  When provided the x-axis spans ``[0, width]``.
        When ``None``, bounds are derived from well coordinates.
    height:
        Deposit height in metres.  When provided the y-axis spans ``[0, height]``.
    grid_resolution:
        Number of grid lines in each direction (total cells = ``grid_resolution²``).
        Higher values give more accurate zone areas at the cost of memory and time.
        Minimum allowed value is 10.

    Returns
    -------
    pd.Series
        Influence-zone area in m² for each well, indexed by ``df.index``, named
        ``zone_area_m2``.

    Raises
    ------
    ValueError
        If the DataFrame is empty or ``grid_resolution < 10``.
    """
    if len(df) == 0:
        raise ValueError("Cannot calculate zone areas for an empty dataset.")
    if grid_resolution < 10:
        raise ValueError("grid_resolution must be at least 10.")
    if df[["x", "y"]].isna().any(axis=None):
        raise ValueError(
            "Cannot calculate zone areas: 'x' or 'y' contains NaN values. "
            "Remove or fix wells with missing coordinates before calculating."
        )
    if grid_resolution ** 2 * len(df) > 20_000_000:
        raise ValueError(
            f"Grid resolution {grid_resolution} with {len(df)} wells would require "
            f"{grid_resolution ** 2 * len(df) // 1_000_000} M distance values — too large. "
            "Reduce grid_resolution or the number of wells."
        )

    x_min, x_max, y_min, y_max = _calculation_bounds(df, width, height)
    nearest, cell_area = _build_nearest_index(df, x_min, x_max, y_min, y_max, grid_resolution)

    area_by_position = np.bincount(nearest, minlength=len(df)) * cell_area
    return pd.Series(area_by_position, index=df.index, name="zone_area_m2").round(2)


def zone_assignment_map(
    df: pd.DataFrame,
    *,
    width: float | None = None,
    height: float | None = None,
    grid_resolution: int = 80,
) -> dict:
    """Build a 2-D zone-assignment grid for visualisation purposes.

    Each cell of the returned grid contains the positional index (0-based row
    position in *df*) of the nearest well.  This can be used to render a
    colour-coded influence-zone map in the dashboard by, e.g., mapping cell
    indices to well attributes such as ``estimated_reserve_kg``.

    The visualisation resolution (``grid_resolution``) is intentionally kept
    separate from the calculation resolution used in :func:`calculate_grid_zone_areas`
    so that a coarser grid can be rendered quickly without affecting accuracy.

    Parameters
    ----------
    df:
        DataFrame with at least ``x`` and ``y`` columns.
    width:
        Deposit width in metres (see :func:`calculate_grid_zone_areas`).
    height:
        Deposit height in metres (see :func:`calculate_grid_zone_areas`).
    grid_resolution:
        Number of grid cells in each direction for the *visualisation* grid.
        Defaults to 80 (6 400 cells) which renders quickly in Plotly.

    Returns
    -------
    dict with keys:
        - ``zone_grid``  : 2-D int array, shape ``(grid_resolution, grid_resolution)``,
          row-major (y first, then x), values are positional well indices.
        - ``xs``         : 1-D float array of cell-centre x-coordinates.
        - ``ys``         : 1-D float array of cell-centre y-coordinates.
        - ``x_min``, ``x_max``, ``y_min``, ``y_max`` : bounding box in metres.

    Raises
    ------
    ValueError
        If the DataFrame is empty.
    """
    if len(df) == 0:
        raise ValueError("Cannot build zone map for an empty dataset.")

    x_min, x_max, y_min, y_max = _calculation_bounds(df, width, height)

    dx = (x_max - x_min) / grid_resolution
    dy = (y_max - y_min) / grid_resolution
    xs = np.linspace(x_min, x_max, grid_resolution, endpoint=False) + dx / 2.0
    ys = np.linspace(y_min, y_max, grid_resolution, endpoint=False) + dy / 2.0

    nearest, _ = _build_nearest_index(df, x_min, x_max, y_min, y_max, grid_resolution)

    return {
        "zone_grid": nearest.reshape(grid_resolution, grid_resolution),
        "xs": xs,
        "ys": ys,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
    }


def calculate_reserves(
    df: pd.DataFrame,
    *,
    width: float | None = None,
    height: float | None = None,
    grid_resolution: int = 160,
) -> pd.DataFrame:
    """Compute all BURSHTIN-like thickness, zone, volume and reserve columns.

    Applies the complete BURSHTIN reserve-estimation formula chain to every row:

    .. code-block:: text

        overburden_thickness_m  = H0 - H1
        productive_thickness_m  = H1 - H2
        underlying_thickness_m  = H2 - H3
        zone_area_m2            = S_i  (nearest-neighbour grid)
        overburden_volume_m3    = V0_i = S_i × overburden_thickness_m
        productive_volume_m3    = V1_i = S_i × productive_thickness_m
        estimated_reserve_kg    = M_i  = V1_i × Q_i

    Rows with non-positive productive thickness receive ``NaN`` for
    ``productive_volume_m3`` and ``estimated_reserve_kg``.

    Parameters
    ----------
    df:
        Input DataFrame.  Must contain numeric columns: ``x``, ``y``, ``H0``,
        ``H1``, ``H2``, ``H3``, ``amber_content_kg_m3``.  Any non-numeric
        values in those columns are coerced to ``NaN``.
    width:
        Deposit width in metres (see :func:`calculate_grid_zone_areas`).
    height:
        Deposit height in metres (see :func:`calculate_grid_zone_areas`).
    grid_resolution:
        Zone-area grid resolution (see :func:`calculate_grid_zone_areas`).

    Returns
    -------
    pd.DataFrame
        A copy of *df* with the following additional or updated columns:
        ``overburden_thickness_m``, ``productive_thickness_m``,
        ``underlying_thickness_m``, ``is_valid_depth_order``,
        ``zone_area_m2``, ``overburden_volume_m3``,
        ``productive_volume_m3``, ``estimated_reserve_kg``.
    """
    result = df.copy()

    numeric_cols = ["x", "y", "H0", "H1", "H2", "H3", "amber_content_kg_m3"]
    for col in numeric_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    result["overburden_thickness_m"] = (result["H0"] - result["H1"]).round(2)
    result["productive_thickness_m"] = (result["H1"] - result["H2"]).round(2)
    result["underlying_thickness_m"] = (result["H2"] - result["H3"]).round(2)
    result["is_valid_depth_order"] = (
        (result["H0"] > result["H1"])
        & (result["H1"] > result["H2"])
        & (result["H2"] > result["H3"])
    ).astype(int)

    result["zone_area_m2"] = calculate_grid_zone_areas(
        result, width=width, height=height, grid_resolution=grid_resolution
    )

    # V0: overburden volume — rock volume above the amber-bearing layer
    result["overburden_volume_m3"] = (
        result["zone_area_m2"] * result["overburden_thickness_m"]
    ).round(2)

    # V1: productive volume — volume of the amber-bearing layer itself
    valid_thickness = result["productive_thickness_m"] > 0
    result["productive_volume_m3"] = np.where(
        valid_thickness,
        result["zone_area_m2"] * result["productive_thickness_m"],
        np.nan,
    )

    # M: estimated amber reserve
    result["estimated_reserve_kg"] = (
        result["productive_volume_m3"] * result["amber_content_kg_m3"]
    )

    result["productive_volume_m3"] = result["productive_volume_m3"].round(2)
    result["estimated_reserve_kg"] = result["estimated_reserve_kg"].round(2)

    return result


def reserve_summary(df: pd.DataFrame) -> dict[str, float]:
    """Compute aggregate reserve statistics from a processed DataFrame.

    Parameters
    ----------
    df:
        DataFrame returned by :func:`calculate_reserves`.  Missing columns
        are handled gracefully — their contribution to the summary is 0 (for
        sums) or ``NaN`` (for averages).

    Returns
    -------
    dict[str, float]
        Dictionary with the following keys:

        - ``well_count``                  — number of wells.
        - ``total_zone_area_m2``          — sum of all influence-zone areas (m²).
        - ``total_overburden_volume_m3``  — total V0 in m³.
        - ``total_productive_volume_m3``  — total V1 in m³.
        - ``total_estimated_reserve_kg``  — total estimated amber reserve in kg.
        - ``mean_amber_content_kg_m3``    — arithmetic mean of amber content (kg/m³).
    """
    def _safe_sum(col: str) -> float:
        series = df.get(col, pd.Series(dtype=float))
        return float(series.sum(skipna=True))

    def _safe_mean(col: str) -> float:
        series = df.get(col, pd.Series(dtype=float))
        return float(series.mean(skipna=True))

    return {
        "well_count": float(len(df)),
        "total_zone_area_m2": _safe_sum("zone_area_m2"),
        "total_overburden_volume_m3": _safe_sum("overburden_volume_m3"),
        "total_productive_volume_m3": _safe_sum("productive_volume_m3"),
        "total_estimated_reserve_kg": _safe_sum("estimated_reserve_kg"),
        "mean_amber_content_kg_m3": _safe_mean("amber_content_kg_m3"),
    }
