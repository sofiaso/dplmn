"""Synthetic input-data generator for an AI-assisted amber deposit analysis system.

Mathematical foundations
------------------------
- Spatial structure:    Gaussian Random Fields with Matérn covariance
                        (Chilès & Delfiner, 2012).
- Concentration model:  Log-normal distribution (Matheron, 1962).
- Compositional data:   Dirichlet distribution via Gamma decomposition.
- Terrain model:        GRF with smooth Matérn kernel (ν = 2.5) replacing
                        periodic sinusoidal functions.

Purpose
-------
This script generates **synthetic** exploration-well datasets that can be
used when real field data are unavailable or insufficient for repeatable
testing.  The generated data are not real geological measurements and must
not be presented as such.

The generator creates only input-level data plus AI training labels (see
Output below).  It does **not** calculate reserve-related quantities such
as zone areas, volumes, or estimated reserves — those are computed by the
calculation module after validation.

Supported AI tasks
------------------
1. Regression:          predict ``amber_content_kg_m3``.
2. Classification:      predict ``prospectivity_class`` (low / medium / high).
3. Anomaly detection:   flag rows where ``is_anomaly = 1``.
4. Clustering:          group wells by spatial and geological similarity.

CLI example
-----------
    python generator.py --n 150 --output data/generated_wells.csv --seed 42

References
----------
Chilès, J.-P., Delfiner, P. (2012). *Geostatistics: Modelling Spatial
    Uncertainty*. Wiley. https://doi.org/10.1002/9781118136188
Matheron, G. (1963). Principles of geostatistics.
    *Economic Geology*, 58(8), 1246–1266.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Covariance and random field generation
# ---------------------------------------------------------------------------

def matern_covariance(
    dist: np.ndarray,
    sigma: float,
    length_scale: float,
    nu: float = 1.5,
) -> np.ndarray:
    """Evaluate the Matérn covariance function at an array of distances.

    The Matérn covariance controls the spatial smoothness of the simulated
    geological field.  Three half-integer smoothness values are supported:

    - ν = 0.5 (exponential): roughest, continuous but not differentiable.
    - ν = 1.5: once differentiable (good for thin-layer geology).
    - ν = 2.5: twice differentiable (used for smooth terrain surfaces).

    Parameters
    ----------
    dist:
        Array of non-negative Euclidean distances h.
    sigma:
        Marginal standard deviation (σ).
    length_scale:
        Correlation length l; controls how quickly correlation decays.
    nu:
        Smoothness parameter ν.  Must be 0.5, 1.5, or 2.5.

    Returns
    -------
    np.ndarray
        Covariance values at the given distances, same shape as *dist*.

    Raises
    ------
    ValueError
        For unsupported ν values.
    """
    h = dist / length_scale
    if nu == 0.5:
        return sigma ** 2 * np.exp(-h)
    elif nu == 1.5:
        sqrt3_h = np.sqrt(3) * h
        return sigma ** 2 * (1 + sqrt3_h) * np.exp(-sqrt3_h)
    elif nu == 2.5:
        sqrt5_h = np.sqrt(5) * h
        return sigma ** 2 * (1 + sqrt5_h + 5 * h ** 2 / 3) * np.exp(-sqrt5_h)
    else:
        raise ValueError("Unsupported nu value. Use 0.5, 1.5, or 2.5.")


def generate_grf(
    rng: np.random.Generator,
    x: np.ndarray,
    y: np.ndarray,
    sigma: float,
    length_scale: float,
    nu: float = 1.5,
) -> np.ndarray:
    """Generate a realisation of a Gaussian Random Field at given coordinates.

    The field is constructed via Cholesky decomposition of the Matérn
    covariance matrix:

        C = L Lᵀ,   Z = L ε,   ε ~ N(0, I)

    A small jitter (10⁻⁶ σ²) is added to the diagonal before factorisation
    to ensure numerical positive-definiteness for near-duplicate coordinates.

    Parameters
    ----------
    rng:
        NumPy random generator instance.
    x, y:
        1-D coordinate arrays of length n (in metres).
    sigma:
        Marginal standard deviation of the field.
    length_scale:
        Correlation length parameter for the Matérn kernel.
    nu:
        Matérn smoothness (0.5, 1.5, or 2.5).

    Returns
    -------
    np.ndarray
        1-D array of n GRF realisations, one per input coordinate pair.
    """
    n = len(x)
    coords = np.column_stack([x, y])
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))

    C = matern_covariance(dist, sigma, length_scale, nu)
    C += 1e-6 * sigma ** 2 * np.eye(n)  # numerical jitter for stability
    L = np.linalg.cholesky(C)
    return L @ rng.standard_normal(n)


def robust_minmax_scale(
    value: np.ndarray,
    lower_q: float = 0.05,
    upper_q: float = 0.95,
) -> np.ndarray:
    """Scale an array to approximately [0, 1] using quantile-based min-max normalisation.

    The 5th and 95th percentile quantiles are used as the reference min and max
    to make the scaling robust against extreme outliers.  Values outside the
    quantile range are clipped to [0, 1].

    Parameters
    ----------
    value:
        Input 1-D array.
    lower_q:
        Lower quantile (fraction in [0, 1]) used as the minimum reference.
    upper_q:
        Upper quantile (fraction in [0, 1]) used as the maximum reference.

    Returns
    -------
    np.ndarray
        Scaled array in [0, 1]; returns an array of 0.5 if the range is
        degenerate (all values equal).
    """
    low = np.quantile(value, lower_q)
    high = np.quantile(value, upper_q)
    if high - low < 1e-9:
        return np.full_like(value, 0.5)
    return np.clip((value - low) / (high - low), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Coordinate generation
# ---------------------------------------------------------------------------

def make_clustered_coordinates(
    rng: np.random.Generator,
    n: int,
    width: float,
    height: float,
    clustered_share: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Generate spatially clustered well coordinates.

    65–85 % of wells are drawn from Gaussian clusters around 2–5 randomly
    placed exploration centres.  The remaining 15–35 % are placed uniformly
    across the deposit to represent reconnaissance wells.  All coordinates
    are clipped to the deposit rectangle.

    Parameters
    ----------
    rng:
        NumPy random generator instance.
    n:
        Total number of wells to generate.
    width:
        Deposit width in metres (x-axis upper bound).
    height:
        Deposit height in metres (y-axis upper bound).
    clustered_share:
        Fraction of wells to place in clusters.  When ``None``, drawn
        uniformly from [0.65, 0.85].

    Returns
    -------
    tuple[np.ndarray, np.ndarray, float]
        ``(x, y, effective_clustered_share)`` where x and y are 1-D arrays
        of length n and the third element is the realised cluster fraction.
    """
    cluster_count = int(rng.integers(2, 6))
    cluster_centers = np.column_stack([
        rng.uniform(0.15 * width, 0.85 * width, size=cluster_count),
        rng.uniform(0.15 * height, 0.85 * height, size=cluster_count),
    ])
    cluster_sigma_x = rng.uniform(0.05 * width, 0.18 * width, size=cluster_count)
    cluster_sigma_y = rng.uniform(0.05 * height, 0.18 * height, size=cluster_count)

    if clustered_share is None:
        clustered_share = float(rng.uniform(0.65, 0.85))

    n_clustered = min(max(int(round(n * clustered_share)), 1), n - 1)
    n_uniform = n - n_clustered

    cluster_ids = rng.integers(0, cluster_count, size=n_clustered)
    clustered_x = (
        cluster_centers[cluster_ids, 0]
        + rng.normal(0, 1, size=n_clustered) * cluster_sigma_x[cluster_ids]
    )
    clustered_y = (
        cluster_centers[cluster_ids, 1]
        + rng.normal(0, 1, size=n_clustered) * cluster_sigma_y[cluster_ids]
    )

    uniform_x = rng.uniform(0, width, size=n_uniform)
    uniform_y = rng.uniform(0, height, size=n_uniform)

    x = np.clip(np.concatenate([clustered_x, uniform_x]), 0, width)
    y = np.clip(np.concatenate([clustered_y, uniform_y]), 0, height)

    order = rng.permutation(n)
    return x[order], y[order], clustered_share


# ---------------------------------------------------------------------------
# Geological field generation
# ---------------------------------------------------------------------------

def generate_terrain(
    rng: np.random.Generator,
    x: np.ndarray,
    y: np.ndarray,
    width: float,
    height: float,
) -> np.ndarray:
    """Model surface elevation H0 with a smooth linear trend plus GRF perturbation.

    The trend increases slightly from west to east and south to north,
    consistent with a gently sloping terrain.  The GRF perturbation uses a
    smooth Matérn kernel (ν = 2.5) to simulate realistic topographic variation.

    Parameters
    ----------
    rng:
        NumPy random generator.
    x, y:
        Well coordinate arrays in metres.
    width, height:
        Deposit dimensions used to normalise the trend.

    Returns
    -------
    np.ndarray
        Surface elevation H0 in metres.
    """
    trend = 150 + 25 * (x / width) + 18 * (y / height)
    perturbation = generate_grf(rng, x, y, sigma=6.0, length_scale=350.0, nu=2.5)
    return trend + perturbation


def generate_geological_potential(
    rng: np.random.Generator,
    x: np.ndarray,
    y: np.ndarray,
    width: float,
    height: float,
) -> np.ndarray:
    """Generate a spatially correlated geological potential field in [0, 1].

    The potential field is a normalised GRF that represents the spatial
    variability of amber deposit quality.  High values correspond to more
    productive zones; low values to barren or marginal zones.

    Parameters
    ----------
    rng:
        NumPy random generator.
    x, y:
        Well coordinate arrays in metres.
    width, height:
        Deposit dimensions (used to scale the correlation length).

    Returns
    -------
    np.ndarray
        Potential values in [0, 1], length n.
    """
    corr_length = float(rng.uniform(0.20, 0.35) * min(width, height))
    raw_field = generate_grf(rng, x, y, sigma=1.0, length_scale=corr_length, nu=1.5)
    return robust_minmax_scale(raw_field, 0.05, 0.95)


# ---------------------------------------------------------------------------
# Material property generation
# ---------------------------------------------------------------------------

def dirichlet_composition(
    rng: np.random.Generator,
    potential: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate sand, clay and silt fractions via a Dirichlet-like model.

    The Dirichlet distribution is constructed from Gamma-distributed
    components:

        X_i ~ Gamma(α_i, 1),   p_i = X_i / ΣX

    The shape parameters α_i depend on geological potential so that
    higher-potential zones have a higher sand fraction (better drainage)
    and lower-potential zones have a higher clay fraction.

    The silt fraction in the returned DataFrame is stored as
    ``100 - round(sand) - round(clay)`` rather than the raw Gamma-derived
    value.  This guarantees exact integer composition (sand + clay + silt
    = 100 %) after rounding to 2 decimal places, which is the physically
    correct constraint.

    Parameters
    ----------
    rng:
        NumPy random generator.
    potential:
        Geological potential array in [0, 1], length n.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(sand_pct, clay_pct, silt_pct)`` — percentages summing to 100.
        Values are unrounded here; the caller decides on rounding precision.
    """
    n = len(potential)
    alpha_sand = 5.5 + 2.0 * potential          # richer zones → more sand
    alpha_clay = 2.0 + 2.5 * (1 - potential)    # poorer zones → more clay
    alpha_silt = 1.5 + 0.5 * rng.uniform(0.8, 1.2, size=n)  # background component

    gamma_sand = rng.gamma(alpha_sand, scale=1.0, size=n)
    gamma_clay = rng.gamma(alpha_clay, scale=1.0, size=n)
    gamma_silt = rng.gamma(alpha_silt, scale=1.0, size=n)

    total = gamma_sand + gamma_clay + gamma_silt
    return (
        100.0 * gamma_sand / total,
        100.0 * gamma_clay / total,
        100.0 * gamma_silt / total,
    )


def lognormal_amber_content(
    rng: np.random.Generator,
    potential: np.ndarray,
    productive_thickness: np.ndarray,
) -> np.ndarray:
    """Simulate amber content with a log-normal spatial model.

    Log-normal distribution keeps all values strictly positive and produces
    a right-skewed distribution (many low-content wells, few very high-content
    wells), which is characteristic of trace mineral deposits.

    The model is:

        ln(C) = β₀ + β₁ × potential + β₂ × ln(thickness) + ε,   ε ~ N(0, σ²)

    Parameters
    ----------
    rng:
        NumPy random generator.
    potential:
        Geological potential in [0, 1].
    productive_thickness:
        Productive layer thickness in metres (clipped to ≥ 1 for the log).

    Returns
    -------
    np.ndarray
        Amber content in kg/m³ (strictly positive).
    """
    beta0, beta1, beta2, sigma = -2.5, 2.0, 0.3, 0.28
    log_content = (
        beta0
        + beta1 * potential
        + beta2 * np.log(np.clip(productive_thickness, 1.0, None))
        + rng.normal(0, sigma, size=len(potential))
    )
    return np.exp(log_content)


def assign_prospectivity_class(
    score: pd.Series,
    rng: np.random.Generator,
) -> pd.Series:
    """Assign prospectivity class labels based on randomised quantile thresholds.

    The thresholds are drawn from narrow uniform ranges to introduce slight
    variation between different dataset seeds:

    - ``'low'``   : score ≤ quantile(score, q_low),  q_low  ∈ [0.33, 0.45].
    - ``'high'``  : score ≥ quantile(score, q_high), q_high ∈ [0.70, 0.82].
    - ``'medium'``: everything in between.

    Parameters
    ----------
    score:
        Continuous prospectivity score Series in [0, 1].
    rng:
        NumPy random generator (used to draw the quantile thresholds).

    Returns
    -------
    pd.Series
        String Series with values ``'low'``, ``'medium'``, or ``'high'``,
        same index as *score*.
    """
    low_q = float(rng.uniform(0.33, 0.45))
    high_q = float(rng.uniform(0.70, 0.82))

    low_thr = score.quantile(low_q)
    high_thr = score.quantile(high_q)

    labels = pd.Series("medium", index=score.index, dtype="object")
    labels[score <= low_thr] = "low"
    labels[score >= high_thr] = "high"
    return labels


# Backward-compatible alias for early notebooks that imported the typo spelling.
assigne_prospectivity_class = assign_prospectivity_class


# ---------------------------------------------------------------------------
# Main generation pipeline
# ---------------------------------------------------------------------------

def generate_amber_input_dataset(
    n: int,
    seed: int = 42,
    width: float = 1200.0,
    height: float = 900.0,
    anomaly_rate: float = 0.05,
) -> pd.DataFrame:
    """Generate a complete synthetic exploration-well dataset.

    The pipeline:

    1. Generate spatially clustered well coordinates.
    2. Compute a spatially correlated geological potential field.
    3. Model surface elevation H0 with a smooth GRF trend.
    4. Generate layer thicknesses from potential-dependent normal distributions.
    5. Compute H1, H2, H3 from H0 and thicknesses (guarantees valid depth order
       for clean rows).
    6. Generate amber content with a log-normal spatial model.
    7. Generate soil composition (sand / clay / silt) via Dirichlet model.
    8. Compute a synthetic prospectivity score and assign class labels.
    9. Inject controlled anomalies into a fraction of rows.
    10. Compute derived thickness and validity columns.

    Parameters
    ----------
    n:
        Number of wells to generate.  Minimum is 10.
    seed:
        Random seed for full reproducibility.
    width:
        Deposit width in metres (x-axis extent).
    height:
        Deposit height in metres (y-axis extent).
    anomaly_rate:
        Fraction of rows to receive injected anomalies.  Must be in [0, 0.20).
        Pass 0 to generate a clean dataset with no anomalies.

    Returns
    -------
    pd.DataFrame
        Dataset with 22 columns (see module docstring or generating-data.md).

    Raises
    ------
    ValueError
        If ``n < 10`` or ``anomaly_rate`` is outside [0, 0.20).
    """
    if n < 10:
        raise ValueError("n must be at least 10 to generate a meaningful dataset.")
    if not (0 <= anomaly_rate < 0.20):
        raise ValueError("anomaly_rate must be in [0, 0.20).")

    rng = np.random.default_rng(seed)

    x, y, _ = make_clustered_coordinates(rng, n, width, height)
    potential = generate_geological_potential(rng, x, y, width, height)

    H0 = generate_terrain(rng, x, y, width, height)

    overburden_thickness = np.clip(rng.normal(8.5 - 2.0 * potential, 1.4, n), 3.0, 15.0)
    productive_thickness = np.clip(rng.normal(2.0 + 4.8 * potential, 0.7, n), 0.4, 9.5)
    underlying_thickness = np.clip(rng.normal(2.0 + 1.0 * (1 - potential), 0.5, n), 0.5, 5.0)

    H1 = H0 - overburden_thickness
    H2 = H1 - productive_thickness
    H3 = H2 - underlying_thickness

    amber_content_kg_m3 = lognormal_amber_content(rng, potential, productive_thickness)

    sand_pct, clay_pct, silt_pct = dirichlet_composition(rng, potential)

    moisture_percent = np.clip(rng.normal(18 + 7 * potential, 3.0, n), 6, 38)
    rock_density_t_m3 = np.clip(rng.normal(1.70 - 0.12 * clay_pct / 30, 0.06, n), 1.45, 2.05)
    sample_mass_kg = np.clip(rng.normal(12 + 5 * productive_thickness, 3.0, n), 4, 70)

    norm_content = robust_minmax_scale(amber_content_kg_m3)
    norm_thickness = robust_minmax_scale(productive_thickness)
    norm_sample = robust_minmax_scale(sample_mass_kg)
    prospectivity_score = 0.55 * norm_content + 0.30 * norm_thickness + 0.15 * norm_sample

    # Round sand and clay first; silt is the residual to guarantee sum = 100 %.
    sand_r = sand_pct.round(2)
    clay_r = clay_pct.round(2)
    silt_r = np.clip((100.0 - sand_r - clay_r).round(2), 0.0, None)

    df = pd.DataFrame({
        "well_id": np.arange(1, n + 1),
        "x": x.round(2),
        "y": y.round(2),
        "H0": H0.round(2),
        "H1": H1.round(2),
        "H2": H2.round(2),
        "H3": H3.round(2),
        "amber_content_kg_m3": amber_content_kg_m3.round(4),
        "rock_density_t_m3": rock_density_t_m3.round(3),
        "moisture_percent": moisture_percent.round(2),
        "sand_content_percent": sand_r,
        "clay_content_percent": clay_r,
        "silt_content_percent": silt_r,
        "sample_mass_kg": sample_mass_kg.round(2),
        "prospectivity_score": prospectivity_score.round(4),
    })

    df["prospectivity_class"] = assign_prospectivity_class(df["prospectivity_score"], rng)
    df["is_anomaly"] = 0
    df["anomaly_type"] = "none"

    # ---- anomaly injection -----------------------------------------------
    anomaly_count = max(1, int(n * anomaly_rate)) if anomaly_rate > 0 else 0
    if anomaly_count > 0:
        anomaly_indices = rng.choice(df.index, size=anomaly_count, replace=False)
        df.loc[anomaly_indices, "is_anomaly"] = 1

        anomaly_types = [
            "very_high_content", "very_low_content", "unusual_depth",
            "thin_layer", "broken_depth_order", "coordinate_outlier",
            "unusual_sample_mass",
        ]
        for idx in anomaly_indices:
            atype = str(rng.choice(anomaly_types))
            df.loc[idx, "anomaly_type"] = atype

            if atype == "very_high_content":
                df.loc[idx, "amber_content_kg_m3"] = round(float(rng.uniform(2.8, 5.0)), 4)
            elif atype == "very_low_content":
                df.loc[idx, "amber_content_kg_m3"] = round(float(rng.uniform(0.0, 0.005)), 4)
            elif atype == "unusual_depth":
                shift = float(rng.uniform(12, 25))
                df.loc[idx, ["H1", "H2", "H3"]] -= shift
            elif atype == "thin_layer":
                h1 = float(df.loc[idx, "H1"])
                df.loc[idx, "H2"] = round(h1 - float(rng.uniform(0.05, 0.20)), 2)
                df.loc[idx, "H3"] = round(float(df.loc[idx, "H2"]) - float(rng.uniform(0.7, 2.0)), 2)
            elif atype == "broken_depth_order":
                h1 = float(df.loc[idx, "H1"])
                df.loc[idx, "H2"] = round(h1 + float(rng.uniform(0.5, 3.0)), 2)
            elif atype == "coordinate_outlier":
                df.loc[idx, "x"] = round(float(rng.uniform(width * 1.03, width * 1.18)), 2)
                df.loc[idx, "y"] = round(float(rng.uniform(height * 1.03, height * 1.18)), 2)
            elif atype == "unusual_sample_mass":
                df.loc[idx, "sample_mass_kg"] = round(float(rng.uniform(80, 130)), 2)

    # ---- derived validity columns ----------------------------------------
    df["productive_thickness_m"] = (df["H1"] - df["H2"]).round(2)
    df["overburden_thickness_m"] = (df["H0"] - df["H1"]).round(2)
    df["underlying_thickness_m"] = (df["H2"] - df["H3"]).round(2)
    df["is_valid_depth_order"] = (
        (df["H0"] > df["H1"]) & (df["H1"] > df["H2"]) & (df["H2"] > df["H3"])
    ).astype(int)

    column_order = [
        "well_id", "x", "y", "H0", "H1", "H2", "H3",
        "amber_content_kg_m3", "rock_density_t_m3", "moisture_percent",
        "sand_content_percent", "clay_content_percent", "silt_content_percent",
        "sample_mass_kg", "prospectivity_score", "prospectivity_class",
        "is_anomaly", "anomaly_type",
        "productive_thickness_m", "overburden_thickness_m",
        "underlying_thickness_m", "is_valid_depth_order",
    ]
    return df[column_order]


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def save_dataset(df: pd.DataFrame, output_path: str) -> None:
    """Save a dataset DataFrame to CSV or Excel.

    The parent directories are created automatically if they do not exist.

    Parameters
    ----------
    df:
        DataFrame to save.
    output_path:
        Destination file path.  The extension determines the format:
        ``.csv`` → UTF-8 CSV without index;
        ``.xlsx`` / ``.xls`` → Excel workbook without index.

    Raises
    ------
    ValueError
        For unsupported file extensions.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False, encoding="utf-8")
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(path, index=False)
    else:
        raise ValueError("Unsupported file format. Use .csv, .xlsx, or .xls.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    """Define and parse command-line arguments for the generator script.

    Returns
    -------
    argparse.Namespace
        Parsed argument values.
    """
    parser = argparse.ArgumentParser(
        description="Generate synthetic input data for AI-assisted amber deposit analysis."
    )
    parser.add_argument(
        "--n", type=int, default=150,
        help="Number of wells to generate (default: 150)"
    )
    parser.add_argument(
        "--output", type=str, default="data/generated_wells.csv",
        help="Output file path (default: data/generated_wells.csv)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--width", type=float, default=1200.0,
        help="Deposit width in metres (default: 1200.0)"
    )
    parser.add_argument(
        "--height", type=float, default=900.0,
        help="Deposit height in metres (default: 900.0)"
    )
    parser.add_argument(
        "--anomaly-rate", "--anomaly_rate", dest="anomaly_rate",
        type=float, default=0.05,
        help="Fraction of anomalous records to inject (default: 0.05)"
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point: generate a dataset and print a brief summary."""
    args = parse_arguments()
    df = generate_amber_input_dataset(
        n=args.n,
        seed=args.seed,
        width=args.width,
        height=args.height,
        anomaly_rate=args.anomaly_rate,
    )
    save_dataset(df, args.output)

    print(f"Generated {len(df)} wells → {args.output}")
    print(f"\nConcentration model : log-normal")
    print(f"Composition model   : Dirichlet (sand + clay + silt = 100 %)")
    print("\nProspectivity class distribution:")
    print(df["prospectivity_class"].value_counts().to_string())
    print("\nAnomalies:")
    print(df["is_anomaly"].value_counts().rename(index={0: "normal", 1: "anomaly"}).to_string())
    print(f"\nDepth-order violations : {(df['is_valid_depth_order'] == 0).sum()}")
    print("\nAmber content statistics (kg/m³):")
    print(
        f"  mean={df['amber_content_kg_m3'].mean():.3f}, "
        f"median={df['amber_content_kg_m3'].median():.3f}, "
        f"std={df['amber_content_kg_m3'].std():.3f}"
    )
    print("\nComposition check (should all be 100.0):")
    comp = df["sand_content_percent"] + df["clay_content_percent"] + df["silt_content_percent"]
    print(f"  min={comp.min():.2f}, max={comp.max():.2f}, mean={comp.mean():.2f}")
    print("\nFirst rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
