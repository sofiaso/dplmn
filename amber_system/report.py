"""Markdown report builder for the amber deposit analysis prototype.

The report captures the full pipeline output in one readable document:
dataset provenance, validation summary, all BURSHTIN-like reserve figures
(including V0 overburden volume), and the results of all four AI tasks.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from .reserves import reserve_summary


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 2) -> str:
    """Format a numeric value as a locale-style float string.

    Returns ``'n/a'`` for NaN, None, or un-parseable values.

    Parameters
    ----------
    value:
        The value to format.
    digits:
        Number of decimal places.

    Returns
    -------
    str
        Formatted string, e.g. ``'1,234,567.89'``.
    """
    try:
        if pd.isna(value):
            return "n/a"
        return f"{float(value):,.{digits}f}"
    except Exception:
        return str(value)


def _to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table.

    Parameters
    ----------
    df:
        Table to render.  All values are converted to strings via ``str()``.

    Returns
    -------
    str
        Multi-line Markdown table string, or ``'No rows available.'`` if
        *df* is empty.
    """
    if df.empty:
        return "No rows available."
    headers = [str(col) for col in df.columns]
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    rows = [
        "| " + " | ".join(str(row[col]) for col in df.columns) + " |"
        for _, row in df.iterrows()
    ]
    return "\n".join(
        ["| " + " | ".join(headers) + " |", separator] + rows
    )


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def _validation_summary(issues: pd.DataFrame | None) -> str:
    """Summarise validation issues as a single Markdown bullet.

    Parameters
    ----------
    issues:
        Issues DataFrame returned by :func:`validation.validate_dataframe`,
        or ``None`` if validation was not run.

    Returns
    -------
    str
        Markdown bullet line.
    """
    if issues is None or issues.empty:
        return "- Validation issues: none detected"
    critical = int((issues["severity"] == "critical").sum())
    warnings = int((issues["severity"] == "warning").sum())
    return f"- Validation issues: {critical} critical, {warnings} warnings"


def _evaluation_summary(anomaly_metrics: dict[str, float] | None) -> str:
    """Format the anomaly detection confusion-matrix metrics.

    Parameters
    ----------
    anomaly_metrics:
        Dict returned by :func:`ai.evaluate_against_labels`, containing
        ``tp``, ``fp``, ``fn``, ``tn``, ``precision``, ``recall``, ``f1``.

    Returns
    -------
    str
        Markdown bullet line or a note when metrics are unavailable.
    """
    if not anomaly_metrics:
        return "- Synthetic anomaly evaluation: not available for this dataset"
    m = anomaly_metrics
    return (
        "- Method: IsolationForest\n"
        "- Synthetic anomaly evaluation: "
        f"TP={int(m['tp'])}, FP={int(m['fp'])}, "
        f"FN={int(m['fn'])}, TN={int(m['tn'])}, "
        f"precision={m['precision']:.2f}, recall={m['recall']:.2f}, "
        f"F1={m.get('f1', 0.0):.2f}"
    )


def _clustering_summary(metrics: dict) -> str:
    """Format KMeans clustering metrics as Markdown bullets.

    Parameters
    ----------
    metrics:
        Dict returned by :func:`ai.run_clustering`.

    Returns
    -------
    str
        Multi-line Markdown bullet block.
    """
    if not metrics or metrics.get("method") in ("skipped", "fallback_single_cluster"):
        note = metrics.get("note", "Clustering was not run.") if metrics else "Clustering was not run."
        return f"- {note}"

    lines = [
        f"- Method: KMeans",
        f"- Clusters formed: {metrics.get('n_clusters', 'n/a')}",
    ]
    sil = metrics.get("silhouette_score")
    if sil is not None:
        lines.append(f"- Silhouette score: {sil:.3f}")
    sizes = metrics.get("cluster_sizes", {})
    if sizes:
        size_str = ", ".join(f"cluster {k}: {v} wells" for k, v in sorted(sizes.items()))
        lines.append(f"- Cluster sizes: {size_str}")
    return "\n".join(lines)


def _classification_summary(metrics: dict) -> str:
    """Format prospectivity classifier metrics as Markdown bullets.

    Parameters
    ----------
    metrics:
        Dict returned by :func:`ai.train_prospectivity_classifier`.

    Returns
    -------
    str
        Multi-line Markdown bullet block.
    """
    if not metrics or metrics.get("method") in ("skipped", "rule_based_fallback"):
        note = metrics.get("note", "Classification was not run.") if metrics else "Classification was not run."
        return f"- {note}"

    lines = [
        f"- Method: RandomForestClassifier",
        f"- Accuracy: {metrics.get('accuracy', 0.0):.3f}",
        f"- F1-macro: {metrics.get('f1_macro', 0.0):.3f}",
        f"- Precision-macro: {metrics.get('precision_macro', 0.0):.3f}",
        f"- Recall-macro: {metrics.get('recall_macro', 0.0):.3f}",
    ]
    if metrics.get("note"):
        lines.append(f"- Note: {metrics['note']}")
    importances = metrics.get("feature_importances", {})
    if importances:
        top = list(importances.items())[:4]
        imp_str = ", ".join(f"{k} ({v:.3f})" for k, v in top)
        lines.append(f"- Top features: {imp_str}")
    return "\n".join(lines)


def _regression_summary(metrics: dict) -> str:
    """Format amber content regressor metrics as Markdown bullets.

    Parameters
    ----------
    metrics:
        Dict returned by :func:`ai.train_amber_content_regressor`.

    Returns
    -------
    str
        Multi-line Markdown bullet block.
    """
    if not metrics or metrics.get("method") in ("skipped", "fallback_mean_prediction"):
        note = metrics.get("note", "Regression was not run.") if metrics else "Regression was not run."
        return f"- {note}"

    lines = [
        f"- Method: RandomForestRegressor",
        f"- MAE: {metrics.get('MAE', float('nan')):.4f} kg/m³",
        f"- RMSE: {metrics.get('RMSE', float('nan')):.4f} kg/m³",
        f"- R²: {metrics.get('R2', float('nan')):.4f}",
    ]
    if metrics.get("note"):
        lines.append(f"- Note: {metrics['note']}")
    importances = metrics.get("feature_importances", {})
    if importances:
        top = list(importances.items())[:4]
        imp_str = ", ".join(f"{k} ({v:.3f})" for k, v in top)
        lines.append(f"- Top features: {imp_str}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_markdown_report(
    df: pd.DataFrame,
    *,
    source: str,
    validation_issues: pd.DataFrame | None = None,
    ai_results: dict | None = None,
    generation_params: dict[str, Any] | None = None,
) -> str:
    """Assemble a complete Markdown analysis report from the pipeline outputs.

    The report contains:

    - Dataset provenance and validation summary.
    - Generation parameters (when synthetic data was used).
    - Full BURSHTIN reserve summary: V0 (overburden), V1 (productive), M (reserve).
    - All four AI task summaries: anomaly detection, clustering,
      classification, regression.
    - Top 10 prospective wells by estimated reserve.
    - Wells flagged for manual review (predicted anomalies).
    - Automatic interpretation note.

    Parameters
    ----------
    df:
        Fully enriched DataFrame (output of
        :func:`ai.run_full_ai_pipeline`).
    source:
        Human-readable description of the data source (e.g. ``'generated'``
        or ``'uploaded: wells.csv'``).
    validation_issues:
        Issues DataFrame from :func:`validation.validate_dataframe`, or
        ``None`` if validation was skipped.
    ai_results:
        Metrics dict returned by :func:`ai.run_full_ai_pipeline`.  Expected
        keys: ``anomaly_detection``, ``clustering``, ``classification``,
        ``regression``.  ``None`` produces placeholder text.
    generation_params:
        Dict of generator parameters (``n``, ``seed``, etc.) when the
        dataset was synthetically generated.  ``None`` suppresses that
        section.

    Returns
    -------
    str
        Complete Markdown document as a single string.
    """
    summary = reserve_summary(df)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    anomaly_count = int(
        pd.to_numeric(
            df.get("predicted_anomaly", pd.Series(dtype=int)), errors="coerce"
        ).fillna(0).sum()
    )
    invalid_depth = int(
        (
            pd.to_numeric(
                df.get("is_valid_depth_order", pd.Series(dtype=int)), errors="coerce"
            ).fillna(1) == 0
        ).sum()
    )

    # ---- generation parameters block ----------------------------------------
    params_text = (
        "\n".join(f"- `{k}`: {v}" for k, v in generation_params.items())
        if generation_params
        else "- Not applicable (real uploaded data)"
    )

    # ---- top 10 wells by reserve --------------------------------------------
    top_cols = [
        col for col in [
            "well_id", "x", "y",
            "amber_content_kg_m3",
            "productive_thickness_m",
            "overburden_thickness_m",
            "zone_area_m2",
            "overburden_volume_m3",
            "productive_volume_m3",
            "estimated_reserve_kg",
            "prospectivity_class_predicted",
            "cluster_id",
        ]
        if col in df.columns
    ]
    if "estimated_reserve_kg" in df.columns and top_cols:
        top_table = _to_markdown_table(
            df.sort_values("estimated_reserve_kg", ascending=False).head(10)[top_cols]
        )
    else:
        top_table = "Reserve calculation columns not available."

    # ---- anomaly table -------------------------------------------------------
    anomaly_cols = [
        col for col in [
            "well_id", "anomaly_score", "anomaly_type",
            "predicted_anomaly", "anomaly_explanation",
        ]
        if col in df.columns
    ]
    if "predicted_anomaly" in df.columns and anomaly_cols:
        flagged = df[
            pd.to_numeric(df["predicted_anomaly"], errors="coerce").fillna(0).astype(int) == 1
        ]
        if flagged.empty:
            anomaly_table = "No AI anomalies were detected."
        else:
            anomaly_table = _to_markdown_table(
                flagged.sort_values("anomaly_score", ascending=False).head(10)[anomaly_cols]
            )
    else:
        anomaly_table = "AI anomaly analysis was not run."

    # ---- AI metrics blocks ---------------------------------------------------
    ai = ai_results or {}
    anomaly_eval = _evaluation_summary(ai.get("anomaly_detection"))
    clustering_block = _clustering_summary(ai.get("clustering", {}))
    classification_block = _classification_summary(ai.get("classification", {}))
    regression_block = _regression_summary(ai.get("regression", {}))

    return f"""# Amber Deposit Analysis Report

Generated at: {generated_at}

## Dataset

- Source: {source}
- Wells: {int(summary["well_count"])}
{_validation_summary(validation_issues)}
- Invalid depth-order records: {invalid_depth}
- Predicted anomalies: {anomaly_count}

## Generation Parameters

{params_text}

## Reserve Summary

- Total influence-zone area:       {_fmt(summary["total_zone_area_m2"])} m²
- Total overburden volume (V0):    {_fmt(summary["total_overburden_volume_m3"])} m³
- Total productive volume (V1):    {_fmt(summary["total_productive_volume_m3"])} m³
- Estimated amber reserve (M):     {_fmt(summary["total_estimated_reserve_kg"])} kg
- Mean amber content:              {_fmt(summary["mean_amber_content_kg_m3"], 4)} kg/m³

## AI Analysis Results

### Anomaly Detection

{anomaly_eval}

### Clustering

{clustering_block}

### Prospectivity Classification

{classification_block}

### Amber Content Regression

{regression_block}

## Top 10 Prospective Wells

{top_table}

## Records Recommended For Manual Review

{anomaly_table}

## Automatic Interpretation

The system applied deterministic BURSHTIN-like reserve calculations first
(V0, V1, M for each well influence zone) and then layered four AI analyses:
anomaly screening, spatial clustering, prospectivity classification, and
amber content regression.

Records flagged as anomalous should not be rejected automatically. They
differ statistically from the central dataset profile and warrant manual
field verification. The classification and regression results are based on
synthetic labels and should be treated as indicative — accuracy improves as
real labelled data become available.
"""
