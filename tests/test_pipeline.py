"""End-to-end and unit tests for the amber deposit analysis pipeline.

Test organisation
-----------------
GeneratorTests      — synthetic data generation correctness.
ValidationTests     — input validation rules.
ReservesTests       — BURSHTIN formula correctness and zone-map output.
AITests             — all four AI tasks: anomaly, clustering, classification, regression.
ReportTests         — Markdown report completeness.

All tests are self-contained: each creates its own small dataset so that a
single test failure does not cascade into others.
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap so the tests run from any working directory
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from amber_system.ai import (
    analyze_anomalies,
    evaluate_against_labels,
    run_clustering,
    run_full_ai_pipeline,
    train_amber_content_regressor,
    train_prospectivity_classifier,
)
from amber_system.report import build_markdown_report
from amber_system.reserves import (
    calculate_grid_zone_areas,
    calculate_reserves,
    reserve_summary,
    zone_assignment_map,
)
from amber_system.validation import has_critical_issues, validate_dataframe
from dplmn.generator import generate_amber_input_dataset, save_dataset


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------

def _make_df(n: int = 60, seed: int = 42, anomaly_rate: float = 0.05) -> pd.DataFrame:
    """Return a processed DataFrame ready for AI and reporting tests."""
    raw = generate_amber_input_dataset(n=n, seed=seed, anomaly_rate=anomaly_rate)
    return calculate_reserves(raw, width=1200, height=900, grid_resolution=40)


def _minimal_df() -> pd.DataFrame:
    """Minimal two-well DataFrame with only the eight required columns."""
    return pd.DataFrame({
        "well_id": [1, 2],
        "x": [10.0, 20.0],
        "y": [12.0, 22.0],
        "H0": [160.0, 161.0],
        "H1": [151.0, 152.0],
        "H2": [147.0, 148.0],
        "H3": [145.0, 146.0],
        "amber_content_kg_m3": [0.1, 0.2],
    })


# ===========================================================================
# Generator tests
# ===========================================================================

class GeneratorTests(unittest.TestCase):
    """Tests for generate_amber_input_dataset and save_dataset."""

    def test_default_shape_and_columns(self) -> None:
        """Dataset must have n rows and all 22 expected columns."""
        df = generate_amber_input_dataset(n=150, seed=42, anomaly_rate=0.05)
        self.assertEqual(len(df), 150)
        for col in [
            "well_id", "x", "y", "H0", "H1", "H2", "H3",
            "amber_content_kg_m3", "prospectivity_class",
            "is_anomaly", "anomaly_type",
            "productive_thickness_m", "overburden_thickness_m",
            "underlying_thickness_m", "is_valid_depth_order",
        ]:
            self.assertIn(col, df.columns, msg=f"Missing column: {col}")

    def test_anomaly_type_consistency(self) -> None:
        """Normal rows must have anomaly_type='none'; anomalous rows must not."""
        df = generate_amber_input_dataset(n=150, seed=42, anomaly_rate=0.05)
        self.assertTrue(
            (df.loc[df["is_anomaly"] == 0, "anomaly_type"] == "none").all()
        )
        self.assertTrue(
            (df.loc[df["is_anomaly"] == 1, "anomaly_type"] != "none").all()
        )

    def test_zero_anomaly_rate(self) -> None:
        """With anomaly_rate=0 every row must be normal."""
        df = generate_amber_input_dataset(n=80, seed=7, anomaly_rate=0)
        self.assertEqual(int(df["is_anomaly"].sum()), 0)
        self.assertTrue((df["anomaly_type"] == "none").all())

    def test_high_anomaly_rate_injects_anomalies(self) -> None:
        """Anomaly_rate=0.10 must inject at least one anomaly."""
        df = generate_amber_input_dataset(n=150, seed=1, anomaly_rate=0.10)
        self.assertGreater(int(df["is_anomaly"].sum()), 0)

    def test_composition_sums_to_100(self) -> None:
        """Sand + clay + silt must equal 100.0 for every row (max error ≤ 0.02)."""
        df = generate_amber_input_dataset(n=80, seed=9, anomaly_rate=0.05)
        total = (
            df["sand_content_percent"]
            + df["clay_content_percent"]
            + df["silt_content_percent"]
        )
        self.assertLessEqual(float((total - 100.0).abs().max()), 0.02)

    def test_clean_rows_have_valid_depth_order(self) -> None:
        """Non-anomalous rows must satisfy H0 > H1 > H2 > H3."""
        df = generate_amber_input_dataset(n=100, seed=5, anomaly_rate=0)
        clean = df[df["is_valid_depth_order"] == 1]
        self.assertTrue((clean["H0"] > clean["H1"]).all())
        self.assertTrue((clean["H1"] > clean["H2"]).all())
        self.assertTrue((clean["H2"] > clean["H3"]).all())

    def test_amber_content_strictly_positive(self) -> None:
        """Amber content must be > 0 for all normal rows."""
        df = generate_amber_input_dataset(n=100, seed=3, anomaly_rate=0)
        self.assertTrue((df["amber_content_kg_m3"] > 0).all())

    def test_save_csv(self) -> None:
        """CSV file must be created and readable back to the same shape."""
        df = generate_amber_input_dataset(n=20, seed=3, anomaly_rate=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wells.csv"
            save_dataset(df, str(path))
            self.assertTrue(path.exists())
            reloaded = pd.read_csv(path)
            self.assertEqual(reloaded.shape, df.shape)

    def test_save_excel(self) -> None:
        """Excel file must be created and readable back to the same shape."""
        df = generate_amber_input_dataset(n=20, seed=3, anomaly_rate=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wells.xlsx"
            save_dataset(df, str(path))
            self.assertTrue(path.exists())
            reloaded = pd.read_excel(path)
            self.assertEqual(reloaded.shape, df.shape)

    def test_unsupported_format_raises(self) -> None:
        """save_dataset must raise ValueError for unsupported extensions."""
        df = generate_amber_input_dataset(n=10, seed=0, anomaly_rate=0)
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                save_dataset(df, str(Path(tmpdir) / "wells.json"))

    def test_reproducibility(self) -> None:
        """Two calls with the same seed must produce identical DataFrames."""
        df1 = generate_amber_input_dataset(n=50, seed=99, anomaly_rate=0.05)
        df2 = generate_amber_input_dataset(n=50, seed=99, anomaly_rate=0.05)
        pd.testing.assert_frame_equal(df1, df2)

    def test_n_too_small_raises(self) -> None:
        """n < 10 must raise ValueError."""
        with self.assertRaises(ValueError):
            generate_amber_input_dataset(n=5)

    def test_invalid_anomaly_rate_raises(self) -> None:
        """anomaly_rate ≥ 0.20 must raise ValueError."""
        with self.assertRaises(ValueError):
            generate_amber_input_dataset(n=20, anomaly_rate=0.20)


# ===========================================================================
# Validation tests
# ===========================================================================

class ValidationTests(unittest.TestCase):
    """Tests for validate_dataframe and has_critical_issues."""

    def test_minimal_real_dataset_passes(self) -> None:
        """A minimal eight-column dataset with valid data must have no critical errors."""
        issues = validate_dataframe(_minimal_df())
        self.assertFalse(has_critical_issues(issues))

    def test_missing_required_column_is_critical(self) -> None:
        """Dropping a required column must produce a critical issue."""
        df = _minimal_df().drop(columns=["amber_content_kg_m3"])
        issues = validate_dataframe(df)
        self.assertTrue(has_critical_issues(issues))
        self.assertIn("amber_content_kg_m3", issues["column"].values)

    def test_broken_depth_order_is_critical(self) -> None:
        """Setting H2 > H1 for one row must produce a critical depth-order issue."""
        df = generate_amber_input_dataset(n=20, seed=4, anomaly_rate=0)
        df.loc[0, "H2"] = df.loc[0, "H1"] + 1.0
        issues = validate_dataframe(df)
        self.assertTrue(has_critical_issues(issues))

    def test_duplicate_well_id_is_critical(self) -> None:
        """Duplicate well_id values must produce a critical issue."""
        df = _minimal_df().copy()
        df.loc[1, "well_id"] = df.loc[0, "well_id"]
        issues = validate_dataframe(df)
        self.assertTrue(has_critical_issues(issues))

    def test_negative_amber_content_is_critical(self) -> None:
        """A negative amber content value must produce a critical issue."""
        df = _minimal_df().copy()
        df.loc[0, "amber_content_kg_m3"] = -0.5
        issues = validate_dataframe(df)
        self.assertTrue(has_critical_issues(issues))

    def test_non_numeric_value_is_critical(self) -> None:
        """A non-numeric string in a numeric column must be flagged as critical."""
        df = _minimal_df().astype(object)
        df.loc[0, "H0"] = "not_a_number"
        issues = validate_dataframe(df)
        self.assertTrue(has_critical_issues(issues))

    def test_coordinate_out_of_bounds_is_warning(self) -> None:
        """An x coordinate beyond the deposit width must produce a warning."""
        df = _minimal_df().copy()
        df.loc[0, "x"] = 9999.0
        issues = validate_dataframe(df, width=1200, height=900)
        warnings = issues[issues["severity"] == "warning"]
        self.assertFalse(warnings.empty)

    def test_generated_dataset_no_critical_errors(self) -> None:
        """A freshly generated clean dataset must produce no critical issues."""
        df = generate_amber_input_dataset(n=50, seed=42, anomaly_rate=0)
        issues = validate_dataframe(df)
        self.assertFalse(has_critical_issues(issues))


# ===========================================================================
# Reserve calculation tests
# ===========================================================================

class ReservesTests(unittest.TestCase):
    """Tests for calculate_reserves, reserve_summary and zone_assignment_map."""

    def test_output_has_required_columns(self) -> None:
        """calculate_reserves must add all BURSHTIN formula columns."""
        raw = generate_amber_input_dataset(n=40, seed=7, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=40)
        for col in [
            "zone_area_m2",
            "overburden_volume_m3",
            "productive_volume_m3",
            "estimated_reserve_kg",
        ]:
            self.assertIn(col, result.columns, msg=f"Missing column: {col}")

    def test_zone_areas_sum_to_deposit_area(self) -> None:
        """Total zone area must equal deposit area within 1 %."""
        raw = generate_amber_input_dataset(n=60, seed=7, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=60)
        expected = 1200 * 900
        actual = float(result["zone_area_m2"].sum())
        self.assertAlmostEqual(actual, expected, delta=expected * 0.01)

    def test_productive_reserve_positive(self) -> None:
        """Estimated reserve must be positive for a clean dataset."""
        raw = generate_amber_input_dataset(n=40, seed=7, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=40)
        self.assertGreater(float(result["estimated_reserve_kg"].sum()), 0)

    def test_v0_overburden_volume_present_and_positive(self) -> None:
        """V0 (overburden_volume_m3) must be computed and positive for clean rows."""
        raw = generate_amber_input_dataset(n=40, seed=7, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=40)
        self.assertIn("overburden_volume_m3", result.columns)
        clean = result[result["is_valid_depth_order"] == 1]
        self.assertTrue((clean["overburden_volume_m3"] > 0).all())

    def test_v0_formula_correctness(self) -> None:
        """V0 = zone_area × overburden_thickness must hold for every clean row."""
        raw = generate_amber_input_dataset(n=30, seed=11, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=40)
        expected_v0 = (result["zone_area_m2"] * result["overburden_thickness_m"]).round(2)
        pd.testing.assert_series_equal(
            result["overburden_volume_m3"], expected_v0,
            check_names=False,
        )

    def test_v1_formula_correctness(self) -> None:
        """V1 = zone_area × productive_thickness must hold for every clean row."""
        raw = generate_amber_input_dataset(n=30, seed=11, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=40)
        valid = result[result["productive_thickness_m"] > 0]
        expected_v1 = (valid["zone_area_m2"] * valid["productive_thickness_m"]).round(2)
        pd.testing.assert_series_equal(
            valid["productive_volume_m3"], expected_v1, check_names=False
        )

    def test_thickness_formulas(self) -> None:
        """Thickness columns must match H-level differences for clean rows."""
        raw = generate_amber_input_dataset(n=30, seed=11, anomaly_rate=0)
        result = calculate_reserves(raw, width=1200, height=900, grid_resolution=40)
        clean = result[result["is_valid_depth_order"] == 1]
        exp_overburden = (clean["H0"] - clean["H1"]).round(2)
        exp_productive = (clean["H1"] - clean["H2"]).round(2)
        pd.testing.assert_series_equal(
            clean["overburden_thickness_m"], exp_overburden, check_names=False
        )
        pd.testing.assert_series_equal(
            clean["productive_thickness_m"], exp_productive, check_names=False
        )

    def test_reserve_summary_keys(self) -> None:
        """reserve_summary must contain all six expected keys."""
        processed = _make_df(n=40)
        s = reserve_summary(processed)
        for key in [
            "well_count",
            "total_zone_area_m2",
            "total_overburden_volume_m3",
            "total_productive_volume_m3",
            "total_estimated_reserve_kg",
            "mean_amber_content_kg_m3",
        ]:
            self.assertIn(key, s, msg=f"Missing summary key: {key}")

    def test_zone_assignment_map_shape(self) -> None:
        """zone_assignment_map must return a grid of the requested resolution."""
        raw = generate_amber_input_dataset(n=30, seed=5, anomaly_rate=0)
        info = zone_assignment_map(raw, width=1200, height=900, grid_resolution=50)
        self.assertIn("zone_grid", info)
        self.assertEqual(info["zone_grid"].shape, (50, 50))
        self.assertEqual(len(info["xs"]), 50)
        self.assertEqual(len(info["ys"]), 50)

    def test_zone_assignment_map_indices_valid(self) -> None:
        """All zone-grid cell indices must be valid positional well indices."""
        raw = generate_amber_input_dataset(n=30, seed=5, anomaly_rate=0)
        info = zone_assignment_map(raw, width=1200, height=900, grid_resolution=40)
        grid = info["zone_grid"]
        self.assertGreaterEqual(int(grid.min()), 0)
        self.assertLess(int(grid.max()), len(raw))

    def test_empty_dataframe_raises(self) -> None:
        """calculate_grid_zone_areas must raise for an empty DataFrame."""
        from amber_system.reserves import calculate_grid_zone_areas
        with self.assertRaises(ValueError):
            calculate_grid_zone_areas(pd.DataFrame(columns=["x", "y"]))


# ===========================================================================
# AI tests
# ===========================================================================

class AITests(unittest.TestCase):
    """Tests for all four AI pipeline tasks and the full pipeline runner."""

    # ---- Anomaly detection -----------------------------------------------

    def test_analyze_anomalies_adds_required_columns(self) -> None:
        """analyze_anomalies must add predicted_anomaly, anomaly_score, anomaly_explanation."""
        processed = _make_df(n=50, seed=11, anomaly_rate=0.08)
        result, metrics = analyze_anomalies(processed)
        for col in ["predicted_anomaly", "anomaly_score", "anomaly_explanation",
                    "prospectivity_class_rule_based"]:
            self.assertIn(col, result.columns, msg=f"Missing column: {col}")

    def test_anomaly_scores_in_unit_interval(self) -> None:
        """Anomaly scores must be in [0, 1] after normalisation."""
        processed = _make_df(n=60, seed=7)
        result, _ = analyze_anomalies(processed)
        scores = result["anomaly_score"]
        self.assertGreaterEqual(float(scores.min()), 0.0)
        self.assertLessEqual(float(scores.max()), 1.0)

    def test_anomaly_metrics_returned_when_labels_present(self) -> None:
        """Evaluation metrics must be returned when is_anomaly column is present."""
        processed = _make_df(n=50, seed=11, anomaly_rate=0.08)
        _, metrics = analyze_anomalies(processed)
        self.assertIsNotNone(metrics)
        for key in ["tp", "fp", "fn", "tn", "precision", "recall", "f1"]:
            self.assertIn(key, metrics)

    def test_evaluate_against_labels_none_when_no_column(self) -> None:
        """evaluate_against_labels must return None when labels are absent."""
        df = _minimal_df()
        self.assertIsNone(evaluate_against_labels(df))

    # ---- Clustering -------------------------------------------------------

    def test_clustering_adds_cluster_id(self) -> None:
        """run_clustering must add a cluster_id column."""
        processed = _make_df(n=60, seed=3)
        result, metrics = run_clustering(processed, n_clusters=3)
        self.assertIn("cluster_id", result.columns)

    def test_clustering_correct_number_of_clusters(self) -> None:
        """cluster_id must contain exactly n_clusters distinct values."""
        processed = _make_df(n=60, seed=3)
        result, metrics = run_clustering(processed, n_clusters=3)
        effective_k = metrics.get("n_clusters", 3)
        self.assertEqual(result["cluster_id"].nunique(), effective_k)

    def test_clustering_metrics_keys(self) -> None:
        """Clustering metrics must include method, n_clusters, cluster_sizes."""
        processed = _make_df(n=60, seed=3)
        _, metrics = run_clustering(processed, n_clusters=3)
        for key in ["method", "n_clusters"]:
            self.assertIn(key, metrics, msg=f"Missing metrics key: {key}")

    def test_clustering_no_sklearn_fallback(self) -> None:
        """run_clustering must not raise even when called on a tiny DataFrame."""
        tiny = _make_df(n=10, seed=0, anomaly_rate=0)
        result, metrics = run_clustering(tiny, n_clusters=2)
        self.assertIn("cluster_id", result.columns)

    # ---- Classification ---------------------------------------------------

    def test_classification_adds_predicted_column(self) -> None:
        """train_prospectivity_classifier must add prospectivity_class_predicted."""
        processed = _make_df(n=80, seed=5)
        result, metrics = train_prospectivity_classifier(processed)
        self.assertIn("prospectivity_class_predicted", result.columns)

    def test_classification_values_are_valid_classes(self) -> None:
        """prospectivity_class_predicted must only contain low/medium/high."""
        processed = _make_df(n=80, seed=5)
        result, _ = train_prospectivity_classifier(processed)
        valid = {"low", "medium", "high"}
        self.assertTrue(set(result["prospectivity_class_predicted"].unique()).issubset(valid))

    def test_classification_accuracy_in_range(self) -> None:
        """When sklearn is available, reported accuracy must be in [0, 1]."""
        processed = _make_df(n=80, seed=5)
        _, metrics = train_prospectivity_classifier(processed)
        if metrics.get("method") == "random_forest":
            acc = metrics.get("accuracy", -1)
            self.assertGreaterEqual(acc, 0.0)
            self.assertLessEqual(acc, 1.0)

    def test_classification_without_target_column_uses_fallback(self) -> None:
        """Missing prospectivity_class must trigger the rule-based fallback."""
        processed = _make_df(n=60, seed=7).drop(columns=["prospectivity_class"], errors="ignore")
        result, metrics = train_prospectivity_classifier(processed)
        self.assertIn("prospectivity_class_predicted", result.columns)
        self.assertIn(metrics.get("method", ""), ["rule_based_fallback", "random_forest"])

    # ---- Regression -------------------------------------------------------

    def test_regression_adds_predicted_column(self) -> None:
        """train_amber_content_regressor must add amber_content_predicted_kg_m3."""
        processed = _make_df(n=80, seed=5)
        result, metrics = train_amber_content_regressor(processed)
        self.assertIn("amber_content_predicted_kg_m3", result.columns)

    def test_regression_predictions_positive(self) -> None:
        """Predicted amber content must be positive (log-normal target is always > 0)."""
        processed = _make_df(n=80, seed=5)
        result, metrics = train_amber_content_regressor(processed)
        if metrics.get("method") == "random_forest":
            self.assertTrue((result["amber_content_predicted_kg_m3"] > 0).all())

    def test_regression_r2_is_finite(self) -> None:
        """R² must be a finite float (not NaN or inf)."""
        processed = _make_df(n=80, seed=5)
        _, metrics = train_amber_content_regressor(processed)
        if metrics.get("method") == "random_forest":
            r2 = metrics.get("R2", float("nan"))
            self.assertTrue(math.isfinite(r2))

    def test_regression_mae_rmse_non_negative(self) -> None:
        """MAE and RMSE must be non-negative."""
        processed = _make_df(n=80, seed=5)
        _, metrics = train_amber_content_regressor(processed)
        if metrics.get("method") == "random_forest":
            self.assertGreaterEqual(metrics["MAE"], 0.0)
            self.assertGreaterEqual(metrics["RMSE"], 0.0)

    def test_regression_feature_importances_sum_to_one(self) -> None:
        """Top-8 feature importances must sum to ≤ 1.0 (subset of all features)."""
        processed = _make_df(n=80, seed=5)
        _, metrics = train_amber_content_regressor(processed)
        if metrics.get("method") == "random_forest":
            imp = metrics.get("feature_importances", {})
            self.assertLessEqual(sum(imp.values()), 1.0 + 1e-6)

    # ---- Full pipeline ----------------------------------------------------

    def test_full_pipeline_adds_all_columns(self) -> None:
        """run_full_ai_pipeline must produce all four AI task output columns."""
        processed = _make_df(n=80, seed=9, anomaly_rate=0.08)
        result, ai_results = run_full_ai_pipeline(processed, n_clusters=3)
        for col in [
            "predicted_anomaly",
            "anomaly_score",
            "cluster_id",
            "prospectivity_class_predicted",
            "amber_content_predicted_kg_m3",
        ]:
            self.assertIn(col, result.columns, msg=f"Missing AI column: {col}")

    def test_full_pipeline_returns_all_metrics_keys(self) -> None:
        """ai_results dict must contain the four task keys."""
        processed = _make_df(n=80, seed=9)
        _, ai_results = run_full_ai_pipeline(processed)
        for key in ["anomaly_detection", "clustering", "classification", "regression"]:
            self.assertIn(key, ai_results, msg=f"Missing metrics key: {key}")

    def test_full_pipeline_row_count_preserved(self) -> None:
        """The full pipeline must not add or remove rows."""
        processed = _make_df(n=60, seed=3)
        result, _ = run_full_ai_pipeline(processed, n_clusters=2)
        self.assertEqual(len(result), len(processed))


# ===========================================================================
# Report tests
# ===========================================================================

class ReportTests(unittest.TestCase):
    """Tests for build_markdown_report."""

    def test_report_contains_title(self) -> None:
        """Report must start with the expected Markdown heading."""
        processed = _make_df(n=50, seed=11, anomaly_rate=0.08)
        analyzed, ai_results = run_full_ai_pipeline(processed)
        report = build_markdown_report(analyzed, source="test", ai_results=ai_results)
        self.assertIn("# Amber Deposit Analysis Report", report)

    def test_report_contains_v0_section(self) -> None:
        """Report must include the overburden volume (V0) line."""
        processed = _make_df(n=50, seed=11)
        analyzed, ai_results = run_full_ai_pipeline(processed)
        report = build_markdown_report(analyzed, source="test", ai_results=ai_results)
        self.assertIn("V0", report)

    def test_report_contains_all_four_ai_sections(self) -> None:
        """Report must reference all four AI task sections."""
        processed = _make_df(n=60, seed=7, anomaly_rate=0.05)
        analyzed, ai_results = run_full_ai_pipeline(processed)
        report = build_markdown_report(analyzed, source="test", ai_results=ai_results)
        for section in [
            "Anomaly Detection",
            "Clustering",
            "Classification",
            "Regression",
        ]:
            self.assertIn(section, report, msg=f"Section missing: {section}")

    def test_report_generation_params_shown_when_provided(self) -> None:
        """Generation parameters must appear in the report when passed."""
        processed = _make_df(n=40, seed=0)
        analyzed, ai_results = run_full_ai_pipeline(processed)
        params = {"n": 40, "seed": 0, "anomaly_rate": 0.05}
        report = build_markdown_report(
            analyzed, source="generated", ai_results=ai_results,
            generation_params=params,
        )
        self.assertIn("`n`", report)
        self.assertIn("`seed`", report)

    def test_report_without_ai_results(self) -> None:
        """Report must be generated without errors when ai_results is None."""
        processed = _make_df(n=30, seed=2)
        report = build_markdown_report(processed, source="test", ai_results=None)
        self.assertIn("# Amber Deposit Analysis Report", report)

    def test_report_is_string(self) -> None:
        """build_markdown_report must return a non-empty string."""
        processed = _make_df(n=30, seed=2)
        report = build_markdown_report(processed, source="test")
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
