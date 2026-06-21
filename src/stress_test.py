import pandas as pd

from src.transition_matrix import run_transition_matrix_pipeline
from src.migration_simulator import simulate_multiple_rating_paths, build_cumulative_default_curves
from src.config import DEFAULT_STRESS_MULTIPLIER


def build_stressed_transition_matrix(
    transition_matrix: pd.DataFrame,
    stress_multiplier: float = DEFAULT_STRESS_MULTIPLIER
):
    """
    Build a stressed transition matrix by increasing default probabilities
    and rescaling non-default probabilities row-wise.
    """

    stressed_matrix = transition_matrix.copy()

    for state in stressed_matrix.index:
        if state == "D":
            continue

        original_default_prob = stressed_matrix.loc[state, "D"]
        stressed_default_prob = min(original_default_prob * stress_multiplier, 0.999)

        non_default_cols = [col for col in stressed_matrix.columns if col != "D"]
        non_default_sum = stressed_matrix.loc[state, non_default_cols].sum()

        remaining_prob = 1.0 - stressed_default_prob

        if non_default_sum > 0:
            stressed_matrix.loc[state, non_default_cols] = (
                stressed_matrix.loc[state, non_default_cols] / non_default_sum
            ) * remaining_prob

        stressed_matrix.loc[state, "D"] = stressed_default_prob

    stressed_matrix.loc["D"] = 0.0
    stressed_matrix.loc["D", "D"] = 1.0

    return stressed_matrix


def run_stress_migration_simulation(
    stressed_matrix: pd.DataFrame,
    n_years: int = 10
):
    """
    Run migration simulation under the stressed transition matrix.
    """

    stressed_results = simulate_multiple_rating_paths(
        transition_matrix=stressed_matrix,
        n_years=n_years
    )

    stressed_default_curve_df = build_cumulative_default_curves(stressed_results)

    return stressed_results, stressed_default_curve_df


def compare_base_vs_stress(
    base_default_curve_df: pd.DataFrame,
    stressed_default_curve_df: pd.DataFrame
):
    """
    Compare baseline and stressed cumulative default curves.
    """

    comparison = {}

    for rating in base_default_curve_df.columns:
        comparison[f"{rating}_Base"] = base_default_curve_df[rating]
        comparison[f"{rating}_Stress"] = stressed_default_curve_df[rating]
        comparison[f"{rating}_Stress_Shock"] = (
            stressed_default_curve_df[rating] - base_default_curve_df[rating]
        )

    comparison_df = pd.DataFrame(comparison)
    comparison_df.index.name = "Year"

    return comparison_df


def run_stress_test_pipeline(n_years: int = 10):
    """
    Run the full stress testing pipeline.
    """

    base_matrix = run_transition_matrix_pipeline()

    base_results = simulate_multiple_rating_paths(
        transition_matrix=base_matrix,
        n_years=n_years
    )
    base_default_curve_df = build_cumulative_default_curves(base_results)

    stressed_matrix = build_stressed_transition_matrix(base_matrix)

    stressed_results, stressed_default_curve_df = run_stress_migration_simulation(
        stressed_matrix=stressed_matrix,
        n_years=n_years
    )

    comparison_df = compare_base_vs_stress(
        base_default_curve_df=base_default_curve_df,
        stressed_default_curve_df=stressed_default_curve_df
    )

    return {
        "base_transition_matrix": base_matrix,
        "stressed_transition_matrix": stressed_matrix,
        "base_default_curve": base_default_curve_df,
        "stressed_default_curve": stressed_default_curve_df,
        "comparison": comparison_df
    }


