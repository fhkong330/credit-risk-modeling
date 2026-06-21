import numpy as np
import pandas as pd

from src.migration_simulator import run_migration_simulation_pipeline


def compute_survival_probability(default_curve_df: pd.DataFrame):
    """
    Compute survival probability from cumulative default probability.

    Survival(t) = 1 - Cumulative Default(t)
    """

    survival_df = 1.0 - default_curve_df
    survival_df.index = default_curve_df.index
    survival_df.index.name = "Year"

    return survival_df


def compute_marginal_default_probability(default_curve_df: pd.DataFrame):
    """
    Compute marginal default probability from cumulative default probability.

    Marginal Default(t) = Cumulative Default(t) - Cumulative Default(t-1)
    """

    marginal_df = default_curve_df.diff()
    marginal_df.iloc[0] = default_curve_df.iloc[0]
    marginal_df.index = default_curve_df.index
    marginal_df.index.name = "Year"

    return marginal_df


def compute_hazard_rate(default_curve_df: pd.DataFrame):
    """
    Compute hazard rate for each rating curve.

    Hazard(t) = Marginal Default(t) / Survival(t-1)

    For Year 0, use Hazard(0) = Marginal Default(0) / 1
    """

    marginal_df = compute_marginal_default_probability(default_curve_df)
    survival_df = compute_survival_probability(default_curve_df)

    prev_survival_df = survival_df.shift(1)
    prev_survival_df.iloc[0] = 1.0

    hazard_df = marginal_df / prev_survival_df
    hazard_df.index = default_curve_df.index
    hazard_df.index.name = "Year"

    return hazard_df


def build_default_model_outputs(default_curve_df: pd.DataFrame):
    """
    Build all default modeling outputs.
    """

    survival_df = compute_survival_probability(default_curve_df)
    marginal_df = compute_marginal_default_probability(default_curve_df)
    hazard_df = compute_hazard_rate(default_curve_df)

    return {
        "cumulative_default": default_curve_df,
        "survival_probability": survival_df,
        "marginal_default": marginal_df,
        "hazard_rate": hazard_df,
    }


def run_default_model_pipeline(n_years: int = 10):
    """
    Run the full default modeling pipeline for A, BBB, and BB.
    """

    _, default_curve_df = run_migration_simulation_pipeline(n_years=n_years)

    outputs = build_default_model_outputs(default_curve_df)

    return outputs

