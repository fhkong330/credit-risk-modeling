import numpy as np
import pandas as pd

from scipy.optimize import curve_fit

from src.default_model import run_default_model_pipeline


def exponential_hazard_function(t, a, b):
    """
    Exponential hazard function:
    h(t) = a * exp(b * t)
    """

    return a * np.exp(b * t)


def fit_exponential_hazard_single(hazard_series: pd.Series):
    """
    Fit an exponential hazard curve for a single rating.
    """

    years = np.array(hazard_series.index, dtype=float)
    values = np.array(hazard_series.values, dtype=float)

    # Remove NaN or invalid values
    valid_mask = np.isfinite(values) & (values >= 0)
    years = years[valid_mask]
    values = values[valid_mask]

    if len(values) < 2:
        raise ValueError("Not enough valid hazard data points for fitting.")

    initial_guess = [max(values[0], 1e-6), 0.05]

    params, _ = curve_fit(
        exponential_hazard_function,
        years,
        values,
        p0=initial_guess,
        maxfev=10000
    )

    a, b = params

    fitted_values = exponential_hazard_function(years, a, b)
    fitted_series = pd.Series(fitted_values, index=years.astype(int), name=hazard_series.name)

    return {
        "params": {"a": a, "b": b},
        "fitted_series": fitted_series
    }


def fit_exponential_hazard_curves(hazard_df: pd.DataFrame):
    """
    Fit exponential hazard curves for all rating categories.
    """

    fitted_results = {}
    fitted_df = pd.DataFrame(index=hazard_df.index)

    for col in hazard_df.columns:
        result = fit_exponential_hazard_single(hazard_df[col])
        fitted_results[col] = result
        fitted_df[col] = result["fitted_series"]

    fitted_df.index.name = "Year"

    return fitted_results, fitted_df


def build_piecewise_hazard_curve(hazard_series: pd.Series, split_points=(3, 7)):
    """
    Build a simple piecewise hazard approximation by segment averages.
    """

    years = hazard_series.index
    values = hazard_series.values

    piecewise_values = np.zeros(len(values), dtype=float)

    for i, year in enumerate(years):
        if year <= split_points[0]:
            mask = years <= split_points[0]
        elif year <= split_points[1]:
            mask = (years > split_points[0]) & (years <= split_points[1])
        else:
            mask = years > split_points[1]

        piecewise_values[i] = np.mean(values[mask])

    return pd.Series(piecewise_values, index=years, name=hazard_series.name)


def build_piecewise_hazard_curves(hazard_df: pd.DataFrame, split_points=(3, 7)):
    """
    Build piecewise hazard approximations for all rating categories.
    """

    piecewise_df = pd.DataFrame(index=hazard_df.index)

    for col in hazard_df.columns:
        piecewise_df[col] = build_piecewise_hazard_curve(
            hazard_df[col],
            split_points=split_points
        )

    piecewise_df.index.name = "Year"

    return piecewise_df


def run_hazard_fitting_pipeline(n_years: int = 10):
    """
    Run the full hazard fitting pipeline.
    """

    outputs = run_default_model_pipeline(n_years=n_years)
    hazard_df = outputs["hazard_rate"]

    piecewise_df = build_piecewise_hazard_curves(hazard_df)
    fitted_results, fitted_df = fit_exponential_hazard_curves(hazard_df)

    return {
        "raw_hazard": hazard_df,
        "piecewise_hazard": piecewise_df,
        "fitted_results": fitted_results,
        "fitted_hazard": fitted_df
    }


