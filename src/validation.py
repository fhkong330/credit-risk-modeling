import pandas as pd

from src.migration_simulator import run_migration_simulation_pipeline
from src.data_loader import load_sp_default_benchmark


def prepare_model_default_curves(n_years: int = 10):
    """
    Load model-implied cumulative default curves for A, BBB, and BB.
    """

    _, model_default_curve_df = run_migration_simulation_pipeline(n_years=n_years)

    model_default_curve_df = model_default_curve_df.copy()
    model_default_curve_df.index.name = "Year"

    return model_default_curve_df


def prepare_benchmark_default_curves():
    """
    Load benchmark cumulative default curves and keep rating categories
    comparable to the model output.
    """

    benchmark_df = load_sp_default_benchmark().copy()
    benchmark_df = benchmark_df.set_index("Year")

    rename_map = {
        "A": "A",
        "BBB": "BBB",
        "BB": "BB"
    }

    benchmark_df = benchmark_df[list(rename_map.keys())]
    benchmark_df = benchmark_df.rename(columns=rename_map)

    # Convert benchmark percentages to probabilities if needed
    if benchmark_df.max().max() > 1:
        benchmark_df = benchmark_df / 100.0

    benchmark_df.index.name = "Year"

    return benchmark_df


def align_model_and_benchmark(
    model_default_curve_df: pd.DataFrame,
    benchmark_df: pd.DataFrame
):
    """
    Align model and benchmark default curves by year and rating category.
    """

    common_years = model_default_curve_df.index.intersection(benchmark_df.index)
    common_cols = model_default_curve_df.columns.intersection(benchmark_df.columns)

    model_aligned = model_default_curve_df.loc[common_years, common_cols]
    benchmark_aligned = benchmark_df.loc[common_years, common_cols]

    return model_aligned, benchmark_aligned


def compare_model_vs_benchmark(model_df, benchmark_df):
    """
    Compare model vs benchmark cumulative default curves
    with strict rating alignment.
    """

    ratings = ["A", "BBB", "BB"]  # 明确指定顺序

    comparison_df = pd.DataFrame(index=model_df.index)

    for rating in ratings:
        comparison_df[f"{rating}_Model"] = model_df[rating]
        comparison_df[f"{rating}_Benchmark"] = benchmark_df[rating]
        comparison_df[f"{rating}_Gap"] = (
            model_df[rating] - benchmark_df[rating]
        )

    return comparison_df


def summarize_validation_gap(comparison_df: pd.DataFrame):
    """
    Summarize absolute validation gaps by rating.
    """

    summary = {}

    for col in comparison_df.columns:
        if col.endswith("_Gap"):
            summary[col] = {
                "mean_abs_gap": comparison_df[col].abs().mean(),
                "max_abs_gap": comparison_df[col].abs().max()
            }

    summary_df = pd.DataFrame(summary).T

    return summary_df


def run_validation_pipeline(n_years: int = 10):
    """
    Run the full validation pipeline.
    """

    model_default_curve_df = prepare_model_default_curves(n_years=n_years)
    benchmark_df = prepare_benchmark_default_curves()

    comparison_df = compare_model_vs_benchmark(
        model_df=model_default_curve_df,
        benchmark_df=benchmark_df
    )

    summary_df = summarize_validation_gap(comparison_df)

    return {
        "model_default_curve": model_default_curve_df,
        "benchmark_default_curve": benchmark_df,
        "comparison": comparison_df,
        "validation_summary": summary_df
    }


