import matplotlib.pyplot as plt
import pandas as pd

from src.migration_simulator import run_migration_simulation_pipeline
from src.default_model import run_default_model_pipeline
from src.hazard_fitting import run_hazard_fitting_pipeline
from src.etd import run_etd_pipeline
from src.stress_test import run_stress_test_pipeline
from src.validation import run_validation_pipeline
from src.config import FIGURE_DIR


# Ensure figure output directory exists
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def plot_cumulative_default_curves(default_curve_df: pd.DataFrame):
    """
    Plot cumulative default curves for A, BBB, and BB.
    Save figure to outputs/figures.
    """
    plt.figure(figsize=(8, 5))
    for col in default_curve_df.columns:
        plt.plot(default_curve_df.index, default_curve_df[col], marker="o", label=col)

    plt.title("Cumulative Default Probability by Rating")
    plt.xlabel("Year")
    plt.ylabel("Cumulative Default Probability")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "cumulative_default_probability_by_rating.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_hazard_rate_curves(hazard_df: pd.DataFrame):
    """
    Plot raw hazard rate curves for A, BBB, and BB.
    Save figure to outputs/figures.
    """
    plt.figure(figsize=(8, 5))
    for col in hazard_df.columns:
        plt.plot(hazard_df.index, hazard_df[col], marker="o", label=col)

    plt.title("Hazard Rate by Rating")
    plt.xlabel("Year")
    plt.ylabel("Hazard Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "hazard_rate_by_rating.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fitted_hazard_curves(raw_hazard_df: pd.DataFrame, fitted_hazard_df: pd.DataFrame):
    """
    Plot raw hazard curves and fitted exponential hazard curves together.
    Save one figure per rating.
    """
    for col in raw_hazard_df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(raw_hazard_df.index, raw_hazard_df[col], marker="o", label=f"{col} Raw Hazard")
        plt.plot(fitted_hazard_df.index, fitted_hazard_df[col], linestyle="--", label=f"{col} Fitted Hazard")

        plt.title(f"Raw vs Fitted Hazard Curve: {col}")
        plt.xlabel("Year")
        plt.ylabel("Hazard Rate")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"raw_vs_fitted_hazard_{col}.png", dpi=300, bbox_inches="tight")
        plt.close()


def plot_etd_bar_chart(etd_df: pd.DataFrame):
    """
    Plot Expected Time to Default (ETD) for each rating category.
    Save figure to outputs/figures.
    """
    plt.figure(figsize=(8, 5))
    plt.bar(etd_df.index, etd_df["ETD"])

    plt.title("Expected Time to Default by Rating")
    plt.xlabel("Rating")
    plt.ylabel("ETD (Years)")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "expected_time_to_default_by_rating.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_stress_test_comparison(base_default_curve_df: pd.DataFrame, stressed_default_curve_df: pd.DataFrame):
    """
    Plot baseline vs stressed cumulative default curves.
    Save one figure per rating.
    """
    for col in base_default_curve_df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(base_default_curve_df.index, base_default_curve_df[col], marker="o", label=f"{col} Baseline")
        plt.plot(stressed_default_curve_df.index, stressed_default_curve_df[col], linestyle="--", marker="s", label=f"{col} Stress")

        plt.title(f"Baseline vs Stress Cumulative Default: {col}")
        plt.xlabel("Year")
        plt.ylabel("Cumulative Default Probability")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"baseline_vs_stress_cumulative_default_{col}.png", dpi=300, bbox_inches="tight")
        plt.close()


def plot_validation_comparison(comparison_df: pd.DataFrame):
    """
    Plot model vs benchmark cumulative default curves for each rating.
    Save one figure per rating.
    """
    ratings = []
    for col in comparison_df.columns:
        if col.endswith("_Model"):
            ratings.append(col.replace("_Model", ""))

    for rating in ratings:
        plt.figure(figsize=(8, 5))
        plt.plot(comparison_df.index, comparison_df[f"{rating}_Model"], marker="o", label=f"{rating} Model")
        plt.plot(comparison_df.index, comparison_df[f"{rating}_Benchmark"], linestyle="--", marker="s", label=f"{rating} Benchmark")

        plt.title(f"Model vs Benchmark: {rating}")
        plt.xlabel("Year")
        plt.ylabel("Cumulative Default Probability")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"model_vs_benchmark_{rating}.png", dpi=300, bbox_inches="tight")
        plt.close()

def plot_stress_shock(base_df: pd.DataFrame, stressed_df: pd.DataFrame):
    """
    Plot stress shock = stressed - base (incremental default risk).
    Save one figure per rating.
    """

    shock_df = stressed_df - base_df

    for col in shock_df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(shock_df.index, shock_df[col], marker="o", color="red")

        plt.title(f"Stress Shock (Incremental Default Risk): {col}")
        plt.xlabel("Year")
        plt.ylabel("Increase in Default Probability")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"stress_shock_{col}.png", dpi=300, bbox_inches="tight")
        plt.close()

def plot_validation_gap(comparison_df: pd.DataFrame):
    """
    Plot model vs benchmark gap over time.
    Save one figure per rating.
    """

    ratings = []
    for col in comparison_df.columns:
        if col.endswith("_Model"):
            ratings.append(col.replace("_Model", ""))

    for rating in ratings:
        gap = comparison_df[f"{rating}_Model"] - comparison_df[f"{rating}_Benchmark"]

        plt.figure(figsize=(8, 5))
        plt.plot(comparison_df.index, gap, marker="o", color="purple")

        plt.axhline(0, linestyle="--")  # baseline

        plt.title(f"Validation Gap (Model - Benchmark): {rating}")
        plt.xlabel("Year")
        plt.ylabel("Gap in Default Probability")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"validation_gap_{rating}.png", dpi=300, bbox_inches="tight")
        plt.close()

def run_visualization_pipeline():
    """
    Run the full visualization pipeline and save all figures.
    """

    # 1. Cumulative default curves
    _, default_curve_df = run_migration_simulation_pipeline()
    plot_cumulative_default_curves(default_curve_df)

    # 2. Hazard rate curves
    default_outputs = run_default_model_pipeline()
    hazard_df = default_outputs["hazard_rate"]
    plot_hazard_rate_curves(hazard_df)

    # 3. Fitted hazard curves
    hazard_fit_outputs = run_hazard_fitting_pipeline()
    raw_hazard_df = hazard_fit_outputs["raw_hazard"]
    fitted_hazard_df = hazard_fit_outputs["fitted_hazard"]
    plot_fitted_hazard_curves(raw_hazard_df, fitted_hazard_df)

    # 4. ETD bar chart
    etd_outputs = run_etd_pipeline()
    etd_df = etd_outputs["etd"]
    plot_etd_bar_chart(etd_df)

    # 5. Stress test comparison
    stress_outputs = run_stress_test_pipeline()
    base_default_curve_df = stress_outputs["base_default_curve"]
    stressed_default_curve_df = stress_outputs["stressed_default_curve"]
    plot_stress_test_comparison(base_default_curve_df, stressed_default_curve_df)

    # 6. Validation comparison
    validation_outputs = run_validation_pipeline()
    comparison_df = validation_outputs["comparison"]
    plot_validation_comparison(comparison_df)

    print(f"All figures saved to: {FIGURE_DIR}")

    # 7. Stress shock
    plot_stress_shock(base_default_curve_df, stressed_default_curve_df)

    # 8. Validation gap
    plot_validation_gap(comparison_df)

