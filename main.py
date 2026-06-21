from src.data_loader import load_moodys_transition_matrix, load_sp_default_benchmark
from src.transition_matrix import run_transition_matrix_pipeline
from src.migration_simulator import run_migration_simulation_pipeline
from src.default_model import run_default_model_pipeline
from src.hazard_fitting import run_hazard_fitting_pipeline
from src.etd import run_etd_pipeline
from src.stress_test import run_stress_test_pipeline
from src.validation import run_validation_pipeline
from src.visualization import run_visualization_pipeline
from src.config import FIGURE_DIR, TABLE_DIR

def main():
    """
    Run the full credit risk modeling pipeline.
    """

    # 👉 确保输出目录存在
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CREDIT RISK MODELING PIPELINE STARTED")
    print("=" * 60)

    # 1. Load raw data
    print("\n[1] Loading data...")
    moodys_matrix = load_moodys_transition_matrix()
    sp_benchmark = load_sp_default_benchmark()

    # 2. Transition matrix
    print("\n[2] Processing transition matrix...")
    transition_matrix = run_transition_matrix_pipeline()

    # 👉 保存 transition matrix
    transition_matrix.to_csv(TABLE_DIR / "transition_matrix.csv")

    # 3. Migration simulation
    print("\n[3] Running migration simulation...")
    migration_results, default_curve_df = run_migration_simulation_pipeline()

    # 👉 保存 cumulative default
    default_curve_df.to_csv(TABLE_DIR / "cumulative_default_curves.csv")

    # 4. Default model
    print("\n[4] Running default model...")
    default_outputs = run_default_model_pipeline()

    default_outputs["survival_probability"].to_csv(TABLE_DIR / "survival_probability.csv")
    default_outputs["marginal_default"].to_csv(TABLE_DIR / "marginal_default.csv")
    default_outputs["hazard_rate"].to_csv(TABLE_DIR / "hazard_rate.csv")

    # 5. Hazard fitting
    print("\n[5] Running hazard fitting...")
    hazard_fit_outputs = run_hazard_fitting_pipeline()

    hazard_fit_outputs["piecewise_hazard"].to_csv(TABLE_DIR / "piecewise_hazard.csv")
    hazard_fit_outputs["fitted_hazard"].to_csv(TABLE_DIR / "fitted_hazard.csv")

    # 6. ETD
    print("\n[6] Computing Expected Time to Default (ETD)...")
    etd_outputs = run_etd_pipeline()

    etd_outputs["etd"].to_csv(TABLE_DIR / "etd.csv")

    # 7. Stress testing
    print("\n[7] Running stress test...")
    stress_outputs = run_stress_test_pipeline()

    stress_outputs["comparison"].to_csv(TABLE_DIR / "stress_test_comparison.csv")

    # 8. Validation
    print("\n[8] Running validation...")
    validation_outputs = run_validation_pipeline()

    validation_outputs["comparison"].to_csv(TABLE_DIR / "validation_comparison.csv")
    validation_outputs["validation_summary"].to_csv(TABLE_DIR / "validation_summary.csv")

    # 9. Visualization（⚠️ 你需要改 visualization.py 才会保存）
    print("\n[9] Generating visualizations...")
    run_visualization_pipeline()

    print("\n" + "=" * 60)
    print("CREDIT RISK MODELING PIPELINE COMPLETED")
    print("=" * 60)

    print(list(transition_matrix.index))
    print(list(transition_matrix.columns))
    


if __name__ == "__main__":
    main()