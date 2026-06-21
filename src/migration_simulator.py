import numpy as np
import pandas as pd

from src.transition_matrix import run_transition_matrix_pipeline


def get_initial_states(transition_matrix: pd.DataFrame):
    """
    Define initial one-hot vectors dynamically based on matrix column order.
    """
    states = list(transition_matrix.columns)
    initial_ratings = ["A", "BBB", "BB"]

    initial_states = {}
    for rating in initial_ratings:
        vec = np.zeros(len(states))
        vec[states.index(rating)] = 1.0
        initial_states[rating] = vec

    return initial_states


def simulate_rating_path(initial_vector: np.ndarray, transition_matrix: pd.DataFrame, n_years: int = 10):
    """
    Simulate the full rating distribution path over multiple years.
    """

    T = transition_matrix.values
    state_list = [initial_vector.copy()]
    current = initial_vector.copy()

    for _ in range(n_years):
        next_state = current @ T
        state_list.append(next_state)
        current = next_state

    result = pd.DataFrame(state_list, columns=transition_matrix.columns)
    result.index.name = "Year"

    return result


def simulate_multiple_rating_paths(transition_matrix: pd.DataFrame, n_years: int = 10):
    """
    Simulate migration paths for A, BBB, and BB.
    """

    initial_states = get_initial_states(transition_matrix)
    results = {}

    for rating_name, initial_vector in initial_states.items():
        results[rating_name] = simulate_rating_path(
            initial_vector=initial_vector,
            transition_matrix=transition_matrix,
            n_years=n_years
        )

    return results


def build_cumulative_default_curves(results: dict[str, pd.DataFrame]):
    """
    Extract cumulative default curves from migration results.

    Note:
    Because D is an absorbing state, the probability of being in state D
    at year t is already the cumulative default probability by year t.
    """

    default_curves = {}

    for rating_name, dist_df in results.items():
        default_curves[rating_name] = dist_df["D"].values

    default_curve_df = pd.DataFrame(default_curves)
    default_curve_df.index.name = "Year"

    return default_curve_df


def run_migration_simulation_pipeline(n_years: int = 10):
    """
    Run the full migration simulation pipeline for A, BBB, and BB.
    """

    transition_matrix = run_transition_matrix_pipeline()

    results = simulate_multiple_rating_paths(
        transition_matrix=transition_matrix,
        n_years=n_years
    )

    default_curve_df = build_cumulative_default_curves(results)

    return results, default_curve_df


