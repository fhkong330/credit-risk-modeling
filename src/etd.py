import numpy as np
import pandas as pd

from src.transition_matrix import run_transition_matrix_pipeline


def extract_transient_matrix(transition_matrix: pd.DataFrame):
    """
    Extract the transient-state submatrix Q.
    Exclude the absorbing default state D.
    """

    transient_states = [state for state in transition_matrix.index if state != "D"]
    Q = transition_matrix.loc[transient_states, transient_states]

    return Q


def compute_fundamental_matrix(Q: pd.DataFrame):
    """
    Compute the Markov chain fundamental matrix:
    N = (I - Q)^(-1)
    """

    identity = np.eye(Q.shape[0])
    N = np.linalg.inv(identity - Q.values)

    N_df = pd.DataFrame(N, index=Q.index, columns=Q.columns)

    return N_df


def compute_expected_time_to_default(fundamental_matrix: pd.DataFrame):
    """
    Compute expected time to default:
    ETD = N * 1
    """

    ones = np.ones((fundamental_matrix.shape[1], 1))
    etd_values = fundamental_matrix.values @ ones

    etd_df = pd.DataFrame(
        etd_values,
        index=fundamental_matrix.index,
        columns=["ETD"]
    )

    return etd_df


def run_etd_pipeline():
    """
    Run the full ETD pipeline.
    """

    transition_matrix = run_transition_matrix_pipeline()

    Q = extract_transient_matrix(transition_matrix)

    N = compute_fundamental_matrix(Q)

    etd_df = compute_expected_time_to_default(N)

    return {
        "transition_matrix": transition_matrix,
        "transient_matrix": Q,
        "fundamental_matrix": N,
        "etd": etd_df
    }


