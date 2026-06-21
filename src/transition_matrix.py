import pandas as pd
import numpy as np

from src.data_loader import load_moodys_transition_matrix, validate_transition_matrix


def load_transition_matrix():
    """
    Load the Moody's transition matrix from data_loader.
    """

    matrix = load_moodys_transition_matrix()
    validate_transition_matrix(matrix)

    return matrix


def identify_absorbing_state(matrix: pd.DataFrame):
    """
    Ensure Default is treated as an absorbing state.
    """

    if "D" not in matrix.columns:
        raise ValueError("Transition matrix must contain Default state")

    # Ensure default → default = 1
    matrix.loc["D"] = 0
    matrix.loc["D", "D"] = 1

    return matrix


def simplify_rating_categories(matrix: pd.DataFrame):
    """
    Simplify rating categories for modeling.
    """

    rating_map = {
    "AAA": "A",
    "AA": "A",
    "A": "A",
    "BBB": "BBB",
    "BB": "BB",
    "B": "BB",
    "CCC": "BB",
    "CC": "BB",
    "D": "D"
}

    target_order = ["A", "BBB", "BB", "D"]

    matrix = matrix.rename(index=rating_map, columns=rating_map)

    simplified = matrix.groupby(level=0).sum()
    simplified = simplified.T.groupby(level=0).sum().T

    # 关键：强制按你想要的顺序排列
    simplified = simplified.reindex(index=target_order, columns=target_order)
    return simplified


def normalize_transition_matrix(matrix: pd.DataFrame):
    """
    Normalize rows so probabilities sum to 1.
    """

    row_sums = matrix.sum(axis=1)

    normalized_matrix = matrix.div(row_sums, axis=0)

    return normalized_matrix


def run_transition_matrix_pipeline():
    """
    Complete pipeline for transition matrix processing.
    """

    matrix = load_transition_matrix()

    matrix = identify_absorbing_state(matrix)

    matrix = simplify_rating_categories(matrix)

    matrix = normalize_transition_matrix(matrix)

    return matrix






