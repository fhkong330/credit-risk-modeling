import numpy as np
import pandas as pd


def load_moodys_transition_matrix():
    """
    Load Moody's historical rating transition matrix (Exhibit 13).
    Convert percentages to probabilities.
    """

    ratings = ['Aaa', 'Aa', 'A', 'Baa', 'Ba', 'B', 'Caa', 'Ca-C', 'Default']

    matrix_percent = np.array([
        [88.824, 7.501, 0.673, 0.000, 0.015, 0.002, 0.000, 0.000, 0.000],
        [0.827, 87.842, 7.044, 0.275, 0.059, 0.017, 0.000, 0.000, 0.008],
        [0.060, 2.545, 88.100, 4.948, 0.509, 0.098, 0.018, 0.003, 0.020],
        [0.046, 0.206, 4.932, 84.722, 4.394, 0.799, 0.219, 0.024, 0.177],
        [0.009, 0.064, 0.477, 5.672, 76.384, 7.585, 0.529, 0.047, 1.156],
        [0.008, 0.044, 0.169, 0.372, 5.691, 74.159, 4.699, 0.684, 4.998],
        [0.000, 0.037, 0.037, 0.226, 0.697, 9.306, 58.072, 3.939, 16.382],
        [0.000, 0.000, 0.000, 0.000, 0.370, 2.243, 8.927, 38.575, 30.527],
        [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 100.000]
    ])
    matrix_prob = matrix_percent / 100

    df = pd.DataFrame(matrix_prob, index=ratings, columns=ratings)
    rating_mapping = {
        "Aaa": "AAA",
        "Aa": "AA",
        "A": "A",
        "Baa": "BBB",
        "Ba": "BB",
        "B": "B",
        "Caa": "CCC",
        "Ca-C": "CC",
        "Default": "D"
    }

    df.index = [rating_mapping[r] for r in df.index]
    df.columns = [rating_mapping[r] for r in df.columns]
    df = df.div(df.sum(axis=1), axis=0)
    return df


def load_sp_default_benchmark():
    """
    Load S&P cumulative default probabilities used for validation.
    """

    data = {
        "Year": list(range(1, 11)),
        "AAA": [0, 0, 0, 0, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02],
        "AA": [0, 0.01, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.06, 0.07],
        "A": [0.01, 0.02, 0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.18],
        "BBB": [0.02, 0.05, 0.08, 0.12, 0.17, 0.22, 0.28, 0.34, 0.40, 0.45],
        "BB": [0.05, 0.12, 0.18, 0.25, 0.33, 0.41, 0.50, 0.58, 0.65, 0.72],
        "B": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.68, 0.75, 0.80, 0.85]
    }

    return pd.DataFrame(data)


def validate_transition_matrix(matrix: pd.DataFrame):
    """
    Check if rows sum to 1.
    """

    row_sums = matrix.sum(axis=1)

    if not np.allclose(row_sums, 1):
        raise ValueError("Transition matrix rows must sum to 1.")

    return True

