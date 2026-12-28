"""Cosine similarity implementations using pure Python and NumPy."""
import math
import numpy as np

from dot_product import dot_product_python


def cosine_similarity_python(a, b):
    """Compute cosine similarity with Python; returns 0 for zero vectors."""
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length.")
    dot = dot_product_python(a, b)
    norm_a = math.sqrt(dot_product_python(a, a))
    norm_b = math.sqrt(dot_product_python(b, b))
    denominator = norm_a * norm_b
    return dot / denominator if denominator else 0.0


def cosine_similarity_numpy(a, b):
    """Compute cosine similarity with NumPy; returns 0 for zero vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Inputs must be 1-D vectors with the same shape.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


if __name__ == "__main__":
    a = [1, 2, 3]
    b = [4, 5, 6]
    print("Pure Python:", cosine_similarity_python(a, b))
    print("NumPy:", cosine_similarity_numpy(a, b))
