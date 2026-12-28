"""Dot product implementations using pure Python and NumPy."""
import numpy as np


def dot_product_python(a, b):
    """Compute a dot product using a Python loop."""
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length.")
    return sum(x * y for x, y in zip(a, b))


def dot_product_numpy(a, b):
    """Compute a dot product using NumPy."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Inputs must be 1-D vectors with the same shape.")
    return float(np.dot(a, b))


if __name__ == "__main__":
    a = [1, 2, 3]
    b = [4, 5, 6]
    print("Pure Python:", dot_product_python(a, b))
    print("NumPy:", dot_product_numpy(a, b))
