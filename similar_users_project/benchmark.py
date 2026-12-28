"""Compare pure-Python and NumPy dot product/cosine performance."""
import timeit
import numpy as np

from dot_product import dot_product_python, dot_product_numpy
from cosine_similarity import cosine_similarity_python, cosine_similarity_numpy


def main():
    rng = np.random.default_rng(42)
    a_np = rng.random(1000)
    b_np = rng.random(1000)
    a_py, b_py = a_np.tolist(), b_np.tolist()
    iterations = 1000

    tests = [
        ("Dot product", lambda: dot_product_python(a_py, b_py),
         lambda: dot_product_numpy(a_np, b_np)),
        ("Cosine similarity", lambda: cosine_similarity_python(a_py, b_py),
         lambda: cosine_similarity_numpy(a_np, b_np)),
    ]

    for name, python_fn, numpy_fn in tests:
        python_seconds = timeit.timeit(python_fn, number=iterations)
        numpy_seconds = timeit.timeit(numpy_fn, number=iterations)
        print(f"\\n{name} ({iterations:,} iterations)")
        print(f"Pure Python: {python_seconds:.6f} seconds")
        print(f"NumPy:       {numpy_seconds:.6f} seconds")
        print(f"Speed ratio: {python_seconds / numpy_seconds:.2f}x")
        print(f"Results:     {python_fn():.10f} / {numpy_fn():.10f}")


if __name__ == "__main__":
    main()
