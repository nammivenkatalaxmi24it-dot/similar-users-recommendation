"""Run the complete dot product, cosine, and recommendation demo."""
from dot_product import dot_product_python, dot_product_numpy
from cosine_similarity import cosine_similarity_python, cosine_similarity_numpy
from recommendation import main as recommendation_demo


def main():
    a = [1, 2, 3]
    b = [4, 5, 6]

    print("=== Dot product ===")
    print("Pure Python:", dot_product_python(a, b))
    print("NumPy:", dot_product_numpy(a, b))

    print("\\n=== Cosine similarity ===")
    print("Pure Python:", cosine_similarity_python(a, b))
    print("NumPy:", cosine_similarity_numpy(a, b))

    print("\\n=== Similar-users recommendation ===")
    recommendation_demo()


if __name__ == "__main__":
    main()
