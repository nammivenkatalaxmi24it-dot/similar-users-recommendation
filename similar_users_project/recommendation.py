"""A small user-based product recommender using dot products."""
import numpy as np

USERS = ["User 1", "User 2", "User 3", "User 4", "User 5"]
PRODUCTS = ["Laptop", "Mobile", "Headphones", "Keyboard", "Mouse"]

# 0 means not rated. Positive values are example ratings from 1 to 5.
RATINGS = np.array([
    [5, 4, 0, 0, 1],
    [4, 5, 0, 1, 0],
    [0, 1, 5, 4, 0],
    [0, 0, 4, 5, 1],
    [5, 4, 1, 0, 0],
], dtype=float)


def recommend_products(user_id, top_n=5):
    """Recommend unrated products using other users' dot-product similarity.

    Similarity is calculated over the full rating vectors for this small demo.
    The weighted score for each product is the sum of neighbor similarity
    multiplied by that neighbor's rating. The target user's unrated products
    are ranked by that score.
    """
    if not 0 <= user_id < len(USERS):
        raise IndexError("Invalid user_id.")

    target = RATINGS[user_id]
    similarities = RATINGS @ target
    similarities[user_id] = 0.0

    # Weighted product scores from all other users.
    scores = similarities @ RATINGS
    scores[target > 0] = -np.inf

    ranked_ids = np.argsort(scores)[::-1]
    results = [
        (PRODUCTS[i], float(scores[i]))
        for i in ranked_ids
        if np.isfinite(scores[i]) and scores[i] > 0
    ]
    return results[:top_n], similarities


def main():
    user_id = 0
    recommendations, similarities = recommend_products(user_id)

    print(f"Similarity scores for {USERS[user_id]}:")
    for name, score in zip(USERS, similarities):
        print(f"  {name}: {score:.2f}")

    print(f"\\nRecommendations for {USERS[user_id]}:")
    if not recommendations:
        print("  No recommendations available.")
    else:
        for product, score in recommendations:
            print(f"  {product}: score {score:.2f}")


if __name__ == "__main__":
    main()
