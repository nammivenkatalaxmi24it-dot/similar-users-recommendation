# Similar Users Recommendation Project

A beginner-friendly Python project demonstrating:

1. Dot product implemented manually and with NumPy.
2. Cosine similarity implemented manually and with NumPy.
3. A simple execution-time benchmark.
4. A mini user-based product recommendation system using dot products.

## Requirements

- Python 3.9+
- NumPy

## Setup

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the complete demo

```bash
python main.py
```

## Run individual parts

```bash
python dot_product.py
python cosine_similarity.py
python benchmark.py
python recommendation.py
```

## How the recommendation demo works

- Each row in the ratings matrix represents one user.
- Each column represents one product.
- A `0` means the user has not rated that product.
- Dot products compare the target user's ratings with every other user's ratings.
- The system uses those similarity scores to produce weighted product scores.
- Products already rated by the target user are excluded from recommendations.

## Important notes

This is a small educational example, not a production recommendation engine.
Raw dot products are affected by rating scale and user activity. A production
system would usually consider cosine similarity, mean-centered ratings,
minimum-overlap rules, and additional evaluation.
