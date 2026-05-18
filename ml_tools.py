import pickle
import numpy as np
from langchain.tools import tool

# Models ko load karne ka function
def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# Teeno saved pkl files ko load karna
genre_bundle = load_model("models/nb_genre.pkl")
svm_bundle = load_model("models/svm_bestseller.pkl")
rf_bundle = load_model("models/rf_bestseller.pkl")

@tool
def classify_genre_with_naive_bayes(text: str) -> str:
    """Use this tool when user provides a book title or summary as plain text.
    This predicts the book genre using Naive Bayes NLP classifier trained on TF-IDF features.
    Input must be a raw text string. Returns predicted genre and confidence score."""
    vec = genre_bundle["vectorizer"].transform([text])
    pred = genre_bundle["model"].predict(vec)[0]
    proba = genre_bundle["model"].predict_proba(vec).max()
    return f"Predicted Genre: {pred} (confidence: {proba:.2%})"

@tool
def classify_bestseller_with_svm(features: list) -> str:
    """Use this tool when user provides numerical book metadata to predict commercial success.
    Uses Support Vector Machine for classification. Best for clean structured data.
    Input: list of 6 numbers in this exact order:
    [publishing_year, avg_rating, ratings_count, sale_price, sales_rank, author_rating]
    author_rating scale: Novice=1, Intermediate=2, Famous=3, Excellent=4
    Example: [2015, 4.2, 50000, 12.99, 150, 3]
    Returns: High Seller or Low Seller with confidence."""
    X = np.array(features).reshape(1, -1)
    X_sc = svm_bundle["scaler"].transform(X)
    pred = svm_bundle["model"].predict(X_sc)[0]
    proba = svm_bundle["model"].predict_proba(X_sc).max()
    return f"Bestseller Prediction: {pred} (confidence: {proba:.2%})"

@tool
def classify_bestseller_with_random_forest(features: list) -> str:
    """Use this tool when user provides numerical book metadata and data might be noisy.
    Uses Random Forest ensemble which handles non-linear patterns better.
    Input: list of 6 numbers in this exact order:
    [publishing_year, avg_rating, ratings_count, sale_price, sales_rank, author_rating]
    author_rating scale: Novice=1, Intermediate=2, Famous=3, Excellent=4
    Example: [2015, 4.2, 50000, 12.99, 150, 3]
    Returns: High Seller or Low Seller with confidence."""
    X = np.array(features).reshape(1, -1)
    X_sc = rf_bundle["scaler"].transform(X)
    pred = rf_bundle["model"].predict(X_sc)[0]
    proba = rf_bundle["model"].predict_proba(X_sc).max()
    return f"Bestseller Prediction: {pred} (confidence: {proba:.2%})"

# Saare tools ki ek list bana di taaki agent ko de sakein
ALL_TOOLS = [
    classify_genre_with_naive_bayes,
    classify_bestseller_with_svm,
    classify_bestseller_with_random_forest,
]