import pickle
import pandas as pd
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# NLTK Stopwords download karna
nltk.download('stopwords')
from nltk.corpus import stopwords

# Data load karna
df = pd.read_csv("data/data.csv")
df = df.dropna(subset=["summary", "genre"])
df["text"] = df["title"] + " " + df["summary"]

X = df["text"]
y = df["genre"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Text Vectorization (TF-IDF)
stop_words = stopwords.words("english")
vectorizer = TfidfVectorizer(
    max_features=8000,
    stop_words=stop_words,
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model Training (Naive Bayes)
model = MultinomialNB(alpha=0.3)
model.fit(X_train_vec, y_train)

# Evaluation
preds = model.predict(X_test_vec)
print(f"Accuracy: {accuracy_score(y_test, preds):.2%}")
print(classification_report(y_test, preds))

# Model aur Vectorizer ko save karna
with open("models/nb_genre.pkl", "wb") as f:
    pickle.dump({"model": model, "vectorizer": vectorizer}, f)

print("Saved: models/nb_genre.pkl")