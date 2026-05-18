import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Data load karna
df = pd.read_csv("data/Books_Data_Clean.csv")
df = df.dropna(subset=["Book Name", "units sold"])
df.columns = df.columns.str.strip()

# Target Label banana (Median ke hisaab se)
median_units = df["units sold"].median()
df["label"] = df["units sold"].apply(
    lambda x: "High Seller" if x >= median_units else "Low Seller"
)

# Author Rating ko numbers mein badalna
rating_map = {"Novice": 1, "Intermediate": 2, "Famous": 3, "Excellent": 4}
df["author_rating_num"] = df["Author_Rating"].map(rating_map)
df["Publishing Year"] = df["Publishing Year"].fillna(df["Publishing Year"].median())

# Features select karna
features = [
    "Publishing Year",
    "Book_average_rating",
    "Book_ratings_count",
    "sale price",
    "sales rank",
    "author_rating_num"
]

df = df.dropna(subset=features)
X = df[features].values
y = df["label"].values

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling (Data ko normalize karna)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 1. SVM Model Training
print("Training SVM Model...")
svm = SVC(kernel="rbf", C=1.5, probability=True, random_state=42)
svm.fit(X_train_sc, y_train)
svm_preds = svm.predict(X_test_sc)
print(f"SVM Accuracy: {accuracy_score(y_test, svm_preds):.2%}")
print(classification_report(y_test, svm_preds))

# 2. Random Forest Model Training
print("\nTraining Random Forest Model...")
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train_sc, y_train)
rf_preds = rf.predict(X_test_sc)
print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_preds):.2%}")
print(classification_report(y_test, rf_preds))

# Models ko save karna
with open("models/svm_bestseller.pkl", "wb") as f:
    pickle.dump({"model": svm, "scaler": scaler, "features": features}, f)

with open("models/rf_bestseller.pkl", "wb") as f:
    pickle.dump({"model": rf, "scaler": scaler, "features": features}, f)

print("\nSaved: models/svm_bestseller.pkl and models/rf_bestseller.pkl")