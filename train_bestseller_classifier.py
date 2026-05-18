import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("data/Books_Data_Clean.csv")
df.columns = df.columns.str.strip()
df = df.dropna(subset=["units sold"])

median_units = df["units sold"].median()
df["label"] = df["units sold"].apply(
    lambda x: "High Seller" if x >= median_units else "Low Seller"
)

rating_map = {"Novice": 1, "Intermediate": 2, "Famous": 3, "Excellent": 4}
df["author_rating_num"] = df["Author_Rating"].map(rating_map)
df["Publishing Year"] = df["Publishing Year"].fillna(df["Publishing Year"].median())

features = ["Publishing Year", "Book_average_rating", "Book_ratings_count",
            "sale price", "sales rank", "author_rating_num"]

df = df.dropna(subset=features)

X = df[features].to_numpy()
y = df["label"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

svm = SVC(kernel="rbf", C=1.5, probability=True, random_state=42)
svm.fit(X_train_sc, y_train)
svm_preds = svm.predict(X_test_sc)
print(f"SVM Accuracy: {accuracy_score(y_test, svm_preds):.2%}")
print(classification_report(y_test, svm_preds))

rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train_sc, y_train)
rf_preds = rf.predict(X_test_sc)
print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_preds):.2%}")
print(classification_report(y_test, rf_preds))

with open("models/svm_bestseller.pkl", "wb") as f:
    pickle.dump({"model": svm, "scaler": scaler, "features": features}, f)

with open("models/rf_bestseller.pkl", "wb") as f:
    pickle.dump({"model": rf, "scaler": scaler, "features": features}, f)

print("Saved: models/svm_bestseller.pkl and models/rf_bestseller.pkl")