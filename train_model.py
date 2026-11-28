import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Step 1: Load processed dataset
data = pd.read_csv("dataset/processed_dataset.csv")

X = data["combined_text"]
y = data["label"]

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Step 3: Create three ML models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []
best_score = -1

# Step 4: Train and evaluate models
for name, classifier in models.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Unsuitable",
            "Partially Suitable",
            "Suitable"
        ],
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    if f1 > best_score:
        best_score = f1
        joblib.dump(model, "models/best_model.pkl")
        print("Best model saved!")

# Step 5: Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df)

print("\nAll three models trained successfully!")