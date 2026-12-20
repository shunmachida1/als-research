import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    roc_auc_score, confusion_matrix
)

wpd = pd.read_csv("data/processed/voc/balanced/wpd_features.csv")
egemaps = pd.read_csv("data/processed/voc/balanced/egemaps_features.csv")
combined = pd.read_csv("data/processed/voc/balanced/combined_features.csv")

model = joblib.load("models/regression/combined_model.joblib")

x = combined.drop(columns = ["participant_id", "diagnosis"])
y = (combined["diagnosis"]=="ALS").astype(int)

predictions = model.predict(x)
scores = model.decision_function(x)

tn, fp, fn, tp = confusion_matrix(y, predictions).ravel()

results = {
    "accuracy": accuracy_score(y, predictions),
    "f1": f1_score(y, predictions),
    "specificity": tn / (tn + fp),
    "sensitivity": recall_score(y, predictions),
    "roc_auc": roc_auc_score(y, scores)
}

for metric, score in results.items():
    print(f"{metric}: {score:.3f}")



