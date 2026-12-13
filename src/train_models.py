import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import confusion_matrix

wpd_datapath = "data/processed/minsk_wpd_features.csv"  #WPD datapath
egemaps_datapath = "data/processed/minsk_egemaps_features.csv" #eGeMAPS datapath
combined_datapath = "data/processed/minsk_combined_features.csv" # Combined datapath

df = pd.read_csv(wpd_datapath)

x = df.drop(columns=["participant_id", "diagnosis"])
y = df["diagnosis"]
y = (y=="ALS").astype(int) #ALS becomes 1, HC becomes 0


def specificity(model, x, y):
    predictions = model.predict(x)
    
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()

    specificity = tn/(tn+fp)
    return specificity

cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model = make_pipeline(
    StandardScaler(), SVC(kernel="rbf", random_state=42, C=10, gamma=0.1)
    )


scoring = {"accuracy": "accuracy", "f1":"f1", "specificity": specificity, "sensitivity": "recall", "roc_auc": "roc_auc"}

results = cross_validate(
    model, x, y, 
    cv=cross_validation, 
    scoring=scoring
)

model = model.fit(x, y)

joblib.dump(model, "models/wpd_model.joblib")

for metric in scoring:
    metric_scores = results[f"test_{metric}"] # 
    print(f"{metric}: {np.round((np.mean(metric_scores)), decimals=3)}")

print("")

for metric in scoring:
    metric_scores = results[f"test_{metric}"] # 
    print(f"{metric}: {np.round((np.mean(metric_scores)), decimals=3)}")
    print(f"Fold Scores: ", np.round(metric_scores, decimals=3))
    print("")
