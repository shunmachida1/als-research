import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV

wpd_datapath = "data/processed/minsk/wpd_features.csv"  #WPD datapath
egemaps_datapath = "data/processed/minsk/egemaps_features.csv" #eGeMAPS datapath
combined_datapath = "data/processed/minsk/combined_features.csv" #Combined datapath

df = pd.read_csv(egemaps_datapath)

x = df.drop(columns=["participant_id", "diagnosis"])
y = df["diagnosis"]
y = (y=="ALS").astype(int) #ALS becomes 1, HC becomes 0

regression_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))

regression_parameters = {
    "logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]
}

svm_parameters = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.0001, 0.001, 0.01, 0.1]
}


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    regression_model, regression_parameters, scoring = "roc_auc",
    cv=cv, n_jobs=-1, refit=True
)

grid_search.fit(x, y)

print("Best Parameters:", grid_search.best_params_)
print("Best ROC-AUC:", round(grid_search.best_score_, 3))