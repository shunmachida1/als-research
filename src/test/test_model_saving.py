import joblib
import pandas as pd

wpd_datapath = "data/processed/minsk_wpd_features.csv"  #WPD datapath
egemaps_datapath = "data/processed/minsk_egemaps_features.csv" #eGeMAPS datapath
combined_datapath = "data/processed/minsk_combined_features.csv" # Combined datapath

model = joblib.load("models/combined_model.joblib")

test_number = 4 # 2 less less than the actual row number


data = pd.read_csv(combined_datapath)
x = data.drop(columns=["participant_id", "diagnosis"])
y = data["diagnosis"]
y = (y=="ALS").astype(int)

row = data.iloc[[test_number]]

x = row.drop(columns=["participant_id", "diagnosis"])
actual = data.iloc[test_number]["diagnosis"]

prediction = model.predict(x)[0]

print("Prediction: ", "ALS" if prediction == 1 else "HC")
print("Actual: ", actual)

