from pathlib import Path
import pandas as pd

RANDOM_SEED = 42
TARGET_COUNT = 51

input_folder = Path("data/processed/voc")
output_folder = input_folder / "balanced"
output_folder.mkdir(exist_ok=True)

df = pd.read_csv(input_folder / "egemaps_features.csv")

als_ids = df.loc[df["diagnosis"] == "ALS", "participant_id"].unique()
hc_ids = df.loc[df["diagnosis"] == "HC", "participant_id"].unique()

als_ids = pd.Series(als_ids).sample(
    n=TARGET_COUNT, random_state=RANDOM_SEED
).tolist()

selected_ids = set(als_ids) | set(hc_ids)

for filename in ["wpd_features.csv", "egemaps_features.csv", "combined_features.csv"]:
    df = pd.read_csv(input_folder / filename)

    balanced = df[df["participant_id"].isin(selected_ids)]

    balanced.to_csv(output_folder / filename, index=False)

    print(f"{filename}: {len(balanced)} rows")

df = pd.read_csv(output_folder / "egemaps_features.csv")

print("\nFinal participant counts:")
print(df.groupby("diagnosis")["participant_id"].nunique())