import pandas as pd

wpd_datapath = "data/processed/minsk_wpd_features.csv"  #WPD datapath
egemaps_datapath = "data/processed/minsk_egemaps_features.csv" #eGeMAPS datapath

wpd = pd.read_csv(wpd_datapath)
egemaps = pd.read_csv(egemaps_datapath)

keys = ["participant_id", "diagnosis"]

egemaps = egemaps.rename(columns={
    col: f" egemaps_{col}" for col in egemaps.columns
    if col not in ["participant_id", "diagnosis"]
})
wpd = wpd.rename(columns={
    col: f" wpd_{col}" for col in wpd.columns
    if col not in ["participant_id", "diagnosis"]
})

combined = egemaps.merge(
    wpd, on=["participant_id", "diagnosis"],
    validate="one_to_one"
)

print(egemaps.columns.tolist())
print(wpd.columns.tolist())

combined.to_csv("data/processed/minsk_combined_features.csv", index=False)
print("eGeMAPS:", egemaps.shape)
print("WPD:", wpd.shape)
print("Combined:", combined.shape)