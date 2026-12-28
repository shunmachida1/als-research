import numpy as np
from pathlib import Path

from extraction.wavelet_features import normalize_energy, extract_wpd_features
from utils.audio_preprocessing import preprocess_audio

from extraction.dataset import find_minsk_recordings
from extraction.dataset import group_by_participants
from extraction.dataset import extract_participant_wpd_features
from extraction.dataset import save_wpd_dataset

dataset_folder = Path("Minsk2020_ALS_database")

recordings = find_minsk_recordings(dataset_folder)
participants = group_by_participants(recordings)

dataset = extract_participant_wpd_features(participants)

print("Number of participants:", len(dataset))

als_count = sum(1 for p in dataset if p["diagnosis"] == "ALS")
hc_count = sum(1 for p in dataset if p["diagnosis"] == "HC")

print("ALS participants:", als_count)
print("HC participants:", hc_count)

first_participant = dataset[0]

print("First participant:", first_participant["participant_id"])
print("Number of features:", len(first_participant["features"]))

assert len(dataset) == 64
assert als_count == 31
assert hc_count == 33


output_file = Path("data/processed/minsk_wpd.csv")

save_wpd_dataset(dataset, output_file)

assert output_file.exists()

print("CSV file exists!")