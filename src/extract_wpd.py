import os
import pandas as pd
from pathlib import Path

from dataset import (
    find_minsk_recordings,
    find_voc_recordings,
    group_by_participants, 
    extract_participant_wpd_features,
    save_wpd_dataset
)

if __name__ == "__main__":

    dataset_folder = Path("data/raw/Minsk2020_ALS_database")

    recordings = find_minsk_recordings(dataset_folder)
    participants = group_by_participants(recordings)

    dataset = extract_participant_wpd_features(participants)

    save_wpd_dataset(
        dataset, 
        "data/processed/minsk/wpd_features.csv"
    )