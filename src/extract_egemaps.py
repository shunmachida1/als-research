import os
import pandas as pd
from pathlib import Path

from minsk_dataset import (
    find_recordings, 
    group_by_participants, 
    extract_participant_egemaps_features,
    save_egemaps_dataset
)

from voc_dataset import (
    find_recordings, 
    group_by_participants, 
    extract_participant_egemaps_features,
    save_egemaps_dataset
)


dataset_folder = Path("data/raw/Minsk2020_ALS_database")

recordings = find_recordings(dataset_folder)
participants = group_by_participants(recordings)

dataset = extract_participant_egemaps_features(participants)

save_egemaps_dataset(
    dataset,
    "data/processed/minsk/egemaps_features.csv"
)