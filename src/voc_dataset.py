import pandas as pd
from pathlib import Path

from audio_preprocessing import preprocess_audio, slice_voice_area
from wavelet_features import extract_wpd_features
from egemaps_features import extract_egemaps_features, smile

import csv

df = pd.read_excel("data/raw/voc_als/VOC-ALS.xlsx")

def find_recordings(dataset_folder):
    recordings = []

    for vowel in ["phonationA", "phonationI"]:
        vowel_folder = dataset_folder / vowel

        for file in vowel_folder.glob("*.wav"):
            filename = file.stem

            participant_id = filename.split("_")[0]

            if participant_id.startswith("PZ"):
                diagnosis = "ALS"
            elif participant_id.startswith("CT"):
                diagnosis = "HC"

            recording = {
                "participant_id": participant_id,
                "diagnosis": diagnosis,
                "vowel": vowel[-1].lower(), #Takes last letter of vowel, and makes it lowercase
                "file_path": file
            }
            recordings.append(recording)

def group_participants(recordings):
    participants = {}

    for recording in recordings:
        participant_id = recording["participant_id"]
        diagnosis = recording["diagnosis"]

        participant_key = diagnosis + "_" + participant_id

        if participant_id not in participants:
            participants[participant_key] =






def recordings(dataset_folder):
    for vowel in dataset_folder:
        files = vowel.glob("*.wav")

        for file in files:
            file_name = file.stem
            audio = preprocess_audio(file)
            sliced = slice_voice_area(audio)

            participant = {
                "participant_id": file.stem,
                "features": sliced
            }
            

