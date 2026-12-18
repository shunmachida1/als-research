from pathlib import Path

from audio_preprocessing import preprocess_audio, slice_voice_area
from wavelet_features import extract_wpd_features
from egemaps_features import extract_egemaps_features, smile

import csv

def find_recordings(dataset_folder):
    recordings = []

    for vowel in ["phonationA", "phonationI"]:
        vowel_folder = dataset_folder / vowel

        for file in vowel_folder.glob("*.wav"):
            participant_id = file.stem.split("_")[0]

            if participant_id.startswith("PZ"):
                diagnosis = "ALS"
            else:
                diagnosis = "HC"


            recording = {
                "participant_id": participant_id,
                "diagnosis": diagnosis,
                "vowel": vowel[-1].lower(), #Takes last letter of vowel, and makes it lowercase
                "file_path": file
            }
            recordings.append(recording)
    return recordings

def group_by_participants(recordings):
    participants = {}

    for recording in recordings:
        participant_id = recording["participant_id"]
        participant_key = recording["diagnosis"] + "_" + participant_id

        participants.setdefault(participant_key, {
            "participant_id": participant_id,
            "diagnosis": recording["diagnosis"],
            "a": None,
            "i": None
        })


        vowel = recording["vowel"]
        participants[participant_key][vowel] = recording["file_path"] #Takes vowel and puts the file path in

    return participants

def extract_features(participants):
    dataset = []

    for participant in participants.values():
        features = []

        for vowel in ["a", "i"]:
            file_path = participant[vowel] # Takes "a" file from dictionary 

            audio = preprocess_audio(file_path)
            audio = slice_voice_area(audio)

            egemaps_features = extract_egemaps_features(audio, sample_rate=16000)

            features.extend(egemaps_features)

        for vowel in ["a", "i"]:
            file_path = participant[vowel]

            audio = preprocess_audio(file_path)
            audio = slice_voice_area(audio)

            wpd_features = extract_wpd_features(audio)

            features.extend(wpd_features)

        participant_data = {
            "participant_id": participant["participant_id"],
            "diagnosis": participant["diagnosis"],
            "features": features
        }

        dataset.append(participant_data)


    return dataset

def save_feature_dataset(dataset, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    headers = ["participant_id", "diagnosis"]

    for vowel in ["a", "i"]:
        for feature_name in smile.feature_names:
            headers.append(f"{vowel}_egemaps_{feature_name}")

    for vowel in ["a", "i"]:
        for number in range(1, 33):
            headers.append(f"{vowel}_wpd_{number:02d}")

    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        for participant in dataset:
            row = [
                participant["participant_id"],
                participant["diagnosis"]
            ]

            row.extend(participant["features"])
            writer.writerow(row)
    print(f"Saved dataset to {output_file}")

dataset_folder = Path("data/raw/voc_als")

recordings = find_recordings(dataset_folder)
participants = group_by_participants(recordings)

dataset = extract_features(participants)

save_feature_dataset(
    dataset,
    "data/processed/voc_als_features.csv"
)





            

