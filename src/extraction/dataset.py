from pathlib import Path
from src.utils.audio_preprocessing import preprocess_audio, slice_voice_area
from src.extraction.wavelet_features import extract_wpd_features
from src.extraction.egemaps_features import extract_egemaps_features, smile

import csv

def find_minsk_recordings(dataset_folder): #Takes dictionaries and puts them in a list
    recordings = []

    for diagnosis in ["ALS", "HC"]: # Diagnosis is ALS or HC
        diagnosis_folder = dataset_folder / diagnosis

        for file_path in diagnosis_folder.glob("*.wav"): #Finds every wav file

            filename = file_path.stem

            participant_id = filename.split("_")[0]
            vowel = filename.split("_")[1]

            recording = {
                "participant_id": participant_id,
                "diagnosis": diagnosis,
                "vowel": vowel,
                "file_path": file_path
            }

            recordings.append(recording)

    return recordings

def find_voc_recordings(dataset_folder):
    recordings = []

    for vowel in ["phonationA", "phonationI"]:
        vowel_folder = dataset_folder / vowel

        for file in vowel_folder.glob("*.wav"):
            participant_id = file.stem.split("_")[0]

            if participant_id.startswith("PZ"):
                diagnosis = "ALS"
            elif participant_id.startswith("CT"):
                diagnosis = "HC"
            else:
                continue


            recording = {
                "participant_id": participant_id,
                "diagnosis": diagnosis,
                "vowel": vowel[-1].lower(), #Takes last letter of vowel, and makes it lowercase
                "file_path": file
            }
            recordings.append(recording)
    return recordings



def group_by_participants(recordings): #Attaches files to the vowels in the dictionary

    participants = {}

    for recording in recordings:
        participant_id = recording["participant_id"] #Uses Dictionary to find the ids
        diagnosis = recording["diagnosis"]

        participant_key = diagnosis + "_" + participant_id

        if participant_key not in participants:
            participants[participant_key] = {
                "participant_id": participant_id,
                "diagnosis": diagnosis,
                "a": None,
                "i": None,
            }

        vowel = recording["vowel"]
        participants[participant_key][vowel] = recording["file_path"]

    return participants

def extract_participant_wpd_features(participants):
    dataset = []

    for participant in participants.values(): #loop through all participants and vowels, extract features
        features = []
        for vowel in ["a", "i"]:
            file_path = participant[vowel]
            audio = preprocess_audio(file_path)
            print("before slicing")
            audio = slice_voice_area(audio)
            print("after slicing")

            wpd_features = extract_wpd_features(audio)

            features.extend(wpd_features) # Extend instead of append so each feature gets added independently

        participant_data = {
            "participant_id": participant["participant_id"],
            "diagnosis": participant["diagnosis"],
            "features": features
        }

        dataset.append(participant_data)

    return dataset

def extract_participant_egemaps_features(participants):
    dataset = []

    for participant in participants.values():
        features = []

        for vowel in ["a", "i"]:
            file_path = participant[vowel]

            audio = preprocess_audio(file_path)
            audio = slice_voice_area(audio)

            egemaps_features = extract_egemaps_features(
                audio, sample_rate=16000
            )

            features.extend(egemaps_features)

        participant_data = {
            "participant_id": participant["participant_id"],
            "diagnosis": participant["diagnosis"],
            "features": features
        }

        dataset.append(participant_data)

    return dataset

def save_wpd_dataset(dataset, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    headers = ["participant_id", "diagnosis"]

    for vowel in ["a", "i"]: #Appends file name to headers
        for number in range(1,33):
            headers.append(f"{vowel}_wpd_{number:02d}") #02d makes numbers 2 digits long


    with open(output_file, "w", newline = "") as file:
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

def save_egemaps_dataset(dataset, output_file):

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    headers = ["participant_id", "diagnosis"]

    for vowel in ["a", "i"]:
        for feature_name in smile.feature_names:
            headers.append(f"{vowel}_{feature_name}")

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