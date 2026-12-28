from pathlib import Path
from extraction.dataset import find_minsk_recordings, group_by_participants

project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "Minsk2020_ALS_database"

recordings = find_minsk_recordings(dataset_folder)
participants = group_by_participants(recordings)

als_count = 0
hc_count = 0
missing_recordings = []

for participant_key, data in participants.items():

    if data["diagnosis"] == "ALS":
        als_count += 1
    else:
        hc_count += 1

    if data["a"] is None or data["i"] is None:
        missing_recordings.append(participant_key)

print("ALS participants:", als_count)
print("HC participants:", hc_count)
print("Participants missing recordings:", missing_recordings)

print("Total recordings:", len(recordings))
print("Total participants:", len(participants))

print("\nFirst five participants:")

for participant_id, data in list(participants.items())[:5]:
    print(participant_id, data)
