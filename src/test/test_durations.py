from pathlib import Path

from utils.audio_preprocessing import (
    preprocess_audio,
    voice_start,
    voice_end
)

folder = Path("data/raw/voc_als")

recordings = [
    "PZ032_phonationI.wav",
    "PZ043_phonationI.wav",
    "CT027_phonationI.wav",
    "CT043_phonationI.wav",
    "PZ056_phonationI.wav",
    "PZ032_phonationA.wav",
    "PZ043_phonationA.wav",
    "CT027_phonationA.wav",
    "CT043_phonationA.wav",
    "PZ056_phonationA.wav"
]

for name in recordings:
    matches = list(folder.rglob(name))

    if not matches:
        print(f"\n{name}: FILE NOT FOUND")
        continue

    audio = preprocess_audio(matches[0])

    start = voice_start(audio)
    end = voice_end(audio)

    duration = len(audio) / 16000
    sliced_duration = (end - start) / 16000

    print(f"\n{name}")
    print(f"Start: {start / 16000:.3f}s")
    print(f"End: {end / 16000:.3f}s")
    print(f"Original duration: {duration:.3f}s")
    print(f"Sliced duration: {sliced_duration:.3f}s")
    print(f"Removed duration: {duration - sliced_duration:.3f}s")