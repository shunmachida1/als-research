from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from audio_preprocessing import preprocess_audio, voice_start, voice_end


folder = Path("data/raw/voc_als")

for name in ["PZ056_phonationI.wav"]:
    file = next(folder.rglob(name))
    audio = preprocess_audio(file)

    # Calculate RMS for each 25 ms frame
    frame = 400
    frames = audio[:len(audio) // frame * frame].reshape(-1, frame)

    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    db = 20 * np.log10(rms / rms.max() + 1e-12)

    # Get current segmentation boundaries
    start = voice_start(audio)
    end = voice_end(audio)

    print(f"\n{name}")
    print("Start:", start / 16000)
    print("End:", end / 16000)
    print("Duration:", len(audio) / 16000)
    print("Sliced:", (end - start) / 16000)

    # Plot RMS activity
    plt.figure(figsize=(12, 4))
    plt.plot(np.arange(len(db)) * 0.025, db)
    plt.axhline(-28, linestyle="--", label="Threshold (-28 dB)")
    plt.axvline(start / 16000, linestyle="--", label="Start")
    plt.axvline(end / 16000, linestyle="--", label="End")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Relative RMS (dB)")
    plt.title(name)
    plt.legend()
    plt.grid()
    plt.show()