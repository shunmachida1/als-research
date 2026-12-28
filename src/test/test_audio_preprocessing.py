from utils.audio_preprocessing import slice_voice_area, load_audio, voice_start, preprocess_audio
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

import soundfile as sf

file_path = "data/voc_als/phonationI/PZ092_phonationI.wav" #Has last sound at the end, good test one
file_path = "data/voc_als/phonationI/PZ090_phonationI.wav" #Has sound at the start, good test one
file_path = "data/voc_als/phonationI/PZ092_phonationI.wav" #Has last sound at the end, good test one

audio = preprocess_audio(file_path)
voice_area = slice_voice_area(audio)

sample_rate = 16000

# Create time axes in seconds
original_time = np.arange(len(audio)) / sample_rate
sliced_time = np.arange(len(voice_area)) / sample_rate


# Plot both waveforms
plt.figure(figsize=(14, 8))

plt.subplot(2, 1, 1)
plt.plot(original_time, audio)
plt.title("Original Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(sliced_time, voice_area)
plt.title("Sliced Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.tight_layout()
plt.show()






# original_audio = preprocess_audio(file_path)
# print("Length of audio", len(original_audio))

# print("Before Slice Starts At: ", voice_start(original_audio))

# sliced_audio = slice_voice_area(original_audio) #The actual audio that's going to be fed into model

# print("After Slice Starts At: ", voice_start(sliced_audio))

# sf.write("original.wav", original_audio, 16000)
# sf.write("sliced.wav", sliced_audio, 16000)

# folder = Path("data/voc_als/phonationA")

# wav_files = list(folder.glob("*.wav"))

# minimum = 0


# for file in wav_files[:10]:
#     audio = preprocess_audio(file)
#     voice_start_before = voice_start(audio) #Frame it starts

#     print(file.name, "Before: ", voice_start_before, "Length: ", len(audio))

#     audio = slice_voice_area(audio)
#     voice_start_after = voice_start(audio)

#     print(file.name, "After: ", voice_start_after, "Length: ", len(audio))
    
    
