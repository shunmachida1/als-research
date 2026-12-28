
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly

# Processes the audio data into mono, and 
# removes the dc offset and resamples the data

# Also finds the start of the audio, and slices the original audio

def load_audio(file_path):
    audio, sample_rate = sf.read(file_path)

    return audio, sample_rate

def convert_to_mono(audio):
    #If audio is already mono
    if audio.ndim == 1: #ndim checks how many channels there are
        return audio
    
    #Finds average of stereo channels
    mono_audio = np.mean(audio, axis = 1)

    return mono_audio

def remove_dc_offset(audio): 
    audio = audio - np.mean(audio)
    return audio

def resample_audio(audio, original_rate, target_rate=16000):
    if original_rate == target_rate:
        return audio
    #Resample to 16000hz
    resampled_audio = resample_poly(
        audio,
        target_rate,
        original_rate
    )

    return resampled_audio

def preprocess_audio(file_path):
    audio, sample_rate = load_audio(file_path)
    audio = convert_to_mono(audio)
    audio = remove_dc_offset(audio)
    audio = resample_audio(audio, sample_rate)

    return audio


def voice_start(audio, frame_length=0.025, target_rate=16000, threshold_db=-20):
    frame = int(frame_length * target_rate)
    num_frames = len(audio) // frame

    if num_frames == 0:
        raise ValueError("recording shorter than one frame")

    frames = audio[:num_frames * frame].reshape(num_frames, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    if rms.max() == 0:
        raise ValueError("recording is silent")

    db = 20 * np.log10(rms / rms.max() + 1e-12)
    active = db > threshold_db

    required_frames = 12  # 0.3 seconds

    for i in range(len(active) - required_frames + 1):
        if np.all(active[i:i + required_frames]):
            return i * frame

    print("no sustained sound")
    return 0


def voice_end(audio, frame_length=0.025, target_rate=16000, threshold_db=-20, silence_duration=0.5):

    frame = int(frame_length * target_rate)
    num_frames = len(audio) // frame

    if num_frames == 0:
        raise ValueError("Audio is too short.")

    frames = audio[:num_frames * frame].reshape(num_frames, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    if rms.max() == 0:
        raise ValueError("Audio contains no sound.")

    db = 20 * np.log10(rms / rms.max() + 1e-12)
    active = db > threshold_db

    start_frame = voice_start(audio, frame_length, target_rate, threshold_db) // frame
    silence_frames = int(silence_duration / frame_length)

    for i in range(start_frame, len(active) - silence_frames + 1):
        if not np.any(active[i:i + silence_frames]):
            return i * frame

    return len(audio)

def slice_voice_area(audio): # Returns the sliced voice area
    frame_start= voice_start(audio) # Sample
    frame_end = voice_end(audio) # Sample

    voice_area = audio[frame_start:frame_end]
    print("Audio Starts: ", frame_start/16000,"Audio Ends: ", frame_end/16000)

    return voice_area
