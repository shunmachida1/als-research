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

def voice_start(audio,frame_length=0.025, target_rate=16000, threshold_db=-26): #Find where the audio actually starts

    #Determines how much audio we analyze at a time
    #16000 * 0.025 = 400; There are 40 slices of 400 frames per second
    #
    #audio is split into 40 frames per second
    #Each frame has 400 audio samples

    #Frame 0 = audio[0:400]
    #Frame 1 = audio[400:800]
    #Frame 2 = audio[800:1200]
    #Frame 3 = audio[1200:1600]
    #...
    #frames[115]  # audio[46000:46400]

    frame = int(frame_length * target_rate) #Each frame contains 400 samples(values) from audio
    num_frames = len(audio) // frame #How many slices there are in audio
    
    if num_frames == 0:
        raise ValueError("recording shorter than one frame")
    
    frames = audio[:num_frames * frame].reshape(num_frames, frame)
    
    rms = np.sqrt(np.mean(frames ** 2, axis=1)) #Calculate the RMS; One RMS per frame. rms is a list
    
    if rms.max() == 0:
        raise ValueError("recording is silent brutha")
    
    db = 20 * np.log10(rms / rms.max() + 1e-12)  #Calculate decibles off of rms, then take the portortions of largest rms
    # db is a list, which contains one value per frame; 
    # db = [1, 3, -2, 5, -3]
    # db[0] = 1 
    # db[1] = 3
    
    #voice = np.where(db > threshold_db)[0] #Returns the indexs of frames that has a decible rating of above the threshold

    active = db > threshold_db

    for i in range(len(active) - 5): # Only if the db is over the threshold for over 6 frames
        if np.all(active[i:i+6]):
            return i * frame #Returns the sample the audio starts

    print("no sustained sound")

    return 0

def voice_end(audio, frame_length=0.025, target_rate=16000, threshold_db=-28):
    frame = int(frame_length * target_rate)
    num_frames = len(audio) // frame
    
    if num_frames == 0:
        raise ValueError("recording shorter than one frame")
    
    frames = audio[:num_frames * frame].reshape(num_frames, frame)
    
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    if rms.max() == 0:
        raise ValueError("recording is silent brutha")
    
    db = 20 * np.log10(rms / rms.max() + 1e-12)

    active = db > threshold_db

    counter = 0

    start_frame = voice_start(audio) // frame #Frame the audio starts

    for i in range(start_frame, len(active)):
        if not active[i]:
            counter += 1

        else:
            counter = 0

        if counter >= 5:
            return (i-4) * frame # Returns the sample the audio ends    
        
    
    print("audio cuts off at the end, doesn't have trailing silence")
    return len(audio) #If the audio doesn't end, return the entire length of audio

def slice_voice_area(audio): # Returns the sliced voice area
    frame_start= voice_start(audio) # Sample
    frame_end = voice_end(audio) # Sample

    voice_area = audio[frame_start:frame_end]
    print("Audio Starts: ", frame_start/16000,"Audio Ends: ", frame_end/16000)

    return voice_area
     