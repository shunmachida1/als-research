import numpy as np
from pathlib import Path

from extraction.wavelet_features import normalize_energy, extract_wpd_features
from utils.audio_preprocessing import preprocess_audio

from extraction.dataset import find_minsk_recordings
from extraction.dataset import group_by_participants
from extraction.dataset import extract_participant_wpd_features

def test_normalize_energy():
    energies = [100, 200, 300, 400]
    expected = [0.1, 0.2, 0.3, 0.4]

    relative_energy = normalize_energy(energies) #Relative energy is a list

    assert np.allclose(relative_energy, expected)
    print(np.sum(relative_energy))
    print('Relative Energies: ' , relative_energy)
    print("Number of features: ", len(relative_energy))
    assert np.isclose(np.sum(relative_energy), 1.0) #Automatically checks if sum is 1

def test_normalize_energy_32():
    energies = np.arange(1, 33) #Generates random ints to test normalization
    relative_energy = normalize_energy(energies)

    assert len(relative_energy) == 32
    assert np.isclose(np.sum(relative_energy), 1.0)
    print(energies)
    print(relative_energy)
    print(np.sum(relative_energy))

def test_wpd_features():
    file_path = "Minsk2020_ALS_database/HC/131_i.wav"

    audio, thing = preprocess_audio(file_path)

    features = extract_wpd_features(audio)

    print(len(features))
    print(np.sum(features))
    assert np.isclose(np.sum(features), 1.0)



test_wpd_features()