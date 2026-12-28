import pywt
import math
import numpy as np

def extract_wpd_features(audio): #Returns relative energy values in audios
    wp = pywt.WaveletPacket(
        data=audio,
        wavelet="db4",
        mode="symmetric",
        maxlevel=5
    )

    nodes = wp.get_level(5, order="freq")

    energies = []

    for node in nodes:
        energy = np.sum(node.data ** 2) #Square to make positive 
        energies.append(energy)

    relative_energies = normalize_energy(energies)

    return relative_energies #relative_energies has all of the energy values inside of it

def normalize_energy(features): # Finds percentages of total energy per feature by taking value/total
    features = np.array(features)
    total_energy = np.sum(features)
    if total_energy == 0:
        raise ValueError("Total Energy is zero. Cannot Normalize")
    relative_energy = features/total_energy



    return relative_energy

