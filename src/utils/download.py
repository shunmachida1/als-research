#Downloads the VOC-ALS dataset

import synapseclient
import synapseutils
from pathlib import Path
from getpass import getpass

syn = synapseclient.Synapse()

token = getpass("Enter your Synapse token: ")
syn.login(authToken=token)

print("Logged in successfully!")

# Download location
download_dir = Path("data/voc_als")
download_dir.mkdir(parents=True, exist_ok=True)

print("Starting VOC-ALS download...")

files = synapseutils.syncFromSynapse(
    syn,
    "syn53009474",
    path=str(download_dir)
)

print(f"Download complete! Synced {len(files)} files.")