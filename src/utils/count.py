from pathlib import Path


pathA = Path("data/raw/voc_als/phonationA")
pathI = Path("data/raw/voc_als/phonationI")

Afiles = list(pathA.glob("*.wav"))
Ifiles = list(pathI.glob("*.wav"))

hc = 0
als = 0

for file in Afiles + Ifiles:
    stem = file.stem
    if stem.startswith("CT"):
        hc += 1
    elif stem.startswith("PZ"):
        als += 1

print("als", als)
print("hc", hc)

print("A: ", len(Afiles))
print("I: ", len(Ifiles))

print(len(Afiles) + len(Ifiles))
