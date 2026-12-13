



The energies of each frequency band represents thousands of coefficients compressed into 1 number: The relative energy

In src/dataset.py, it creates a function that makes a dataset with the headers: participant_id, diagnosis, and 64 headers of features. 
Each recording has 32 frequency bands, in which each band has a number representing the relative energy of the band. In the csv file, each
row represents a participant. Each has an id, a diagnosis(ALS or Healthy Control), and the energies of the frequency bands. 
