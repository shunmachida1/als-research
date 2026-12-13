import numpy as np

numbers = np.array([0, 2, 3, 4, 1, 2, 8,2, 4, 6, 2, 3, 1, 5,1, 6 ,3, 6,1 , 6])

samples_per_frame = 3
frame_length = len(numbers) // samples_per_frame

frames = numbers[:samples_per_frame * frame_length]
frames = frames.reshape(frame_length,3)

shun = np.mean((frames * 2), axis=1)

for i in range(len(shun)):
    print(shun[i])