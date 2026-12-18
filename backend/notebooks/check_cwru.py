
import scipy.io as sio

# Load the healthy bearing data
data = sio.loadmat("data/cwru/normal/97.mat")

# Find the vibration signal
keys = [k for k in data.keys() if "DE_time" in k]

print("Keys found:", keys)

# Extract the signal
signal = data[keys[0]].flatten()

print("Number of samples:", len(signal))
print("First 10 values:", signal[:10])
