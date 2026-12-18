
import scipy.io as sio
import matplotlib.pyplot as plt

# Load healthy bearing data
healthy_data = sio.loadmat("data/cwru/normal/97.mat")
healthy_signal = healthy_data["X097_DE_time"].flatten()

# Load inner race faulty bearing data
faulty_data = sio.loadmat("data/cwru/inner_race/105.mat")
faulty_signal = faulty_data["X105_DE_time"].flatten()

# Select first 2000 samples
healthy_signal = healthy_signal[:2000]
faulty_signal = faulty_signal[:2000]

# Create comparison graph
plt.figure(figsize=(12, 7))

plt.subplot(2, 1, 1)
plt.plot(healthy_signal)
plt.title("Healthy Bearing - CWRU")
plt.ylabel("Vibration Amplitude")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(faulty_signal)
plt.title("Inner Race Fault - CWRU")
plt.xlabel("Sample Number")
plt.ylabel("Vibration Amplitude")
plt.grid()

plt.tight_layout()
plt.show()
