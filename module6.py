import numpy as np
import matplotlib.pyplot as plt
import librosa

# Module 6: AI Exploration Experiments
print("Module 6: AI Exploration Experiments")
print("-" * 50)

commands = ['yes', 'no', 'up', 'down', 'left', 'right']

# Experiment 1: Add noise and test robustness
print("\nExperiment 1: Robustness to Noise")
for cmd in commands:
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    
    # Add different levels of noise
    noise_levels = [0.01, 0.05, 0.1]
    for noise_level in noise_levels:
        noisy = y + noise_level * np.random.normal(0, 1, len(y))
        rms_original = np.sqrt(np.mean(y**2))
        rms_noisy = np.sqrt(np.mean(noisy**2))
        print(f"{cmd} with noise {noise_level}: RMS {rms_noisy:.4f}")

# Experiment 2: Pitch shift
print("\nExperiment 2: Pitch Shift")
for cmd in commands:
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    
    for steps in [-2, 0, 2]:
        y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=steps)
        spec_cent = np.mean(librosa.feature.spectral_centroid(y=y_shifted, sr=sr))
        print(f"{cmd} pitch shift {steps}: spectral centroid {spec_cent:.2f}")

# Experiment 3: Time stretch
print("\nExperiment 3: Time Stretch")
for cmd in commands:
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    
    for rate in [0.9, 1.0, 1.1]:
        y_stretched = librosa.effects.time_stretch(y, rate=rate)
        duration = len(y_stretched) / sr
        print(f"{cmd} time stretch {rate}: duration {duration:.2f}s")

# Visualization of experiments
fig, axes = plt.subplots(3, 2, figsize=(12, 10))

# Row 1: Original signals
for idx, cmd in enumerate(commands):
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    if idx < 2:
        axes[0, idx].plot(y)
        axes[0, idx].set_title(f'{cmd} (Original)')

# Row 2: With noise
for idx, cmd in enumerate(commands[:2]):
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    y_noisy = y + 0.05 * np.random.normal(0, 1, len(y))
    axes[1, idx].plot(y_noisy)
    axes[1, idx].set_title(f'{cmd} (With Noise)')

# Row 3: Pitch shifted
for idx, cmd in enumerate(commands[:2]):
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=2)
    axes[2, idx].plot(y_shifted)
    axes[2, idx].set_title(f'{cmd} (Pitch Shifted)')

plt.tight_layout()
plt.savefig('output/06_experiments.png')
print("\nSaved: output/06_experiments.png")
plt.close()

print("Module 6 Complete\n")
