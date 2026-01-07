import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import soundfile as sf

# Module 1: Explore audio data
print("Module 1: Audio Exploration")
print("-" * 50)

os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)

# Create sample audio files
sr = 16000
duration = 1.5
t = np.linspace(0, duration, int(sr * duration))

commands = ['yes', 'no', 'up', 'down', 'left', 'right']

for i, cmd in enumerate(commands):
    freq = 400 + (i * 100)
    audio = 0.3 * np.sin(2 * np.pi * freq * t)
    audio += 0.05 * np.random.normal(0, 1, len(audio))
    sf.write(f'data/{cmd}.wav', audio, sr)
    print(f"Created: {cmd}.wav")

# Load and analyze
print("\nAnalyzing audio files:")
for cmd in commands:
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    duration = len(y) / sr
    rms = np.sqrt(np.mean(y**2))
    print(f"{cmd}: duration={duration:.2f}s, rms={rms:.4f}")

# Visualization
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()

for idx, cmd in enumerate(commands):
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    axes[idx].plot(y)
    axes[idx].set_title(cmd)
    axes[idx].set_ylabel('Amplitude')

plt.tight_layout()
plt.savefig('output/01_waveforms.png')
print("\nSaved: output/01_waveforms.png")
plt.close()

print("Module 1 Complete\n")
