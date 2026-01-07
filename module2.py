import librosa
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Module 2: Preprocessing
print("Module 2: Audio Preprocessing")
print("-" * 50)

commands = ['yes', 'no', 'up', 'down', 'left', 'right']

def preprocess_audio(audio_file):
    y, sr = librosa.load(audio_file, sr=16000)
    
    # Remove noise - simple high pass filter
    sos = signal.butter(4, 80, 'hp', fs=sr, output='sos')
    y_filtered = signal.sosfilt(sos, y)
    
    # Normalize
    y_normalized = y_filtered / np.max(np.abs(y_filtered))
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=y_normalized, sr=sr, n_mfcc=13)
    
    return y_normalized, mfcc

# Process all files
results = []
for cmd in commands:
    audio_file = f'data/{cmd}.wav'
    y_norm, mfcc = preprocess_audio(audio_file)
    results.append({
        'command': cmd,
        'mfcc_mean': np.mean(mfcc),
        'mfcc_std': np.std(mfcc)
    })
    print(f"Processed {cmd}: MFCC mean={np.mean(mfcc):.4f}")

# Visualize preprocessing
fig, axes = plt.subplots(3, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, cmd in enumerate(commands):
    y, sr = librosa.load(f'data/{cmd}.wav', sr=16000)
    y_norm, mfcc = preprocess_audio(f'data/{cmd}.wav')
    
    axes[idx].imshow(mfcc, aspect='auto', cmap='viridis')
    axes[idx].set_title(f'{cmd} - MFCC')
    axes[idx].set_ylabel('MFCC Coefficient')

plt.tight_layout()
plt.savefig('output/02_preprocessing.png')
print("Saved: output/02_preprocessing.png")
plt.close()

print("Module 2 Complete\n")
