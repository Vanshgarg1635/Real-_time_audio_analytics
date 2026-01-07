import librosa
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pickle

# Module 3: Feature Extraction and ML Model
print("Module 3: Feature Extraction and Model Training")
print("-" * 50)

commands = ['yes', 'no', 'up', 'down', 'left', 'right']

def extract_features(audio_file):
    y, sr = librosa.load(audio_file, sr=16000)
    
    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    
    # Spectral centroid
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spec_cent_mean = np.mean(spec_cent)
    spec_cent_std = np.std(spec_cent)
    
    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)
    
    # RMS energy
    rms = librosa.feature.rms(y=y)[0]
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)
    
    # Combine features
    features = np.concatenate([
        mfcc_mean, mfcc_std,
        [spec_cent_mean, spec_cent_std],
        [zcr_mean, zcr_std],
        [rms_mean, rms_std]
    ])
    
    return features

# Extract features for all files
X = []
y_labels = []

for idx, cmd in enumerate(commands):
    audio_file = f'data/{cmd}.wav'
    features = extract_features(audio_file)
    X.append(features)
    y_labels.append(idx)
    print(f"Extracted features from {cmd}: {len(features)} features")

X = np.array(X)
y_labels = np.array(y_labels)

# Create more samples by adding noise
X_extended = []
y_extended = []

for i in range(len(X)):
    X_extended.append(X[i])
    y_extended.append(y_labels[i])
    
    # Add with noise
    for _ in range(4):
        noisy = X[i] + np.random.normal(0, 0.01, len(X[i]))
        X_extended.append(noisy)
        y_extended.append(y_labels[i])

X_extended = np.array(X_extended)
y_extended = np.array(y_extended)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_extended, y_extended, test_size=0.2, random_state=42
)

# Normalize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train SVM
model = SVC(kernel='rbf', C=1.0, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)

print(f"\nTraining Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy: {test_acc:.4f}")

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump((model, scaler), f)
print("Model saved to model.pkl")

# Plot
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(['Training', 'Testing'], [train_acc, test_acc], color=['green', 'blue'])
ax.set_ylabel('Accuracy')
ax.set_title('Model Performance')
ax.set_ylim([0, 1])
for i, v in enumerate([train_acc, test_acc]):
    ax.text(i, v + 0.02, f'{v:.4f}', ha='center')
plt.tight_layout()
plt.savefig('output/03_model_accuracy.png')
print("Saved: output/03_model_accuracy.png")
plt.close()

print("Module 3 Complete\n")
