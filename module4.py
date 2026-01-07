import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns

# Module 4: Model Evaluation
print("Module 4: Model Evaluation")
print("-" * 50)

# Load model
with open('model.pkl', 'rb') as f:
    model, scaler = pickle.load(f)

# We'll use the test data from module 3
# For evaluation, we'll create test predictions

import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

commands = ['yes', 'no', 'up', 'down', 'left', 'right']

def extract_features(audio_file):
    y, sr = librosa.load(audio_file, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    features = np.concatenate([mfcc_mean, mfcc_std, [np.mean(spec_cent), np.std(spec_cent)], 
                              [np.mean(zcr), np.std(zcr)], [np.mean(rms), np.std(rms)]])
    return features

# Extract and prepare data
X = []
y_labels = []
for idx, cmd in enumerate(commands):
    features = extract_features(f'data/{cmd}.wav')
    X.append(features)
    y_labels.append(idx)

X = np.array(X)
y_labels = np.array(y_labels)

# Extend data
X_extended = []
y_extended = []
for i in range(len(X)):
    X_extended.append(X[i])
    y_extended.append(y_labels[i])
    for _ in range(4):
        noisy = X[i] + np.random.normal(0, 0.01, len(X[i]))
        X_extended.append(noisy)
        y_extended.append(y_labels[i])

X_extended = np.array(X_extended)
y_extended = np.array(y_extended)

X_train, X_test, y_train, y_test = train_test_split(X_extended, y_extended, test_size=0.2, random_state=42)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Predictions
y_pred = model.predict(X_test_scaled)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=commands, yticklabels=commands)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('output/04_confusion_matrix.png')
print("Saved: output/04_confusion_matrix.png")
plt.close()

# Metrics plot
fig, ax = plt.subplots(figsize=(8, 5))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
values = [accuracy, precision, recall, f1]
ax.bar(metrics, values, color=['blue', 'green', 'orange', 'red'])
ax.set_ylabel('Score')
ax.set_title('Model Evaluation Metrics')
ax.set_ylim([0, 1])
for i, v in enumerate(values):
    ax.text(i, v + 0.02, f'{v:.4f}', ha='center')
plt.tight_layout()
plt.savefig('output/04_metrics.png')
print("Saved: output/04_metrics.png")
plt.close()

print("Module 4 Complete\n")
