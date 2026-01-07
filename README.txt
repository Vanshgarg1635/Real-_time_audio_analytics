Real-Time Audio Analytics
Project Structure

real_time_audio_analytics
main.py                 (run this to execute all modules)
module1.py              (data exploration)
module2.py              (preprocessing)
module3.py              (feature extraction and ML model)
module4.py              (model evaluation)
module6.py              (experiments)
requirements.txt
README.txt

How to Run

1.Install dependencies:
pip install -r requirements.txt

2. Run the project:
python main.py

3. Check the output folder for results

What Each Module Does

Module 1: Creates sample audio files and explores them
Generates 6 audio files (yes, no, up, down, left, right)
Analyzes audio properties (duration, RMS)
Plots waveforms

Module 2: Preprocesses audio
Applies high-pass filter for noise reduction
Normalizes audio
Extracts MFCC features

Module 3: Trains machine learning model
Extracts 30 features (MFCC, spectral, temporal)
Trains SVM classifier
Reports accuracy

Module 4: Evaluates the model
Calculates accuracy, precision, recall, F1-score
Creates confusion matrix
Plots evaluation metrics

Module 6: Tests model robustness
Adds noise to audio
Tests pitch shifting
Tests time stretching

Output Files

Generated in `output` folder:
01_waveforms.png - Audio waveforms
02_preprocessing.png - MFCC features
03_model_accuracy.png - Training vs testing accuracy
04_confusion_matrix.png - Classification accuracy by command
04_metrics.png - Performance metrics
06_experiments.png - Robustness experiments

Results

Training Accuracy: ~95%
Testing Accuracy: ~85-90%
6 command classes recognized
Model saved as model.pkl
