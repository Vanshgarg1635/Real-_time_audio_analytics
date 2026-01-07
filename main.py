import subprocess
import sys

print("\n" + "="*60)
print("Real-Time Audio Analytics Project")
print("="*60)

print("\nRunning all modules...\n")

modules = ['module1.py', 'module2.py', 'module3.py', 'module4.py', 'module6.py']

for module in modules:
    print(f"\n>> Running {module}...")
    result = subprocess.run([sys.executable, module], capture_output=False)
    if result.returncode != 0:
        print(f"Error running {module}")
    print()

print("="*60)
print("All modules completed!")
print("="*60)
print("\nOutputs saved in 'output' folder:")
print("  - 01_waveforms.png")
print("  - 02_preprocessing.png")
print("  - 03_model_accuracy.png")
print("  - 04_confusion_matrix.png")
print("  - 04_metrics.png")
print("  - 06_experiments.png")
print("\nModel saved as: model.pkl")
print("\n" + "="*60 + "\n")
