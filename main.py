import subprocess
import sys


def run_script(script_path):
    print("\n" + "=" * 60)
    print(f"Running: {script_path}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=False,
        text=True
    )

    if result.returncode != 0:
        print(f"\nError while running: {script_path}")
        sys.exit(result.returncode)


def main():
    print("Starting Student Performance Prediction Pipeline")

    run_script("ml/src/clean_real_data.py")
    run_script("ml/src/eda_analysis.py")
    run_script("ml/src/feature_engineering.py")
    run_script("ml/src/train_model.py")
    run_script("ml/src/evaluate_model.py")
    run_script("ml/src/predict.py")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()