# -----------------------------
# main.py
# Master runner for all scripts
# -----------------------------

import os
import subprocess
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

def run_all_scripts():
    print("🚀 Starting Full Project Pipeline\n")

    for file in sorted(os.listdir(SRC_DIR)):
        # Run only .py files except main.py
        if file.endswith(".py") and file != "main.py":
            file_path = os.path.join(SRC_DIR, file)

            print(f"▶ Running: {file}")
            print("-" * 50)

            result = subprocess.run(
                [sys.executable, file_path],
                capture_output=False
            )

            if result.returncode != 0:
                print(f"\n❌ Error occurred in {file}")
                print("⛔ Pipeline stopped")
                return

            print(f"✅ Finished: {file}\n")

    print("🎉 All scripts executed successfully!")

if __name__ == "__main__":
    run_all_scripts()
