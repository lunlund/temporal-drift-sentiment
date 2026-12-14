"""Demo entry point: python demo/demo.py [--model lstm] [--period P2] [--data large|small]

Loads a pretrained checkpoint, classifies the reviews in demo/sample_reviews.txt
and writes the predictions to results/demo/. Works from any working directory.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO_ROOT)  # all paths in src/config.py are relative to the repo root
sys.path.insert(0, REPO_ROOT)

from src.demo import main  # noqa: E402

if __name__ == "__main__":
    main()
