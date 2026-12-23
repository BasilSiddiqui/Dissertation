"""Egyptian figures: the same plotting code as angoss_3b_graphs.py."""
import os
import runpy
from pathlib import Path

os.environ["FRAUD_DATASET"] = "egypt"
runpy.run_path(str(Path(__file__).with_name("angoss_3b_graphs.py")), run_name="__main__")
os.environ.pop("FRAUD_DATASET")
