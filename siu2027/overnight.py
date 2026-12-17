# Executed inside the notebook with exec(); uses the notebook's run(), RUNS and DRIVE.
import shutil, subprocess
shutil.copy(f"{DRIVE}/analyze.py", "/content/work/analyze.py")
PAPER = f"{RUNS}/_paper"


def analyze(*args):
    r = subprocess.run(["python", "analyze.py", *args, "--runs", RUNS, "--out", PAPER],
                       cwd="/content/work", capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:])


# 1) seed-42 table + figures as soon as M5b is done
analyze("table")
analyze("curves", "--seed", "42")
analyze("qual", "--seed", "42", "--n", "2")

# 2) extra seeds for the main comparison (M2-M5), table refreshed after each seed
for SEED in [7, 123]:
    COMMON = (f"--data-root /content/cubital512 --seed {SEED} --batch-size 8 "
              f"--epochs 60 --patience 12 --num-workers 4")
    for name in ["M2_base", "M3_photo", "M4_pair", "M5_consist"]:
        try:
            run(name)
        except Exception as e:  # keep the queue going
            print("FAILED", name, SEED, e)
    analyze("table")
import datetime, pathlib
pathlib.Path(PAPER).mkdir(parents=True, exist_ok=True)
pathlib.Path(f"{PAPER}/OVERNIGHT_DONE.txt").write_text(f"done {datetime.datetime.now().isoformat()}\n")
print("OVERNIGHT QUEUE DONE")
# Release the GPU runtime so it stops using compute units (Drive copies are already written).
import time
from google.colab import drive as _drive, runtime as _runtime
_drive.flush_and_unmount()
time.sleep(30)
_runtime.unassign()
