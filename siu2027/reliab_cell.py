# Executed in the notebook with exec(); needs DRIVE and RUNS.
import shutil, subprocess
for f in ["eval_reliability.py", "eval_extra.py", "photometric.py", "mobileattention.py"]:
    shutil.copy(f"{DRIVE}/{f}", f"/content/work/{f}")
OUT = f"{RUNS}/_reliab"
for args in (["run", "--runs", RUNS, "--data-root", "/content/cubital512", "--out", OUT],
             ["summary", "--out", OUT]):
    p = subprocess.Popen(["python", "-u", "eval_reliability.py", *args], cwd="/content/work",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Warning" not in line:
            print(line, end="")
    print("exit code", p.wait())
print("RELIAB DONE")
