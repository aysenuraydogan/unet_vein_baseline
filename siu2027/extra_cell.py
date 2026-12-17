# Executed in the notebook with exec(); needs DRIVE and RUNS from the setup cells.
import shutil, subprocess
for f in ["eval_extra.py", "photometric.py", "mobileattention.py"]:
    shutil.copy(f"{DRIVE}/{f}", f"/content/work/{f}")
EXTRA = f"{RUNS}/_extra"
for args in (["run", "--runs", RUNS, "--data-root", "/content/cubital512", "--out", EXTRA],
             ["summary", "--runs", RUNS, "--out", EXTRA]):
    p = subprocess.Popen(["python", "-u", "eval_extra.py", *args], cwd="/content/work",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "Warning" not in line:
            print(line, end="")
    print("exit code", p.wait())
print("EXTRA DONE")
