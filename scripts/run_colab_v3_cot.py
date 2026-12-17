"""Stage A Runner: Execute Study 3 (v3_cot) 3-Seed CoT QLoRA + 3B/7B Suite on active Colab T4 (`ivl-topconf`)."""

from __future__ import annotations

import pathlib
import subprocess
import tempfile
import zipfile

from scripts.sync_and_prep_muir import pack_repo

REMOTE_V3_DRIVER = """
import os, pathlib, signal, subprocess, sys, threading, time, zipfile

# Reclaim any orphaned GPU child processes from interrupted runs (never kill our own kernel PID)
my_pid = os.getpid()
out_pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
for line in out_pids.splitlines():
    line = line.strip()
    if line.isdigit() and int(line) != my_pid:
        try:
            os.kill(int(line), signal.SIGKILL)
            print(f"[GPU CLEANUP] Killed orphaned GPU pid={line}", flush=True)
        except ProcessLookupError:
            pass
time.sleep(1.0)

repo_dir = pathlib.Path("/content/inline-vlm-lab")
with zipfile.ZipFile("/content/inline_vlm_lab_v345.zip", "r") as zf:
    zf.extractall(repo_dir)
os.chdir(repo_dir)

stop_hb = threading.Event()
def _heartbeat():
    t0 = time.time()
    while not stop_hb.wait(45.0):
        print(f"[HEARTBEAT v3_cot] elapsed={int(time.time() - t0)}s", flush=True)

hb_thread = threading.Thread(target=_heartbeat, daemon=True)
hb_thread.start()

try:
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    exp_root = pathlib.Path("/content/exp_v3_cot")
    cmd = [
        sys.executable, "-m", "training.suite_v3_cot",
        "--exp-root", str(exp_root),
        "--seeds", "42", "43", "44",
        "--epochs", "2",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"suite_v3_cot failed with exit code {rc}")

    out_zip = pathlib.Path("/content/v3_cot_results_bundle.zip")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in exp_root.rglob("*"):
            if (
                fp.is_file()
                and "data" not in fp.parts
                and "dataset" not in fp.parts
                and fp.suffix not in (".safetensors", ".bin")
                and fp.name != "tokenizer.json"
            ):
                zf.write(fp, fp.relative_to(exp_root).as_posix())
    print("V3_COT_BUNDLE_READY:", out_zip, round(out_zip.stat().st_size / 1e6, 2), "MB", flush=True)
finally:
    stop_hb.set()
"""


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    local_v3 = repo_root / "runs" / "v3_cot_results"
    local_v3.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        z_p = tmp_p / "inline_vlm_lab_v345.zip"
        drv_p = tmp_p / "run_v3.py"
        pack_repo(repo_root, z_p)
        drv_p.write_text(REMOTE_V3_DRIVER, encoding="utf-8")

        print("[1/3] Uploading updated repo to ivl-topconf...", flush=True)
        subprocess.run(["colab", "upload", "-s", "ivl-topconf", str(z_p), "/content/inline_vlm_lab_v345.zip"], check=True)
        print("[2/3] Executing Study 3 (v3_cot) 3-seed QLoRA + 3B/7B CoT sweep on ivl-topconf (with auto-reconnect)...", flush=True)
        for attempt in range(1, 9):
            res = subprocess.run(["colab", "exec", "-s", "ivl-topconf", "--timeout", "1800", "-f", str(drv_p)])
            if res.returncode == 0:
                break
            print(f"[AUTO-RECONNECT v3_cot] Attempt {attempt}/8 disconnected (rc={res.returncode}); refreshing session & resuming checkpoints...", flush=True)
            subprocess.run(["colab", "status", "-s", "ivl-topconf"], check=False)
            subprocess.run(["colab", "restart-kernel", "-s", "ivl-topconf"], check=False)
        else:
            raise RuntimeError("Study 3 exceeded 8 auto-reconnect attempts.")
        dest_zip = local_v3 / "v3_cot_results_bundle.zip"
        print(f"[3/3] Downloading Study 3 results to {dest_zip}...", flush=True)
        subprocess.run(["colab", "download", "-s", "ivl-topconf", "/content/v3_cot_results_bundle.zip", str(dest_zip)], check=True)

    with zipfile.ZipFile(dest_zip, "r") as zf:
        zf.extractall(local_v3)
    dest_zip.unlink(missing_ok=True)
    print("STUDY_3_COMPLETE_AND_EXTRACTED:", local_v3, flush=True)


if __name__ == "__main__":
    main()
