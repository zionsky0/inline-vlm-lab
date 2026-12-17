"""Stage B Runner: Execute Studies 4 & 5 (Cross-Architecture 1D/3D-RoPE + Real-World MUIRBENCH) on Colab T4."""

from __future__ import annotations

import pathlib
import subprocess
import tempfile
import zipfile

from scripts.sync_and_prep_muir import pack_repo

REMOTE_V45_DRIVER = """
import os, pathlib, signal, subprocess, sys, threading, time, zipfile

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
        print(f"[HEARTBEAT v4_v5] elapsed={int(time.time() - t0)}s", flush=True)

hb_thread = threading.Thread(target=_heartbeat, daemon=True)
hb_thread.start()

try:
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    exp_root = pathlib.Path("/content/exp_v4_v5")
    muir_v2_flag = exp_root / "muir_direct_v2.flag"
    if not muir_v2_flag.is_file():
        for stale in list((exp_root / "evals").glob("*_muir_*")) + [exp_root / "dataset_muirbench" / "muir.done"]:
            if stale.is_file():
                stale.unlink()
                print(f"[MUIR DIRECT-MCQ RESET] Removed stale truncated file: {stale.name}", flush=True)
        exp_root.mkdir(parents=True, exist_ok=True)
        muir_v2_flag.write_text("direct_mcq_96tok", encoding="utf-8")

    cmd = [
        sys.executable, "-m", "training.suite_v4_v5",
        "--exp-root", str(exp_root),
        "--muir-per-task", "20",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"suite_v4_v5 failed with exit code {rc}")

    out_zip = pathlib.Path("/content/v4_v5_results_bundle.zip")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in exp_root.rglob("*"):
            if (
                fp.is_file()
                and "data" not in fp.parts
                and "dataset_s1" not in fp.parts
                and "dataset_v3_cot" not in fp.parts
            ):
                zf.write(fp, fp.relative_to(exp_root).as_posix())
    print("V4_V5_BUNDLE_READY:", out_zip, round(out_zip.stat().st_size / 1e6, 2), "MB", flush=True)
finally:
    stop_hb.set()
"""


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    local_v45 = repo_root / "runs" / "v4_v5_results"
    local_v45.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        z_p = tmp_p / "inline_vlm_lab_v345.zip"
        drv_p = tmp_p / "run_v45.py"
        pack_repo(repo_root, z_p)
        drv_p.write_text(REMOTE_V45_DRIVER, encoding="utf-8")

        print("[1/3] Uploading updated repo to ivl-topconf...", flush=True)
        subprocess.run(["colab", "upload", "-s", "ivl-topconf", str(z_p), "/content/inline_vlm_lab_v345.zip"], check=True)
        print("[2/3] Executing Studies 4 & 5 (Cross-Arch + MUIRBENCH) on ivl-topconf (with auto-reconnect)...", flush=True)
        for attempt in range(1, 9):
            res = subprocess.run(["colab", "exec", "-s", "ivl-topconf", "--timeout", "1800", "-f", str(drv_p)])
            if res.returncode == 0:
                break
            print(f"[AUTO-RECONNECT v4_v5] Attempt {attempt}/8 disconnected (rc={res.returncode}); refreshing session & resuming checkpoints...", flush=True)
            subprocess.run(["colab", "status", "-s", "ivl-topconf"], check=False)
            subprocess.run(["colab", "restart-kernel", "-s", "ivl-topconf"], check=False)
        else:
            raise RuntimeError("Studies 4 & 5 exceeded 8 auto-reconnect attempts.")
        dest_zip = local_v45 / "v4_v5_results_bundle.zip"
        print(f"[3/3] Downloading Studies 4 & 5 results to {dest_zip}...", flush=True)
        subprocess.run(["colab", "download", "-s", "ivl-topconf", "/content/v4_v5_results_bundle.zip", str(dest_zip)], check=True)

    with zipfile.ZipFile(dest_zip, "r") as zf:
        zf.extractall(local_v45)
    dest_zip.unlink(missing_ok=True)
    print("STUDIES_4_5_COMPLETE_AND_EXTRACTED:", local_v45, flush=True)


if __name__ == "__main__":
    main()
