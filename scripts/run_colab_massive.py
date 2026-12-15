"""Run the massive T4 suite on Google Colab via `colab` CLI from your local terminal.

Usage (one command in PowerShell):
    cd c:\\Users\\zions\\Documents\\Projects\\01_AI_MachineLearning\\inline-vlm-lab
    uv run python scripts/run_colab_massive.py --preset massive
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import tempfile
import zipfile

REMOTE_DRIVER = """
import os, pathlib, shutil, subprocess, sys, zipfile

subprocess.run(["nvidia-smi"], check=True)
repo_dir = pathlib.Path("/content/inline-vlm-lab")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
repo_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/inline_vlm_lab.zip", "r") as zf:
    zf.extractall(repo_dir)
os.chdir(repo_dir)

pkgs = [
    "pydantic>=2.7", "pillow>=10.3", "matplotlib>=3.8",
    "transformers>=4.49.0", "peft>=0.14.0", "bitsandbytes>=0.45.0",
    "accelerate>=1.3.0", "qwen-vl-utils",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)

exp_root = pathlib.Path("/content/exp_out")
subprocess.run([
    sys.executable, "-m", "training.suite",
    "--preset", "{preset}",
    "--exp-root", str(exp_root),
    "--model-id", "{model_id}",
    "--seed", "42",
], check=True)

# Package report, eval JSONLs, plots, and adapters into one zip for fast download
out_zip = pathlib.Path("/content/results_bundle.zip")
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in exp_root.rglob("*"):
        if p.is_file() and "data" not in p.parts and "_smoke_tmp" not in p.parts:
            zf.write(p, p.relative_to(exp_root).as_posix())
print("BUNDLE_READY:", out_zip, out_zip.stat().st_size, "bytes", flush=True)
"""


def _pack_repo(repo_root: pathlib.Path, out_zip: pathlib.Path) -> None:
    include_dirs = ("core", "training", "benchmarks", "tests")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("pyproject.toml", "README.md"):
            if (repo_root / f).is_file():
                zf.write(repo_root / f, f)
        for d in include_dirs:
            for p in (repo_root / d).rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and "datasets" not in p.parts:
                    zf.write(p, p.relative_to(repo_root).as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision T4, run inline-vlm-lab suite, download results, stop VM.")
    parser.add_argument("--preset", choices=["quick", "standard", "massive"], default="massive")
    parser.add_argument("--session", default="ivl-t4")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    local_out_dir = repo_root / "runs" / f"t4_{args.preset}_results"
    local_out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        repo_zip = tmp_path / "inline_vlm_lab.zip"
        driver_py = tmp_path / "remote_driver.py"
        _pack_repo(repo_root, repo_zip)
        driver_py.write_text(
            REMOTE_DRIVER.format(preset=args.preset, model_id=args.model_id),
            encoding="utf-8",
        )

        print(f"[1/5] Provisioning Colab {args.gpu} session '{args.session}'...")
        subprocess.run(["colab", "new", "-s", args.session, "--gpu", args.gpu], check=True)
        try:
            print("[2/5] Uploading repo bundle...")
            subprocess.run(["colab", "upload", "-s", args.session, str(repo_zip), "/content/inline_vlm_lab.zip"], check=True)

            print(f"[3/5] Running '{args.preset}' suite on Colab {args.gpu} (smoke test -> train -> probe -> report)...")
            subprocess.run(["colab", "exec", "-s", args.session, "-f", str(driver_py)], check=True)

            bundle_local = local_out_dir / "results_bundle.zip"
            print(f"[4/5] Downloading results bundle to {bundle_local}...")
            subprocess.run(["colab", "download", "-s", args.session, "/content/results_bundle.zip", str(bundle_local)], check=True)
            with zipfile.ZipFile(bundle_local, "r") as zf:
                zf.extractall(local_out_dir)
            print(f"Extracted results to {local_out_dir}")
        finally:
            print(f"[5/5] Stopping Colab session '{args.session}' (zero idle burn)...")
            subprocess.run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
