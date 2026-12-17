"""Pack current inline-vlm-lab repo, upload to active Colab session, build MUIRBENCH slice, and pull locally."""

from __future__ import annotations

import pathlib
import subprocess
import tempfile
import zipfile

REMOTE_PREP = """
import os, pathlib, shutil, subprocess, sys, zipfile

repo_dir = pathlib.Path("/content/inline-vlm-lab")
if repo_dir.exists():
    shutil.rmtree(repo_dir)
repo_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/inline_vlm_lab_v345.zip", "r") as zf:
    zf.extractall(repo_dir)
os.chdir(repo_dir)

def run_streamed(cmd):
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {cmd}")

# Run pytest on Colab VM first to guarantee 100% parity
run_streamed([sys.executable, "-m", "pip", "install", "-q", "pytest", "python-dotenv", "httpx", "fastapi"])
run_streamed([sys.executable, "-m", "pytest", "-q"])

# Build 240-sample stratified 12-task MUIRBENCH slice & pack dataset + renditions for local Gemini 3.5 Flash
exp_v45 = pathlib.Path("/content/exp_v4_v5")
run_streamed([
    sys.executable, "-m", "training.suite_v4_v5",
    "--exp-root", str(exp_v45),
    "--muir-per-task", "20",
    "--only-prepare-muir",
])

muir_zip = pathlib.Path("/content/muirbench_slice_bundle.zip")
with zipfile.ZipFile(muir_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for sub in ("dataset_muirbench", "data"):
        base = exp_v45 / sub
        for p in base.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(exp_v45).as_posix())
print("MUIR_BUNDLE_READY:", muir_zip, round(muir_zip.stat().st_size / 1e6, 2), "MB", flush=True)
"""


def pack_repo(repo_root: pathlib.Path, out_zip: pathlib.Path) -> None:
    include_dirs = ("core", "training", "benchmarks", "tests", "apps", "notebooks")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("pyproject.toml", "README.md"):
            if (repo_root / f).is_file():
                zf.write(repo_root / f, f)
        for d in include_dirs:
            dpath = repo_root / d
            if not dpath.is_dir():
                continue
            for p in dpath.rglob("*"):
                if (
                    p.is_file()
                    and "__pycache__" not in p.parts
                    and "node_modules" not in p.parts
                    and "dist" not in p.parts
                    and "datasets" not in p.parts
                ):
                    zf.write(p, p.relative_to(repo_root).as_posix())


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    local_v45 = repo_root / "runs" / "v4_v5_results"
    local_v45.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        z_p = tmp_p / "inline_vlm_lab_v345.zip"
        drv_p = tmp_p / "prep_muir.py"
        pack_repo(repo_root, z_p)
        drv_p.write_text(REMOTE_PREP, encoding="utf-8")

        subprocess.run(["colab", "upload", "-s", "ivl-topconf", str(z_p), "/content/inline_vlm_lab_v345.zip"], check=True)
        subprocess.run(["colab", "exec", "-s", "ivl-topconf", "--timeout", "600", "-f", str(drv_p)], check=True)
        dest_zip = local_v45 / "muirbench_slice_bundle.zip"
        subprocess.run(["colab", "download", "-s", "ivl-topconf", "/content/muirbench_slice_bundle.zip", str(dest_zip)], check=True)

    with zipfile.ZipFile(dest_zip, "r") as zf:
        zf.extractall(local_v45)
    dest_zip.unlink(missing_ok=True)
    print("EXTRACTED_LOCAL_MUIRBENCH:", local_v45)


if __name__ == "__main__":
    main()
