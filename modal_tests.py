# modal_tests.py
import json
import os

import modal

python_version = "3.12"
flash_attn_version = "2.7.4"
pytorch_version = "2.7.1"
cuda_version = "12.8.1"
flavor = "devel"  #  includes full CUDA toolkit
operating_sys = "ubuntu22.04"
tag = f"{cuda_version}-{flavor}-{operating_sys}"

# ---- Image: deps + your local sources
# Pin Torch/Triton as you like; this combo works well on H100.
image = (
    modal.Image.from_registry(f"nvidia/cuda:{tag}", add_python="3.12")
    .pip_install(
        # PyTorch CUDA build (pick one that matches Modal's CUDA; cu124 is fine today)
        "torch==2.7.1",
        "triton==3.3.1",
        "pytest",
        "pytest-xdist",
        "numpy<2",
    )
    # Include your local sources by module name.
    # Assumes attention.py is importable as module "attention"
    # and tests live in a "tests" package (tests/__init__.py not required).
    .add_local_python_source("attention")
    .add_local_python_source("tests")
)

app = modal.App("attention-kernel-tests", image=image)


@app.function(
    image=image,
    gpu="H100",  # H100 on Modal
    timeout=60 * 30,  # 30 minutes
    cpu=4,
    memory=16_000,  # MB
)
def run_pytests(pytest_args: list[str] = None):
    """Run pytest in the container and return (rc, stdout, stderr)."""
    import subprocess

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    # Tighter determinism; fine to remove if you don’t care
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    # torch / triton often like this on Hopper
    # os.environ.setdefault("TORCH_LOGS", "user")
    os.environ.setdefault("TRITON_CACHE_DIR", "/root/.triton_cache")

    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

    cmd = ["pytest", "-rA", "-vv"]
    if pytest_args:
        cmd += pytest_args

    # Run from project root in container (Modal mounts sources under /root)
    proc = subprocess.run(cmd, cwd="/root", capture_output=True, text=True)
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "cmd": cmd,
    }


@app.local_entrypoint()
def main(*pytest_args: str):
    """CLI entrypoint: forward any extra args to pytest (-k, -x, etc.)."""
    res = run_pytests.remote(list(pytest_args))
    json.dump(res, open("test_results.json", "w"))
    res.pop("stdout")
    print(json.dumps(res, indent=2))
    # Make the CLI exit non-zero if tests failed
    raise SystemExit(res["returncode"])
