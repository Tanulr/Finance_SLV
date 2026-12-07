"""Cross-platform setup and reproduction using only the project-local environment.

Bootstrap with: py scripts/project.py setup --torch cpu (Windows)
            or python3 scripts/project.py setup --torch cpu (Linux/macOS).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def environment():
    cache = ROOT / ".cache"
    temporary = ROOT / ".tmp"
    cache.mkdir(exist_ok=True)
    temporary.mkdir(exist_ok=True)
    env = os.environ.copy()
    paths = {"TEMP": temporary, "TMP": temporary, "TMPDIR": temporary,
        "XDG_CACHE_HOME": cache, "PIP_CACHE_DIR": cache / "pip",
        "MPLCONFIGDIR": cache / "matplotlib", "TORCH_HOME": cache / "torch",
        "CUDA_CACHE_PATH": cache / "cuda", "HF_HOME": cache / "huggingface",
        "NUMBA_CACHE_DIR": cache / "numba", "IPYTHONDIR": cache / "ipython",
        "JUPYTER_CONFIG_DIR": cache / "jupyter/config", "JUPYTER_DATA_DIR": cache / "jupyter/data",
        "JUPYTER_RUNTIME_DIR": cache / "jupyter/runtime", "PYTHONPYCACHEPREFIX": cache / "pycache",
        "PYTHONUSERBASE": cache / "python-user", "VIRTUAL_ENV": ROOT / ".venv"}
    env.update({key: str(value) for key, value in paths.items()})
    env.update(PYTHONNOUSERSITE="1", PIP_REQUIRE_VIRTUALENV="true", PIP_DISABLE_PIP_VERSION_CHECK="1",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    executable = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env["PATH"] = str(executable.parent) + os.pathsep + env.get("PATH", "")
    return executable, env


def call(command, env):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run([str(arg) for arg in command], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup", "download", "prepare", "run", "reproduce", "test", "hardware"])
    parser.add_argument("--torch", choices=["cpu", "cu128"], default="cpu", help="Used only during setup; existing torch is preserved")
    parser.add_argument("--config", default="config/experiment.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default=None, help="New output directory for prepare/run/reproduce")
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    python, env = environment()
    if args.command == "setup":
        if sys.version_info < (3, 14):
            parser.error("The pinned initial environment requires Python 3.14 or newer; 3.14 is the tested version")
        if not python.exists():
            call([sys.executable, "-m", "venv", ROOT / ".venv"], env)
        call([python, "-m", "pip", "install", "-r", "requirements.txt", "-c", "constraints.txt"], env)
        installed = subprocess.run([str(python), "-c", "import importlib.util; raise SystemExit(importlib.util.find_spec('torch') is None)"], cwd=ROOT, env=env).returncode == 0
        if not installed:
            install = [python, "-m", "pip", "install", "torch==2.11.0"]
            if sys.platform != "darwin":
                install += ["--index-url", f"https://download.pytorch.org/whl/{args.torch}"]
            elif args.torch != "cpu":
                parser.error("CUDA setup is supported on Windows/Linux; select cpu on macOS")
            call(install, env)
        else:
            print("Existing project-local PyTorch installation preserved.", flush=True)
        call([python, "-m", "pip", "check"], env)
        return
    if not python.exists():
        parser.error("Create the local environment first: scripts/project.py setup --torch cpu")
    if args.command == "test":
        call([python, "-m", "pytest", "-q"], env)
        return
    commands = ["download", "prepare", "run"] if args.command == "reproduce" else [args.command]
    for command in commands:
        invocation = [python, "-u", "-m", "slv_research", command, "--config", args.config]
        if command in ["run", "hardware"]:
            invocation += ["--device", args.device]
        if command == "run" and args.models:
            invocation += ["--models", *args.models]
        if command in ["run", "prepare"] and args.output and (args.command != "reproduce" or command == "run"):
            invocation += ["--output", args.output]
        call(invocation, env)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
