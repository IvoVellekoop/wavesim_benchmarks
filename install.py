"""Interactive installer for the WaveSim comparison benchmarks."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional
import venv

ROOT = Path(__file__).resolve().parent
CONDA_ENV_NAME = "wavesim_benchmarks"


def _ask(question: str, default: bool = False) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    answer = input(f"{question} {suffix} ").strip().lower()
    return default if not answer else answer in ("y", "yes")


def _run(command: list[str]) -> bool:
    print("+", " ".join(command))
    return subprocess.run(command, cwd=ROOT, check=False).returncode == 0


def _python_path() -> Path:
    if os.name == "nt":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python"


def _install_python_base() -> bool:
    python = _python_path()
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(python.parent.parent)
    uv = shutil.which("uv")
    if uv:
        return _run([uv, "pip", "install", "--python", str(python), "-e", ".[benchmark]"])
    return _run([str(python), "-m", "pip", "install", "-e", ".[benchmark]"])


def _install_conda_base(conda: str) -> bool:
    if not _run([conda, "env", "create", "-f", "environment.yml"]):
        print(
            f"Conda environment creation failed. If '{CONDA_ENV_NAME}' already exists, "
            "activate it and update it manually with `conda env update -f environment.yml`."
        )
        return False
    return True


def _install_extra(conda: Optional[str], extra: str) -> bool:
    requirement = f".[{extra}]"
    if conda:
        command = [conda, "run", "-n", CONDA_ENV_NAME, "python", "-m", "pip", "install", "-e", requirement]
        return _run(command)

    python = _python_path()
    uv = shutil.which("uv")
    if uv:
        return _run([uv, "pip", "install", "--python", str(python), "-e", requirement])
    return _run([str(python), "-m", "pip", "install", "-e", requirement])


def _select_engine(requested: str) -> str:
    if requested != "prompt":
        return requested
    if not sys.stdin.isatty():
        return "none"
    print("Optional reference engine:")
    print("  matlab  Install MATLAB Engine")
    print("  octave  Install Octave's Python bridge")
    print("  none    Skip reference-engine integrations")
    answer = input("Choice [none]: ").strip().lower()
    return answer if answer in ("matlab", "octave", "none") else "none"


def _install_engine(conda: Optional[str], engine: str) -> bool:
    if engine == "none":
        return True
    matlab = shutil.which("matlab") is not None
    octave = shutil.which("octave-cli") is not None or shutil.which("octave") is not None

    if engine == "octave" and not octave:
        print("Octave was not detected. Install Octave separately before using its integration.")
    if engine == "matlab" and not matlab:
        print("MATLAB was not detected; MATLAB Engine installation may fail.")
    return _install_extra(conda, engine)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    install_path = parser.add_mutually_exclusive_group()
    install_path.add_argument("--meep", action="store_true", help="install the Conda/Meep environment")
    install_path.add_argument("--python-only", action="store_true", help="install into a local .venv without Meep")
    parser.add_argument(
        "--engine",
        choices=("prompt", "matlab", "octave", "none"),
        default="prompt",
        help="optional MatScat reference integration (default: prompt, or none without a terminal)",
    )
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument("--gpu", dest="gpu", action="store_true", help="install GPU runtime and memory packages")
    gpu_group.add_argument("--cpu-only", dest="gpu", action="store_false", help="skip optional GPU packages")
    parser.set_defaults(gpu=None)
    wavesimpro_group = parser.add_mutually_exclusive_group()
    wavesimpro_group.add_argument(
        "--wavesimpro",
        dest="wavesimpro",
        action="store_true",
        help="install the optional WaveSimPro solver",
    )
    wavesimpro_group.add_argument(
        "--no-wavesimpro",
        dest="wavesimpro",
        action="store_false",
        help="skip the optional WaveSimPro solver",
    )
    parser.set_defaults(wavesimpro=None)
    return parser


def _select_gpu_support(requested: Optional[bool]) -> bool:
    if requested is not None:
        return requested
    nvidia_smi_available = shutil.which("nvidia-smi") is not None
    if not sys.stdin.isatty():
        return nvidia_smi_available
    return _ask(
        "Install optional CUDA GPU support?"
        + (" NVIDIA GPU tools were detected." if nvidia_smi_available else " No NVIDIA GPU tools were detected."),
        default=nvidia_smi_available,
    )


def _select_wavesimpro_support(requested: Optional[bool]) -> bool:
    if requested is not None:
        return requested
    if not sys.stdin.isatty():
        return False
    return _ask("Install the optional WaveSimPro solver?")


def main() -> int:
    args = _parser().parse_args()
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if args.meep:
        use_meep = True
    elif args.python_only:
        use_meep = False
    elif sys.stdin.isatty():
        use_meep = bool(conda) and _ask("Use Conda and install Meep?", default=True)
    else:
        use_meep = False

    if use_meep and not conda:
        print("Conda was requested, but no `conda` executable was found.", file=sys.stderr)
        return 1
    if use_meep:
        assert conda is not None
        if not _install_conda_base(conda):
            return 1
    elif not _install_python_base():
        return 1

    selected_engine = _select_engine(args.engine)
    install_gpu = _select_gpu_support(args.gpu)
    install_wavesimpro = _select_wavesimpro_support(args.wavesimpro)
    if install_gpu and not _install_extra(conda if use_meep else None, "gpu"):
        return 1
    if not _install_engine(conda if use_meep else None, selected_engine):
        return 1
    if install_wavesimpro and not _install_extra(conda if use_meep else None, "wavesimpro"):
        return 1

    if use_meep:
        print(f"Installation complete. Activate it with: conda activate {CONDA_ENV_NAME}")
    else:
        activation_command = ".venv\\Scripts\\activate" if os.name == "nt" else "source .venv/bin/activate"
        print(f"Installation complete. Activate it with: {activation_command}")
    print("Run `wavesim-benchmarks --list` to see scenarios and available solver backends.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
