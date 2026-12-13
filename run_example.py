"""Run the published BOLD–CSF examples or measure your own aligned MRI."""
import argparse
from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from urllib.request import urlopen
import venv

from automatic_regions import digest, locked

ROOT = Path(__file__).resolve().parent
ACQUIRED = ROOT / "walkthrough" / "acquired"
SLEEP_SHA = "faca9563793bf442eed04a46bc18c03b7264d7dfbb15513315d828fb91742d28"


def ensure_file(path, url, checksum, download=True):
    if path.is_file() and digest(path) == checksum:
        return
    if not download:
        raise ValueError(f"Missing or incorrect {path}. Run with --download to repair it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = None
        try:
            print(f"Downloading {path.name} ...", flush=True)
            with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                with urlopen(url, timeout=90) as response:
                    shutil.copyfileobj(response, stream)
            if digest(temporary) != checksum:
                raise ValueError(f"Unexpected SHA-256 for {path.name}")
            temporary.replace(path)
            return
        except (HTTPException, OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not retrieve verified {path.name} from {url}: {error}") from error
            sleep(attempt + 1)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def environment(cache):
    requirements = ROOT / "requirements-example.txt"
    key = sha256((requirements.read_text() + (ROOT / "requirements.txt").read_text()).encode()).hexdigest()
    env_dir = cache / f"python-{sys.version_info.major}.{sys.version_info.minor}"
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env_dir / ".requirements-id"
    with locked(cache / ".environment.lock"):
        if not python.is_file():
            print("Creating the project Python environment ...", flush=True)
            venv.EnvBuilder(with_pip=True).create(str(env_dir))
        if not marker.exists() or marker.read_text() != key:
            print("Installing the imaging and plotting packages ...", flush=True)
            subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                            "--only-binary=:all:", "-r", str(requirements)], check=True)
            marker.write_text(key)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".example-cache",
                        help="download, model and Python environment cache")
    parser.add_argument("--output", type=Path, help="results folder (default: run/example or run/personal)")
    parser.add_argument("--fmri", type=Path, help="personal motion-corrected 4-D NIfTI on its original acquisition grid")
    parser.add_argument("--t1", type=Path, help="personal 3-D structural MRI aligned to --fmri in physical space")
    parser.add_argument("--confounds", type=Path, help="personal TSV with one framewise_displacement value per original frame")
    parser.add_argument("--tr-seconds", type=float, help="repetition time if the NIfTI lacks time units")
    parser.add_argument("--slice-axis", choices=("i", "j", "k"), help="acquisition slice axis if missing from the native NIfTI")
    parser.add_argument("--csf-region", choices=("inferior-edge", "fourth-ventricle"), default="inferior-edge")
    parser.add_argument("--discard", type=int, default=10, help="initial frames to discard in a personal run (default 10)")
    args = parser.parse_args()
    if sys.version_info < (3, 9):
        parser.error("Python 3.9 or newer is required.")
    if bool(args.fmri) != bool(args.t1):
        parser.error("Personal mode requires both --fmri and --t1.")
    if not args.fmri and (args.confounds or args.tr_seconds is not None or args.slice_axis
                          or args.csf_region != "inferior-edge" or args.discard != 10):
        parser.error("Personal analysis settings require --fmri and --t1.")
    for path in (args.fmri, args.t1, args.confounds):
        if path and not path.is_file():
            parser.error(f"Input does not exist: {path}")
    if args.discard < 0:
        parser.error("--discard must be nonnegative.")
    cache = args.cache.expanduser().resolve()
    output = (args.output or ROOT / "run" / ("personal" if args.fmri else "example")).expanduser().resolve()
    if cache == output or cache in output.parents or output in cache.parents:
        parser.error("--cache and --output must be distinct directories outside each other's trees.")
    if output.exists() and not output.is_dir():
        parser.error(f"Results must be written to a directory: {output}")
    original_inputs = {p.resolve() for p in (args.fmri, args.t1, args.confounds) if p}
    python = environment(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    if not env.get("MPLCONFIGDIR"):
        env["MPLCONFIGDIR"] = str(cache / "matplotlib")
    with TemporaryDirectory(dir=output.parent, prefix=".bold-csf-tmp-") as temp:
        stage = Path(temp)
        if args.fmri:
            print("Segmenting the structural MRI and sampling the aligned functional scan ...", flush=True)
            cmd = [python, ACQUIRED / "personal.py", "--fmri", args.fmri.resolve(), "--t1", args.t1.resolve(),
                   "--csf-region", args.csf_region, "--discard", str(args.discard), "--cache", cache, "--output", stage]
            for name, value in [("--confounds", args.confounds), ("--slice-axis", args.slice_axis),
                                ("--tr-seconds", args.tr_seconds)]:
                if value is not None:
                    cmd += [name, str(value)]
            subprocess.run(cmd, check=True, env=env)
        else:
            print("Measuring cortical and fourth-ventricle signals from the public resting-state run ...", flush=True)
            subprocess.run([python, ACQUIRED / "measure.py", "--download", "--cache", cache / "ds006623-v1",
                            "--output", stage / "resting-state"], check=True, env=env)
            print("Calculating lag curves for all published sleep/wake segments ...", flush=True)
            mat = cache / "figshare-9992054-v1" / "sleepdata.mat"
            ensure_file(mat, "https://ndownloader.figshare.com/files/18238595", SLEEP_SHA)
            subprocess.run([python, ROOT / "walkthrough/sleep-wake/measure.py", mat, stage / "sleep-wake"],
                           check=True, env=env)
        # Complete processing before replacing previous results; keep unrelated files.
        with locked(output.parent / ("." + output.name + ".publish.lock")):
            files = [(path, output / path.relative_to(stage))
                     for path in sorted(stage.rglob("*")) if path.is_file()]
            for _, target in files:
                if target.resolve() in original_inputs:
                    raise ValueError(f"Choose another --output directory to preserve your input: {target}")
                if target.is_dir():
                    raise ValueError(f"The result file path is occupied by a directory: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
            for path, target in files:
                os.replace(path, target)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"BOLD–CSF run failed: {error}")
