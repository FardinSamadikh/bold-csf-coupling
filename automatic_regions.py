"""Run pinned SynthSeg-robust on a local MRI without a separate FreeSurfer installation."""
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


REVISION = "621781f8fcc9e2d4a3cd07efbebc67358d2576e3"
RAW = f"https://raw.githubusercontent.com/freesurfer/freesurfer/{REVISION}/mri_synthseg/"
ANNEX = "https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/repo/annex.git/annex/objects/"
# SHA-256 digests of the files at the pinned FreeSurfer revision and its annex.
TABLES = {
    "mri_synthseg": "8195fd044b369cb8ed3981e3dcaf30b78fde045e0489f85c085eeeb40b0be1ae",
    "synthseg_denoiser_labels_2.0.npy": "bdad22b13216ce0addbaa0baf0ba8b8451f87b11f2cba01509cd75d9d1d235aa",
    "synthseg_segmentation_labels_2.0.npy": "5ef25ec33fe917ac99f30b8f2185b2d77121136ee411b9c4970c0b59be615ed8",
    "synthseg_segmentation_names_2.0.npy": "234eb6d514e10d6ebd748a8b30a1d12d9426fd874c607e37852406fae8f290fc",
    "synthseg_topological_classes_2.0.npy": "650b4b96834485c1e6d7421de4af74da80d861e6b2a39ef1164389bde3a5e14a",
    "synthseg_qc_labels_2.0.npy": "a0c62354beac265ef31e0c97056f16d6b2058cddc2dfdc1d602d515248967bd4",
    "synthseg_qc_names_2.0.npy": "08d123a2b0ad6b630cd36d915ae71c486844f4124d1d82bb7d3dd983e4eaf852",
    "synthseg_parcellation_labels.npy": "85aeb75d0d10d7c5968269a9b1bc0a1b87739a3de6d3fcaa8b294ea4dd2af46a",
    "synthseg_parcellation_names.npy": "ea78f9b7e4899608e1ac2318ebf649a1d5efcd806a6342e52ae5b5178926903d",
}
MODELS = {
    "synthseg_robust_2.0.h5": (214606800, "187/db4", "7bc30bf5c3d204f20c4a6cb5a283aedbcab6af1de927cda783f59b67d19cb01c"),
    "synthseg_qc_2.0.h5": (49878004, "3ac/fe4", "fb92e37daa0842bdd8a03bc06a3b36b0d38810e31c714659cedd09119c0abfb7"),
    "synthseg_parc_2.0.h5": (53090840, "c04/403", "83bb1de76fb6f173c6dacacd433f81209fc6abb1dbc179a930ec06ecabbeb684"),
}
MODEL_ENVIRONMENT = "tensorflow-2.15.0_surfa-0.6.3_v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def locked(path):
    """Release the OS lock even when an interrupted process never reaches cleanup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.5)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def fetch(asset):
    url, target, expected = asset
    if target.is_file() and digest(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name}", flush=True)
    for attempt in range(3):
        try:
            with TemporaryDirectory(dir=target.parent) as temp:
                download = Path(temp) / "asset"
                req = Request(url, headers={"User-Agent": "automatic-mri-regions/1.0"})
                with urlopen(req, timeout=120) as response, download.open("wb") as f:
                    shutil.copyfileobj(response, f, length=1024 * 1024)
                if digest(download) != expected:
                    raise ValueError(f"SHA-256 mismatch for {target.name}")
                download.replace(target)
                return
        except (HTTPException, URLError, OSError, EOFError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not download verified file {target.name} from {url}") from error
            time.sleep(2 ** attempt)


def get_assets(cache, parcellate):
    home = cache / "models" / REVISION
    jobs = []
    for name, expected in TABLES.items():
        if parcellate or "parcellation" not in name:
            target = home / name if name == "mri_synthseg" else home / "models" / name
            jobs.append((RAW + name, target, expected))
    for name, (size, bucket, expected) in MODELS.items():
        if parcellate or "parc_" not in name:
            key = f"SHA256E-s{size}--{expected}.0.h5"
            jobs.append((f"{ANNEX}{bucket}/{key}/{key}", home / "models" / name, expected))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, jobs))
    return home


# SHA-256 of official conda-forge micromamba archives.
MAMBA = {
    ("Darwin", "arm64"): ("osx-arm64", "bd5b8d3f151c3ad2d92f0fb918806543d713c7f67895c020db4041097a7f004d"),
    ("Darwin", "x86_64"): ("osx-64", "49c2375bc7553287404f3e348494f3dc7f7987bcd99fe996d2099a654b384b95"),
    ("Linux", "x86_64"): ("linux-64", "e7274528ceb9c20d048a428d6c22d7e02e268f8ffb762c4c365422347c8b8ba2"),
    ("Linux", "aarch64"): ("linux-aarch64", "02ed4fe982c8ecbf9c5b1759c07ee29063994842b65fdaab439db77b9b00510a"),
    ("Windows", "amd64"): ("win-64", "df531329cb3dd59d93f569bb597c715cc8ac239144718b5c530ca325d5d2e42d"),
}


def managed_python(cache, env_dir):
    system = (platform.system(), platform.machine().lower())
    if system not in MAMBA:
        raise RuntimeError(f"Prebuilt segmentation packages are unavailable for {system}")
    subdir, sha = MAMBA[system]
    name = "micromamba-2.3.3-0.tar.bz2"
    archive = cache / "bootstrap" / subdir / name
    fetch((f"https://conda.anaconda.org/conda-forge/{subdir}/{name}", archive, sha))
    member = "Library/bin/micromamba.exe" if os.name == "nt" else "bin/micromamba"
    binary = archive.parent / Path(member).name
    with TemporaryDirectory(dir=archive.parent) as tmp:
        staged = Path(tmp) / binary.name
        with tarfile.open(archive, "r:bz2") as src, staged.open("wb") as dst:
            with src.extractfile(member) as stream:
                shutil.copyfileobj(stream, dst)
        staged.chmod(0o755)
        staged.replace(binary)
    action = "install" if (env_dir / "conda-meta" / "history").is_file() else "create"
    subprocess.run([str(binary), action, "--no-rc", "-y", "-r", str(cache / "conda"),
                    "-p", str(env_dir), "-c", "https://conda.anaconda.org/conda-forge",
                    "python=3.11", "surfa=0.6.3", "numpy=1.26.4", "scipy=1.13.1",
                    "nibabel=5.2.1", "pip"], check=True)
    return env_dir / ("python.exe" if os.name == "nt" else "bin/python")


def runtime_environment(python):
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    for name in ("PYTHONHOME", "PYTHONPATH", "TF_USE_LEGACY_KERAS"):
        env.pop(name, None)
    if os.name == "nt" and (python.parent / "conda-meta").is_dir():
        # Conda's compiled DLLs must be visible when calling python.exe directly.
        prefix = python.parent
        env["CONDA_PREFIX"] = str(prefix)
        env["PATH"] = os.pathsep.join([str(prefix), str(prefix / "Library" / "bin"),
                                       str(prefix / "Scripts"), env.get("PATH", "")])
    return env


def get_runtime(cache):
    system, arch = platform.system(), platform.machine()
    tag = f"{MODEL_ENVIRONMENT}-{sys.implementation.cache_tag}-{system}-{arch}"
    native, managed = cache / tag, cache / f"{MODEL_ENVIRONMENT}-managed311-{system}-{arch}"
    native_python = native / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    conda_python = managed / ("python.exe" if os.name == "nt" else "bin/python")
    for directory, python in ((native, native_python), (managed, conda_python)):
        if python.is_file() and (directory / ".ready").is_file():
            return python
    print("Preparing the isolated CPU segmentation runtime (first use).", flush=True)
    pip = ["-m", "pip", "--disable-pip-version-check", "install", "--quiet"]
    python = None
    can_compile = any(shutil.which(name) for name in ("cc", "clang", "gcc", "cl.exe"))
    if (3, 9) <= sys.version_info[:2] <= (3, 11) and can_compile:
        subprocess.run([sys.executable, "-m", "venv", str(native)], check=True)
        subprocess.run([str(native_python), *pip, "pip==25.1.1"], check=True)
        subprocess.run([str(native_python), *pip, "setuptools==75.8.2", "wheel==0.45.1",
                        "Cython==3.0.12", "numpy==1.26.4", "scipy==1.13.1", "nibabel==5.2.1"], check=True)
        with (native / "surfa-install.log").open("w") as log:
            build = subprocess.run([str(native_python), *pip, "--no-build-isolation", "surfa==0.6.3"],
                                   stdout=log, stderr=subprocess.STDOUT)
        if build.returncode == 0:
            python, directory = native_python, native
    if python is None:
        print("Using prebuilt segmentation packages in a private Python 3.11 environment.", flush=True)
        python, directory = managed_python(cache, managed), managed
    tensorflow = "tensorflow"
    if system == "Darwin" and arch == "arm64":
        tensorflow = "tensorflow-macos"
    elif system == "Linux" and arch == "x86_64":
        tensorflow = "tensorflow-cpu"
    subprocess.run([str(python), *pip, "--only-binary=:all:", "numpy==1.26.4",
                    "keras==2.15.0", f"{tensorflow}==2.15.0"], env=runtime_environment(python), check=True)
    subprocess.run([str(python), "-c", "import surfa, tensorflow, nibabel"], env=runtime_environment(python), check=True)
    (directory / ".ready").touch()
    return python


def valid_results(directory):
    try:
        meta = json.loads((directory / "checksums.json").read_text())
        return all(digest(directory / n) == meta[n] for n in ("labels.nii.gz", "qc.csv"))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def segment(image, output, cache, *, parcellate=False, threads=2):
    """Infer subject-specific labels and QC locally. Reuse only verified results."""
    image, output = Path(image).resolve(), Path(output).resolve()
    if not image.is_file() or not output.name.endswith(".nii.gz") or image == output:
        raise ValueError("Supply an existing 3-D MRI and a distinct *.nii.gz output path")
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    cache = Path(cache).resolve() / "automatic-regions"
    key = f"{REVISION}-{MODEL_ENVIRONMENT}-{'cortical' if parcellate else 'aseg'}-{digest(image)}"
    result = cache / "predictions" / key
    with locked(cache / "inference.lock"):
        if not valid_results(result):
            home = get_assets(cache, parcellate)
            runtime = get_runtime(cache)
            result.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=result) as tmp:
                temp = Path(tmp)
                labels, qc = temp / "labels.nii.gz", temp / "qc.csv"
                cmd = [str(runtime), str(home / "mri_synthseg"), "--i", str(image),
                       "--o", str(labels), "--qc", str(qc), "--robust", "--cpu",
                       "--threads", str(threads), "--noaddctab"]
                if parcellate:
                    cmd.append("--parc")
                env = dict(runtime_environment(runtime), FREESURFER_HOME=str(home), CUDA_VISIBLE_DEVICES="-1",
                           TF_CPP_MIN_LOG_LEVEL="3",
                           OMP_NUM_THREADS=str(threads), TF_NUM_INTRAOP_THREADS=str(threads),
                           TF_NUM_INTEROP_THREADS="1")
                print(f"Segmenting {image.name} on CPU.", flush=True)
                subprocess.run(cmd, env=env, check=True)
                with qc.open(newline="") as f:
                    rows = list(csv.DictReader(f))
                if len(rows) != 1 or not 0 <= float(rows[0]["general white matter"]) <= 1:
                    raise ValueError("Missing or invalid segmentation QC result")
                checksums = {p.name: digest(p) for p in (labels, qc)}
                for p in (labels, qc):
                    p.replace(result / p.name)
                record = temp / "checksums.json"
                record.write_text(json.dumps(checksums))
                record.replace(result / record.name)
        else:
            print(f"Reusing verified anatomical segmentation for {image.name}.", flush=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            for src, dst in (("labels.nii.gz", output), ("qc.csv", Path(str(output) + ".qc.csv"))):
                staged = Path(tmp) / src
                shutil.copyfile(result / src, staged)
                staged.replace(dst)
    return output
