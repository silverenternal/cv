"""Build a Windows CPU deployment ZIP from committed and pinned sources."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROJECT = (
    "README.md", "setup.ps1", "run.ps1", "upstreams.tsv", "docs", "requirements", "samples",
    "scripts", "tests", "experiments", "windows",
)
UPSTREAM = {
    "stereo-calib": ("LICENSE", "examples", "stereo_calib", "models/coco.names", "dataset/charuco_board_A4.pdf"),
    "LiteAnyStereo": ("LICENSE", "README.md", "core", "Utils.py", "download_checkpoint.py"),
}


def build(version, output, bash):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Use a version in the form v0.1.0")
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tracked = subprocess.check_output(["git", "archive", "--format=zip", source], cwd=ROOT)
    output.mkdir(parents=True, exist_ok=True)
    package = output / f"cv-{version}-windows-x64-cpu.zip"
    with TemporaryDirectory(prefix="cv-win-") as temp:
        staged = Path(temp)
        with ZipFile(BytesIO(tracked)) as archive:
            archive.extractall(staged)
        for component in UPSTREAM:
            subprocess.run([bash, "prepare.sh", component], cwd=staged, check=True)

        def add(archive, path, name):
            files = sorted(path.rglob("*")) if path.is_dir() else [path]
            for file in files:
                if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc":
                    relative = file.relative_to(path) if path.is_dir() else Path()
                    archive.write(file, (Path(package.stem) / name / relative).as_posix())

        with ZipFile(package, "w", compression=ZIP_DEFLATED) as archive:
            for name in PROJECT:
                if name == "windows":
                    for launcher in sorted((staged / name).glob("*.cmd")):
                        add(archive, launcher, launcher.name)
                else:
                    add(archive, staged / name, name)
            for component, paths in UPSTREAM.items():
                for name in paths:
                    add(archive, staged / component / name, f"{component}/{name}")
            archive.writestr(f"{package.stem}/windows-package.json",
                             json.dumps({"version": version, "source": source, "platform": "windows-x64-cpu"}) + "\n")
    with package.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    package.with_suffix(".zip.sha256").write_text(f"{digest}  {package.name}\n", encoding="ascii")
    print(package)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bash", default="bash")
    args = parser.parse_args()
    build(args.version, args.output, args.bash)
