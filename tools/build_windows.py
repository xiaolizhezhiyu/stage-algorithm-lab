"""Create a standalone x64 release from an isolated Python environment."""

import hashlib
import os
import shutil
import struct
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from stage_lab import __version__
from stage_lab.engine import CALIB, MOTION, VISION
from stage_lab.examples import base_folder, example_path
from stage_lab.report import report
from stage_lab.store import open_run
from tools.generate_examples import generate_examples

ROOT = base_folder()
NAME = "StageLab"
ARCHIVE = f"{NAME}-v{__version__}-windows-x64.zip"


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def notices(target):
    folder = target / "licenses"
    folder.mkdir()
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", folder / "Python.txt")
    notes = [
        "Stage Lab / Bundled third-party components",
        "The corresponding package notices are supplied in this directory.",
        f"Python {sys.version.split()[0]}    https://www.python.org/",
    ]
    for name in (
        "numpy",
        "opencv-python-headless",
        "PyQt5",
        "PyQt5-Qt5",
        "PyQt5-sip",
        "vtk",
        "pyinstaller",
    ):
        info = metadata.distribution(name)
        notes.append(f"{name} {info.version}    https://pypi.org/project/{name}/{info.version}/")
        for file in info.files or []:
            if ".dist-info/" not in str(file) or not file.name.upper().startswith(
                ("LICENSE", "COPYING", "NOTICE")
            ):
                continue
            shutil.copyfile(info.locate_file(file), folder / f"{name}-{file.name}")
    notes.extend(
        (
            "PyQt5 is supplied by Riverbank Computing under GPL v3.",
            "https://www.riverbankcomputing.com/software/pyqt/",
            "https://www.gnu.org/licenses/gpl-3.0.html",
        )
    )
    (folder / "NOTICE.txt").write_text("\n".join(notes) + "\n", encoding="utf8")


def compile_app(outdir):
    build = ROOT / "build"
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--noupx",
        "--name",
        NAME,
        "--icon",
        str(ROOT / "assets" / "lab.ico"),
        "--specpath",
        str(build / "spec"),
        "--workpath",
        str(build / "work"),
        "--distpath",
        str(outdir),
        "--hidden-import",
        "vtkmodules.qt.QVTKRenderWindowInteractor",
    ]
    for mod in ("matplotlib", "pandas", "scipy", "tkinter", "vtkmodules.tk", "IPython", "setuptools"):
        cmd.extend(("--exclude-module", mod))
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYINSTALLER_CONFIG_DIR"] = str(build / "cache")
    subprocess.run([*cmd, str(ROOT / "algorithm_lab.py")], cwd=ROOT, check=True, env=env)


def sample_reports(folder):
    """Pair the built-in records with the matching default frames from render_media."""
    for mode, name in [(MOTION, "motion"), (VISION, "stereo"), (CALIB, "handeye")]:
        path = example_path(mode, folder)
        result, view, batch = open_run(path)
        shot = ROOT / "docs" / "media" / f"{name}.png"
        report(path.with_suffix(".html"), result, shot, batch, f"v{__version__}　内置示例", view)


def validate(folder):
    main = folder / (NAME + ".exe")
    if not main.is_file() or list(folder.glob("*.exe")) != [main]:
        raise RuntimeError("The distribution must contain one application.")
    if len(list((folder / "examples").glob("*.simlab"))) != 3:
        raise RuntimeError("Three examples are required.")
    if len(list((folder / "examples").glob("*.html"))) != 3:
        raise RuntimeError("Three offline reports are required.")
    if not (folder / "_internal" / "PyQt5/Qt5/plugins/platforms/qwindows.dll").is_file():
        raise FileNotFoundError("Qt platform plugin")
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "QT_PLUGIN_PATH",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
        "VIRTUAL_ENV",
    ):
        env.pop(key, None)
    env["PATH"] = os.pathsep.join(
        [str(Path(os.environ["SystemRoot"]) / "System32"), os.environ["SystemRoot"]]
    )
    subprocess.run([main, "--self-check"], check=True, timeout=180, cwd=folder.parent, env=env)
    print("Passed packaged desktop self-check", flush=True)


def bundle(folder):
    """Package only the fresh build tree. Nothing from the user's results folder is read."""
    dest = ROOT / "dist"
    dest.mkdir(exist_ok=True)
    target = dest / ARCHIVE
    stage = folder.parent / (ARCHIVE + ".part")
    files = [p for p in sorted(folder.rglob("*")) if p.is_file()]
    with ZipFile(stage, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr(NAME + "/实验记录/", b"")
        for path in files:
            if path.is_symlink() or path.suffix.lower() in (".ini", ".log", ".part", ".env"):
                raise ValueError(f"Unexpected release input {path.name}")
            kind = ZIP_STORED if path.suffix.lower() in (".simlab", ".zip") else ZIP_DEFLATED
            z.write(path, path.relative_to(folder.parent).as_posix(), compress_type=kind)
    with ZipFile(stage) as z:
        if len(z.infolist()) != len(files) + 1 or z.testzip() is not None:
            raise RuntimeError("Failed archive integrity check.")
    stage.replace(target)
    checksum = sha256(target)
    (dest / "SHA256SUMS.txt").write_text(f"{checksum}  {target.name}\n", encoding="ascii")
    print(f"{target.name}  {target.stat().st_size:,} bytes  {len(files)} files", flush=True)
    print("SHA256", checksum)


def main():
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise SystemExit("Use 64-bit Python on Windows.")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=build, prefix="release-") as tmp:
        compile_app(Path(tmp))
        folder = Path(tmp) / NAME
        generate_examples(folder / "examples")
        sample_reports(folder / "examples")
        notices(folder)
        shutil.copyfile(ROOT / "docs/QUICKSTART.txt", folder / "快速上手.txt")
        validate(folder)
        bundle(folder)


if __name__ == "__main__":
    main()
