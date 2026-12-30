"""Where the videos sent to the app and their analyses are kept: the data folder.

`data/` in the project unless another folder is chosen: on the Storage page of the app, with the setup
(`-DataDir` / `--data-dir`), or from `backend/` with

    python -m nitobad.data_folder E:/NitoMatch     (no folder: says the current one; --default: back to data/)

The choice is the line NITOMATCH_DATA_DIR of the `.env` file at the root of the project, which Docker Compose
reads too. The environment variable of the same name wins over it. It is read when NitoMatch starts. Only the
standard library is used here: the setup runs this before anything else is installed."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"
DEFAULT = ROOT_DIR / "data"
VARIABLE = "NITOMATCH_DATA_DIR"
_LINE = re.compile(rf"^\s*(?:export\s+)?{VARIABLE}\s*=(.*)$")


class FolderError(ValueError):
    """A folder that cannot be used; `code` tells the interface why."""

    MESSAGES = {
        "empty": "no folder given",
        "not_absolute": "give the full path of the folder, for example E:\\NitoMatch or /mnt/videos/nitomatch",
        "bad_name": "this is not a folder name this computer accepts",
        "no_disk": "this disk is not there",
        "not_a_folder": "this is a file, not a folder",
        "not_writable": "NitoMatch cannot write in this folder",
    }

    def __init__(self, code: str) -> None:
        super().__init__(self.MESSAGES[code])
        self.code = code


def _unquote(value: str) -> str:
    """The value of a line of a .env file, read as Docker Compose does for a path."""
    value = value.strip()
    if value[:1] == "'" and (end := value.find("'", 1)) > 0:
        return value[1:end]
    if value[:1] == '"' and (quoted := re.match(r'"((?:\\.|[^"\\])*)"', value)):
        return re.sub(r'\\(["\\$])', r"\1", quoted[1])
    return re.split(r"\s#", value, maxsplit=1)[0].strip()


def _quote(value: str) -> str:
    if "'" not in value:
        return f"'{value}'"
    return '"' + re.sub(r'(["\\$])', r"\\\1", value) + '"'


def _lines(env_file: Path) -> list[str]:
    try:
        return env_file.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except FileNotFoundError:
        return []


def chosen(env_file: Path | None = None) -> Path | None:
    """The folder written in the .env file (a relative one starts from that file), None without one."""
    env_file = env_file or ENV_FILE
    value = ""
    for line in _lines(env_file):
        if found := _LINE.match(line):
            value = _unquote(found[1])  # the last one wins, as in Docker Compose
    return Path(os.path.abspath(env_file.parent / Path(value).expanduser())) if value else None


def current(env_file: Path | None = None, default: Path = DEFAULT) -> tuple[Path, str]:
    """The data folder and who said it: "environment", "chosen" (the .env file) or "default"."""
    if told := os.environ.get(VARIABLE):
        return Path(os.path.abspath(told)), "environment"
    if folder := chosen(env_file):
        return folder, "chosen"
    return default, "default"


def prepare(text: str) -> Path:
    """The folder typed by the user, made when it is missing and tried with a small file."""
    text = text.strip().strip('"').strip()  # "Copy as path" of Windows puts quotes around it
    if not text:
        raise FolderError("empty")
    if any(ord(c) < 32 for c in text):
        raise FolderError("bad_name")
    folder = Path(text).expanduser()
    if not folder.is_absolute():
        raise FolderError("not_absolute")
    folder = Path(os.path.abspath(folder))
    if not Path(folder.anchor).exists():
        raise FolderError("no_disk")
    if folder.exists() and not folder.is_dir():
        raise FolderError("not_a_folder")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder) as probe:
            probe.write(b"nitomatch")
    except (FileExistsError, NotADirectoryError):
        raise FolderError("not_a_folder") from None
    except PermissionError:
        raise FolderError("not_writable") from None
    except OSError as error:
        # Windows: 123 = the name holds a character it refuses (? * | < >)
        raise FolderError("bad_name" if getattr(error, "winerror", None) == 123 else "not_writable") from None
    return folder


def save(folder: Path | None, env_file: Path | None = None) -> None:
    """Write the choice (None: back to the default) and leave the other lines of the .env file alone."""
    env_file = env_file or ENV_FILE
    lines = [line for line in _lines(env_file) if not _LINE.match(line)]
    if folder is not None:
        lines.append(f"{VARIABLE}={_quote(folder.as_posix())}")
    if not lines:
        env_file.unlink(missing_ok=True)
        return
    part = env_file.with_name(env_file.name + ".tmp")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    part.replace(env_file)


def free_bytes(folder: Path) -> int | None:
    """The room left on the disk of a folder, which may not exist yet."""
    for place in (folder, *folder.parents):
        if place.is_dir():
            try:
                return shutil.disk_usage(place).free
            except OSError:
                return None
    return None


def open_or_exit(folder: Path, source: str) -> None:
    """Called when the server starts. A chosen folder existed when it was chosen: when it is gone, its disk
    is not plugged in, and starting an empty library in its place would look like every analysis was lost."""
    try:
        if source != "chosen":
            folder.mkdir(parents=True, exist_ok=True)
        if folder.is_dir():
            return
    except OSError:
        pass
    raise SystemExit(
        f"The data folder {folder} cannot be opened. Plug in its disk (or make the folder) and start NitoMatch "
        f"again, or choose another one: change {VARIABLE} "
        + ("in the environment." if source == "environment" else f"in {ENV_FILE}, or delete that line for data/.")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nitobad.data_folder", description="Choose the data folder.")
    parser.add_argument("folder", nargs="?", help="where to keep the videos sent and the analyses")
    parser.add_argument("--default", action="store_true", help="go back to data/ in the project")
    args = parser.parse_args(argv)
    if args.folder and args.default:
        parser.error("give a folder or --default, not both")
    if args.folder or args.default:
        try:
            save(prepare(os.path.abspath(os.path.expanduser(args.folder))) if args.folder else None)
        except (FolderError, OSError) as error:
            print(f"{args.folder or ENV_FILE}: {error}", file=sys.stderr)
            return 1
    folder, source = current()
    print(f"Videos and analyses are kept in: {folder}")
    if source == "environment" and (args.folder or args.default):
        print(f"The environment variable {VARIABLE} is set and wins over this choice.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
