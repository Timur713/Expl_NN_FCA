"""Pack or restore the reproducible results snapshot."""
from argparse import ArgumentParser
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

BUILD = Path("build")
ARCHIVE = Path("output/results.zip")
SUFFIXES = {
    (): {".csv", ".json", ".npz"},
    ("models",): {".pt", ".npz"},
    ("figures",): {".png"},
}


def included(path):
    return (
        not path.is_absolute()
        and not any(part.startswith(".") for part in path.parts)
        and path.suffix in SUFFIXES.get(path.parts[:-1], ())
        and not path.name.endswith("_test_predictions.npz")
    )


def pack():
    files = sorted(
        p for p in BUILD.rglob("*")
        if p.is_file() and included(p.relative_to(BUILD))
    )
    if not files:
        raise FileNotFoundError("No experiment results in build/")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temp = ARCHIVE.with_suffix(".tmp")
    with ZipFile(temp, "w") as archive:
        for path in files:
            info = ZipInfo(path.relative_to(BUILD).as_posix())
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED)
    temp.replace(ARCHIVE)


def unpack():
    """Restore missing files without overwriting a locally rerun experiment."""
    with ZipFile(ARCHIVE) as archive:
        for item in archive.infolist():
            relative = PurePosixPath(item.filename)
            if not included(relative):
                raise ValueError(f"Unexpected result file: {item.filename}")
            dest = BUILD / relative
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.read(item))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=("pack", "unpack"))
    {"pack": pack, "unpack": unpack}[parser.parse_args().action]()
