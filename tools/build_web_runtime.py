"""Package the viewer's Python sources for a static docs/ deployment."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "evc3d"
# Only simulation code. No server, local run artifacts or user settings.
EXCLUDE = {"__main__", "evolution", "competition", "map_elites", "run_artifacts", "web", "video", "viewer"}


def build(destination):
    with ZipFile(destination, "w") as archive:
        for folder in (PACKAGE, PACKAGE / "evolution_tasks", PACKAGE / "mutation"):
            for path in sorted(folder.glob("*.py")):
                if path.stem not in EXCLUDE:
                    entry = ZipInfo(path.relative_to(ROOT).as_posix())
                    archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    build(ROOT / "docs" / "simulator" / "runtime.zip")
