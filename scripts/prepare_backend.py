"""Create a local Python overlay for the pinned upstream wheels. Never modify site-packages."""

import hashlib
import shutil
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / ".runtime"


def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    with tempfile.TemporaryDirectory(dir=ROOT) as staging:
        work = Path(staging)
        for package, version in [("vllm", "0.19.1"), ("lighteval", "0.13.0")]:
            dist = metadata.distribution(package)
            if dist.version.split("+")[0] != version:
                raise ValueError(f"Expected {package} {version}")
            src = Path(dist.locate_file(package)).resolve(strict=True)
            dst = work / package
            for original in src.rglob("*"):
                if not original.is_file() or "__pycache__" in original.parts:
                    continue
                path = dst / original.relative_to(src)
                path.parent.mkdir(parents=True, exist_ok=True)
                if original.suffix in {".py", ".pyi"}:
                    shutil.copyfile(original, path)
                else:
                    path.symlink_to(original)
            patch = ROOT / "backend" / (package + ".patch")
            for flags in [["--dry-run"], []]:
                subprocess.run(
                    [
                        "patch",
                        "--batch",
                        "--forward",
                        "--fuzz=0",
                        "-p1",
                        *flags,
                        "--input",
                        str(patch),
                    ],
                    cwd=work,
                    check=True,
                )
            for line in (ROOT / "backend" / (package + ".sha256")).read_text().splitlines():
                expected, relative = line.split("  ", 1)
                if hashlib.sha256((work / relative).read_bytes()).hexdigest() != expected:
                    raise ValueError("Backend mismatch in " + relative)
        work.rename(TARGET)
    print("Backend ready", TARGET)


if __name__ == "__main__":
    main()
