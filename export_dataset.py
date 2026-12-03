
from pathlib import Path
import zipfile
import yaml

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "data/processed/primary_clean"
EXPORT = ROOT / "exports"

EXPORT.mkdir(exist_ok=True)

archive = EXPORT / "pcb_primary_clean.zip"

with open(SOURCE / "data.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# Replace Windows-specific absolute path.
config["path"] = "."

portable_yaml = yaml.safe_dump(
    config,
    sort_keys=False
)

print("Creating portable dataset archive...")

file_count = 0

with zipfile.ZipFile(
    archive,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=3
) as z:

    for file in sorted(SOURCE.rglob("*")):

        if not file.is_file():
            continue

        relative_path = file.relative_to(SOURCE)

        if relative_path.as_posix() == "data.yaml":
            continue

        z.write(
            file,
            arcname=relative_path.as_posix()
        )

        file_count += 1

    z.writestr("data.yaml", portable_yaml)
    file_count += 1

print("\n===== EXPORT SUMMARY =====")
print(f"Archive: {archive}")
print(f"Files included: {file_count}")
print(f"Size: {archive.stat().st_size / (1024 ** 2):.2f} MB")

print("\nChecking archive integrity...")

with zipfile.ZipFile(archive, "r") as z:

    bad_file = z.testzip()

    if bad_file is not None:
        raise RuntimeError(
            f"Corrupted archive entry: {bad_file}"
        )

    print("\nPortable YAML:")
    print(z.read("data.yaml").decode("utf-8"))

print("ARCHIVE VERIFIED SUCCESSFULLY")
