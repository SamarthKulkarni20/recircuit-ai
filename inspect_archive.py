
import zipfile
from collections import Counter

archive = "data/raw/primary/images_and_labels.zip"

with zipfile.ZipFile(archive, "r") as z:
    files = z.namelist()

    print("TOTAL FILES:", len(files))

    extensions = Counter(
        name.rsplit(".", 1)[-1].lower()
        for name in files if "." in name
    )

    print("\nFILE EXTENSIONS:")
    for ext, count in extensions.most_common():
        print(f"{ext}: {count}")

    print("\nFIRST 40 FILE PATHS:")
    for name in files[:40]:
        print(name)

    print("\nPOSSIBLE LABEL FILES:")
    labels = [
        name for name in files
        if name.lower().endswith(".txt")
        and "label" in name.lower()
    ]

    print("Found:", len(labels))

    print("\nSAMPLE TXT FILES:")
    txt_files = [
        name for name in files
        if name.lower().endswith(".txt")
    ]

    for name in txt_files[:3]:
        print(f"\n--- {name} ---")
        print(z.read(name).decode("utf-8", errors="replace")[:1000])
