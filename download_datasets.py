
from huggingface_hub import snapshot_download

datasets = {
    "primary": {
        "repo_id": "ParsaVictor/pcb-component-detection",
        "path": "data/raw/primary"
    },
    "supplementary": {
        "repo_id": "LibreYOLO/printed-circuit-board",
        "path": "data/raw/supplementary"
    }
}

for name, info in datasets.items():
    print(f"\nDownloading {name} dataset...")

    snapshot_download(
        repo_id=info["repo_id"],
        repo_type="dataset",
        local_dir=info["path"]
    )

    print(f"{name} downloaded successfully.")

print("\nBoth dataset downloads completed.")
