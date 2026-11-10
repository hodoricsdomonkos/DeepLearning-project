import shutil
from pathlib import Path
import kagglehub

DATASET_HANDLE = "benceszinyeri/bwimbmesimulatedi"

# mappa létrehozása 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_TRAIN_DIR = PROJECT_ROOT / "data" / "test"

# a felhasznált mappák
FOLDERS_TO_COPY = [
    "OneLane_Convoy_NonTandem",
    "OneLane_Convoy_Tandem",
    "OneLane_NonConvoy_NonTandem",
    "OneLane_NonConvoy_Tandem",
]

def copy_data():
    print("1.")
    cache_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    source_train_dir = cache_path / "test" / "test"

    print(f"Forrás: {source_train_dir}")
    print(f"Cél:    {TARGET_TRAIN_DIR}")

    TARGET_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    print("\n2. Copying folders:")
    for folder_name in FOLDERS_TO_COPY:
        src = source_train_dir / folder_name
        dest = TARGET_TRAIN_DIR / folder_name

        if not src.exists():
            print(f" [MISSING] Not found: {folder_name}")
            continue

        if dest.exists():
            print(f" [SKIPPED] Already exists: {folder_name}")
        else:
            print(f" [COPYING]  {folder_name} -> data/test/{folder_name}...")
            shutil.copytree(src, dest)

    # cache törlése
    dataset_cache_root = cache_path.parents[1]  
    print(f"\n3. Deleting cache ({dataset_cache_root})...")
    shutil.rmtree(dataset_cache_root, ignore_errors=True)
    print("   [OK] Cache deleted, storage space released.")

    csv_count = len(list(TARGET_TRAIN_DIR.rglob("*.csv")))
    json_count = len(list(TARGET_TRAIN_DIR.rglob("*.json")))

    print(f"Total files in the project's data/test directory:")
    print(f"- CSV files:  {csv_count} pieces")
    print(f"- JSON files: {json_count} pieces")

if __name__ == "__main__":
    copy_data()