import shutil
from pathlib import Path
import kagglehub

DATASET_HANDLE = "benceszinyeri/bwimbmesimulatedi"

# mappa létrehozása 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_TRAIN_DIR = PROJECT_ROOT / "data" / "train"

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
    source_train_dir = cache_path / "train" / "train"

    print(f"Forrás: {source_train_dir}")
    print(f"Cél:    {TARGET_TRAIN_DIR}")

    TARGET_TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    print("\n2. Mappák másolása:")
    for folder_name in FOLDERS_TO_COPY:
        src = source_train_dir / folder_name
        dest = TARGET_TRAIN_DIR / folder_name

        if not src.exists():
            print(f" [HIÁNYZIK] Nem található: {folder_name}")
            continue

        if dest.exists():
            print(f" [ÁTUGORVA] Már létezik: {folder_name}")
        else:
            print(f" [MÁSOLÁS]  {folder_name} -> data/train/{folder_name}...")
            shutil.copytree(src, dest)

    # cache törlése
    dataset_cache_root = cache_path.parents[1]  # .../datasets/benceszinyeri/bwimbmesimulatedi
    print(f"\n3. Cache törlése ({dataset_cache_root})...")
    shutil.rmtree(dataset_cache_root, ignore_errors=True)
    print("   [OK] Cache törölve, tárhely felszabadítva.")

    csv_count = len(list(TARGET_TRAIN_DIR.rglob("*.csv")))
    json_count = len(list(TARGET_TRAIN_DIR.rglob("*.json")))

    print("\nKész!")
    print(f"Összesen a projekt data/train mappájában:")
    print(f"- CSV fájlok:  {csv_count} db")
    print(f"- JSON fájlok: {json_count} db")

if __name__ == "__main__":
    copy_data()