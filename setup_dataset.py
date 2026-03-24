"""
Dataset Setup Utility
---------------------
Downloads the Alzheimer's MRI dataset from Kaggle if it is not already
present locally.  Uses `kagglehub` for authenticated, cached downloads.

The dataset is: lukechugh/best-alzheimer-mri-dataset-99-accuracy

After download the expected directory layout is:
    mri_images/
    ├── train/
    │   ├── Mild Impairment/
    │   ├── Moderate Impairment/
    │   ├── No Impairment/
    │   └── Very Mild Impairment/
    └── test/
        ├── Mild Impairment/
        ├── Moderate Impairment/
        ├── No Impairment/
        └── Very Mild Impairment/

Usage:
    python3 setup_dataset.py          # standalone
    import setup_dataset              # auto-runs on import
"""

import os
import shutil

DATASET_DIR = 'mri_images'
KAGGLE_SLUG = 'lukechugh/best-alzheimer-mri-dataset-99-accuracy'


def ensure_dataset():
    """Download and set up the MRI dataset if it doesn't exist locally."""

    if os.path.isdir(os.path.join(DATASET_DIR, 'train')):
        print(f'[OK] Dataset already present at {DATASET_DIR}/')
        return

    print(f'[INFO] Dataset not found at {DATASET_DIR}/')
    print(f'[INFO] Downloading from Kaggle: {KAGGLE_SLUG} ...')

    try:
        import kagglehub
    except ImportError:
        print('[ERROR] kagglehub is not installed. Install it with:')
        print('        pip install kagglehub')
        raise SystemExit(1)

    # kagglehub downloads and caches the dataset, returns the local path
    path = kagglehub.dataset_download(KAGGLE_SLUG)
    print(f'[OK] Downloaded to cache: {path}')

    # The downloaded dataset may have the images directly or inside a subfolder.
    # Walk the cache to find the 'train' and 'test' directories.
    train_src = None
    for root, dirs, _ in os.walk(path):
        if 'train' in dirs and 'test' in dirs:
            train_src = root
            break

    if train_src is None:
        # Try common subfolder patterns
        for sub in ['Data', 'data', 'dataset', 'Dataset', '']:
            candidate = os.path.join(path, sub) if sub else path
            if os.path.isdir(os.path.join(candidate, 'train')):
                train_src = candidate
                break

    if train_src is None:
        print(f'[ERROR] Could not locate train/test folders in {path}')
        print(f'        Contents: {os.listdir(path)}')
        raise SystemExit(1)

    # Copy (or symlink) to the expected local location
    print(f'[INFO] Setting up {DATASET_DIR}/ from {train_src} ...')
    os.makedirs(DATASET_DIR, exist_ok=True)

    for split in ['train', 'test']:
        src = os.path.join(train_src, split)
        dst = os.path.join(DATASET_DIR, split)
        if os.path.exists(dst):
            continue
        # Try symlink first (fast, no disk usage), fall back to copy
        try:
            os.symlink(os.path.abspath(src), dst)
            print(f'  → Linked {split}/')
        except OSError:
            shutil.copytree(src, dst)
            print(f'  → Copied {split}/')

    print(f'[OK] Dataset ready at {DATASET_DIR}/')


if __name__ == '__main__':
    ensure_dataset()
