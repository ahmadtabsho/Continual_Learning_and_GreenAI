import os
import gdown
from pathlib import Path
import zipfile
# Create .data directory
DATA_DIR = Path("../data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Dataset name -> Google Drive file ID
datasets = {
    "Liver": "1xriF0uiwrgoPh01N6GlzE5zPi_OIJG1I",
    "Brain": "1YxcjcQqsPdkDO0rqIVHR5IJbqS9EIyoK",
    "HIS": "1hueVJZCFIZFHBLHFlv1OhqF8SFjUVHk6",
    "RESC": "1BqDbK-7OP5fUha5zvS2XIQl-_t8jhTpX",
    "OCT17": "1GqT0V3_3ivXPAuTn4WbMM6B9i0JQcSnM",
    "ChestXray": "15DhnBAk-h6TGLTUbNLxP8jCCDtwOHAjb",
}

for dataset_name, file_id in datasets.items():
    print(f"\nDownloading {dataset_name}...")

    # Google Drive direct download URL
    url = f"https://drive.google.com/uc?id={file_id}"

    # Save path
    output_path = DATA_DIR / f"{dataset_name}.zip"

    # Download file
    gdown.download(url, str(output_path), quiet=False)

    print(f"Saved to: {output_path}")

print("\nAll datasets downloaded successfully.")



# Find all zip files in .data
zip_files = list(DATA_DIR.glob("*.zip"))

if not zip_files:
    print("No zip files found in ../data/")
else:
    for zip_path in zip_files:
        # Create extraction folder using zip filename
        extract_dir = DATA_DIR / zip_path.stem
        extract_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nExtracting {zip_path.name}...")

        # Extract zip
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)

        print(f"Extracted to: {extract_dir}")

print("\nAll zip files extracted successfully.")