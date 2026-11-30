
import argparse
import hashlib
import json
from datetime import datetime, timezone
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_research.paths import get_path

from io import BytesIO

from huggingface_hub import HfApi


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = get_path("windows", "raw_dataset")


FILES_TO_UPLOAD = [
    "train.jsonl",
    "validation.jsonl",
    "train_manifest.jsonl",
    "validation_manifest.jsonl",
]

EXPECTED_COUNTS = {
    "train.jsonl": 99,
    "validation.jsonl": 79,
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def count_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def validate_dataset():

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(DATASET_DIR)

    metadata = {}

    for filename in FILES_TO_UPLOAD:

        path = DATASET_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

        metadata[filename] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    for filename, expected in EXPECTED_COUNTS.items():

        actual = count_jsonl(DATASET_DIR / filename)

        if actual != expected:
            raise ValueError(
                f"{filename}: expected {expected} records, "
                f"found {actual}"
            )

        metadata[filename]["records"] = actual

    return metadata


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Upload Robotics DAPT dataset to Hugging Face."
    )

    parser.add_argument(
        "--repo-id",
        required=True,
        help="Hugging Face repository ID: username/repository"
    )

    args = parser.parse_args()

    repo_id = args.repo_id

    print("=" * 60)
    print("ROBOTICS DAPT - HUGGING FACE UPLOAD")
    print("=" * 60)

    # Validate before uploading anything.
    print("\nValidating source dataset...")

    file_metadata = validate_dataset()

    print("Source:", DATASET_DIR)

    for filename, info in file_metadata.items():
        print(
            f"{filename}: "
            f"{info.get('records', 'manifest')} records"
        )

    # Connect to authenticated Hugging Face account.
    api = HfApi()

    user = api.whoami()
    print("\nAuthenticated account:", user["name"])

    if "/" not in repo_id:
        raise ValueError(
            "Repository ID must be username/repository"
        )

    if repo_id.split("/")[0] != user["name"]:
        raise ValueError(
            "Repository owner does not match authenticated account."
        )

    # Create private dataset repository.
    print("\nCreating/checking private repository...")

    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )

    print("Repository:", repo_id)
    print("Visibility: PRIVATE")

    # Generate metadata.
    metadata = {
        "dataset_name": "Robotics Simulation DAPT",
        "version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Robotics simulation domain-adaptive pretraining corpus "
            "collected from selected open-source robotics repositories."
        ),
        "total_unique_segments": 178,
        "train_documents": 99,
        "validation_documents": 79,
        "source_format": "JSONL",
        "files": file_metadata,
        "tokenizer_independent": True,
        "notes": [
            "Original source corpus.",
            "No model-specific tokenization is included.",
            "Source repository licenses should be reviewed "
            "before redistribution."
        ]
    }

    readme = """---
pretty_name: Robotics Simulation DAPT
task_categories:
- text-generation
language:
- en
tags:
- robotics
- ros2
- gazebo
- simulation
- domain-adaptive-pretraining
- code
---

# Robotics Simulation DAPT

A robotics simulation corpus collected from selected
open-source robotics repositories.

## Dataset structure

| File | Documents |
|---|---:|
| train.jsonl | 99 |
| validation.jsonl | 79 |
| train_manifest.jsonl | Manifest |
| validation_manifest.jsonl | Manifest |

Total: 178 unique text segments.

## Intended use

Domain-adaptive pretraining (DAPT) for language models
working with robotics simulation and software.

## Format

JSONL. Each training record contains a text field.

## Important

This repository contains the original corpus.
Tokenizer-specific outputs should be stored separately.

Review the licenses of all upstream source repositories
before redistributing this dataset.

Do not assume that private repository visibility
changes the licensing obligations of upstream code.
"""

    upload_items = []

    for filename in FILES_TO_UPLOAD:

        upload_items.append({
            "path_or_fileobj": str(DATASET_DIR / filename),
            "path_in_repo": filename,
        })

    upload_items.append({
        "path_or_fileobj": BytesIO(
            json.dumps(metadata, indent=4).encode("utf-8")
        ),
        "path_in_repo": "metadata.json",
    })

    upload_items.append({
        "path_or_fileobj": BytesIO(
            readme.encode("utf-8")
        ),
        "path_in_repo": "README.md",
    })

    # Upload selected files only.
    print("\nUploading files...")

    for item in upload_items:

        print("Uploading:", item["path_in_repo"])

        api.upload_file(
            path_or_fileobj=item["path_or_fileobj"],
            path_in_repo=item["path_in_repo"],
            repo_id=repo_id,
            repo_type="dataset",
        )

    print("\n" + "=" * 60)
    print("UPLOAD COMPLETED")
    print("=" * 60)

    print("Repository:", f"https://huggingface.co/datasets/{repo_id}")
    print("Visibility: PRIVATE")
    print("Uploaded files:", len(upload_items))


if __name__ == "__main__":
    main()
