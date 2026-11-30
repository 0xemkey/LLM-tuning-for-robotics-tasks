
import json
import hashlib
from pathlib import Path
from collections import Counter

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(r"C:\Users\mehme")

DATASET_DIR = (
    BASE_DIR
    / "Desktop"
    / "local-coding-assistant"
    / "robotics_dataset_builder"
    / "data"
    / "dapt"
    / "robotics_simulation"
)

MODEL_DIR = BASE_DIR / "SmolLM2-360M-Instruct"

OUTPUT_DIR = (
    BASE_DIR
    / "projects"
    / "llm-research"
    / "data"
    / "smollm2_robotics_tokenized"
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BLOCK_SIZE = 512

EXPECTED_TRAIN = 99
EXPECTED_VALIDATION = 79

SPLITS = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
}


# --------------------------------------------------
# LOAD JSONL
# --------------------------------------------------

def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number}"
                )

            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Missing or empty text at line {line_number}"
                )

            records.append(record)

    return records


# --------------------------------------------------
# TOKENIZATION AND PACKING
# --------------------------------------------------

def tokenize_documents(records, tokenizer):

    all_tokens = []

    for record in records:

        text = record["text"]

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        if not token_ids:
            continue

        # Document boundary
        token_ids.append(tokenizer.eos_token_id)

        all_tokens.extend(token_ids)

    total_tokens = len(all_tokens)

    blocks = []

    # Fixed-length 512 token blocks
    for start in range(
        0,
        total_tokens - BLOCK_SIZE + 1,
        BLOCK_SIZE
    ):

        block = all_tokens[start:start + BLOCK_SIZE]

        blocks.append({
            "input_ids": block,
            "attention_mask": [1] * BLOCK_SIZE
        })

    dropped_tokens = total_tokens - (
        len(blocks) * BLOCK_SIZE
    )

    return blocks, total_tokens, dropped_tokens


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("SMOLLM2 ROBOTICS DAPT TOKENIZATION")
    print("=" * 60)

    # Validate paths
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Local model directory not found: {MODEL_DIR}"
        )

    for filename in SPLITS.values():

        if not (DATASET_DIR / filename).is_file():
            raise FileNotFoundError(
                f"Missing dataset file: {filename}"
            )

    # Load local tokenizer
    print("\nLoading local SmolLM2 tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer EOS token is missing.")

    print("Tokenizer:", MODEL_DIR)
    print("Vocabulary size:", len(tokenizer))
    print("EOS token:", tokenizer.eos_token)
    print("Block size:", BLOCK_SIZE)

    # Load original splits
    print("\nLoading original Robotics DAPT corpus...")

    raw_data = {}

    for split, filename in SPLITS.items():

        path = DATASET_DIR / filename

        raw_data[split] = load_jsonl(path)

        print(
            f"{split}: {len(raw_data[split])} documents"
        )

    # Validate expected corpus
    if len(raw_data["train"]) != EXPECTED_TRAIN:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN} train documents, "
            f"found {len(raw_data['train'])}"
        )

    if len(raw_data["validation"]) != EXPECTED_VALIDATION:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION} validation documents, "
            f"found {len(raw_data['validation'])}"
        )

    # Check unique text segments
    hashes = set()

    for split_records in raw_data.values():

        for record in split_records:

            digest = hashlib.sha256(
                record["text"].encode("utf-8")
            ).hexdigest()

            hashes.add(digest)

    print("\nUnique text segments:", len(hashes))

    if len(hashes) != 178:
        raise ValueError(
            f"Expected 178 unique segments, found {len(hashes)}"
        )

    # Tokenize each split independently
    processed = {}
    statistics = {}

    for split, records in raw_data.items():

        print(f"\nTokenizing {split}...")

        blocks, token_count, dropped = tokenize_documents(
            records,
            tokenizer
        )

        if not blocks:
            raise ValueError(
                f"No complete blocks generated for {split}"
            )

        processed[split] = Dataset.from_list(blocks)

        statistics[split] = {
            "documents": len(records),
            "tokens_before_grouping": token_count,
            "blocks": len(blocks),
            "tokens_after_grouping": len(blocks) * BLOCK_SIZE,
            "dropped_tokens": dropped
        }

        print("Tokens:", token_count)
        print("Blocks:", len(blocks))
        print("Dropped remainder tokens:", dropped)

    # Save output separately from original corpus
    print("\nSaving tokenized dataset...")

    output_dataset = DatasetDict({
        "train": processed["train"],
        "validation": processed["validation"]
    })

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dataset.save_to_disk(str(OUTPUT_DIR))

    # Save metadata
    metadata = {
        "base_model": "SmolLM2-360M-Instruct",
        "model_path": str(MODEL_DIR),
        "source_dataset": str(DATASET_DIR),
        "tokenizer_vocab_size": len(tokenizer),
        "block_size": BLOCK_SIZE,
        "objective": "causal_language_modeling",
        "original_segments": len(hashes),
        "statistics": statistics
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("TOKENIZATION COMPLETED")
    print("=" * 60)

    print(json.dumps(metadata, indent=4))

    print("\nOutput:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
