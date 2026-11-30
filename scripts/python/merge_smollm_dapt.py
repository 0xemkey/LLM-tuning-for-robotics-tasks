
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


PROJECT_DIR = Path(__file__).resolve().parents[2]

BASE_MODEL_DIR = PROJECT_DIR / "models" / "base" / "SmolLM2-360M-Instruct"

ADAPTER_DIR = PROJECT_DIR / "models" / "robotics_dapt" / "adapter"

MERGED_MODEL_DIR = PROJECT_DIR / "models" / "robotics_dapt" / "merged"

TEMP_DIR = MERGED_MODEL_DIR.with_name(
    MERGED_MODEL_DIR.name + ".tmp"
)


def main():

    print("=" * 65)
    print("SMOLLM2 ROBOTICS LoRA MERGE")
    print("=" * 65)

    if not BASE_MODEL_DIR.is_dir():
        raise FileNotFoundError(BASE_MODEL_DIR)

    if not ADAPTER_DIR.is_dir():
        raise FileNotFoundError(ADAPTER_DIR)

    if not (ADAPTER_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(
            "adapter_config.json not found."
        )

    if MERGED_MODEL_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {MERGED_MODEL_DIR}"
        )

    if TEMP_DIR.exists():
        raise FileExistsError(
            f"Temporary directory already exists: {TEMP_DIR}\n"
            "Inspect or remove it before retrying."
        )

    print("\nBase model:", BASE_MODEL_DIR)
    print("Adapter:", ADAPTER_DIR)
    print("Output:", MERGED_MODEL_DIR)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True,
    )

    print("\nLoading base model on CPU in FP16...")

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        local_files_only=True,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = True

    print("\nLoading LoRA adapter...")

    model = PeftModel.from_pretrained(
        model,
        str(ADAPTER_DIR),
        is_trainable=False,
    )

    print("\nMerging adapter into base model...")

    merged_model = model.merge_and_unload(
        safe_merge=True
    )

    print("Merge completed.")

    TEMP_DIR.mkdir(parents=True, exist_ok=False)

    print("\nSaving merged model...")

    merged_model.save_pretrained(
        str(TEMP_DIR),
        safe_serialization=True,
        max_shard_size="2GB",
    )

    tokenizer.save_pretrained(str(TEMP_DIR))

    metadata = {
        "base_model": str(BASE_MODEL_DIR),
        "adapter": str(ADAPTER_DIR),
        "method": "LoRA merge",
        "precision": "float16",
        "merge_completed": True,
    }

    with open(
        TEMP_DIR / "merge_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    # Verify that the model configuration was saved.
    if not (TEMP_DIR / "config.json").is_file():
        raise RuntimeError("Merged model config was not saved.")

    if not any(TEMP_DIR.glob("*.safetensors")):
        raise RuntimeError("No safetensors weights were saved.")

    # Atomic final rename on the same filesystem.
    TEMP_DIR.rename(MERGED_MODEL_DIR)

    print("\n" + "=" * 65)
    print("MERGE COMPLETED")
    print("=" * 65)

    print("Merged model:", MERGED_MODEL_DIR)
    print("Base model remains unchanged.")
    print("Original adapter remains unchanged.")


if __name__ == "__main__":
    main()
