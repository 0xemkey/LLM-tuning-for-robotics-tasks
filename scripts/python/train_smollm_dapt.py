
import json
import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_research.paths import get_path


import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model


# ============================================================
# PATHS
# ============================================================

MODEL_DIR = get_path("windows", "base_model")
DATASET_DIR = get_path("windows", "tokenized_dataset")
OUTPUT_DIR = get_path("windows", "robotics_dapt_output")



# ============================================================
# GPU-SAFE CONFIGURATION
# ============================================================

EPOCHS = 3

MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8

SEQUENCE_LENGTH = 512

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]

SEED = 42


# ============================================================
# CAUSAL LM COLLATOR
# ============================================================

class CausalLMCollator:

    def __call__(self, features):

        input_ids = torch.tensor(
            [x["input_ids"] for x in features],
            dtype=torch.long,
        )

        attention_mask = torch.tensor(
            [x["attention_mask"] for x in features],
            dtype=torch.long,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),
        }


# ============================================================
# GPU INFORMATION
# ============================================================

def print_gpu_info():

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Training stopped."
        )

    device = torch.cuda.current_device()

    props = torch.cuda.get_device_properties(device)

    print("\nGPU:", props.name)
    print(f"Total VRAM: {props.total_memory / 1024**3:.2f} GB")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def print_memory(stage):

    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    peak = torch.cuda.max_memory_allocated() / 1024**3

    print(
        f"[{stage}] "
        f"Allocated: {allocated:.2f} GB | "
        f"Reserved: {reserved:.2f} GB | "
        f"Peak: {peak:.2f} GB"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SMOLLM2-360M ROBOTICS DAPT")
    print("RTX 3050 Ti - 4GB VRAM CONFIGURATION")
    print("=" * 65)

    print_gpu_info()

    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    for path in [MODEL_DIR, DATASET_DIR]:

        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
    )

    print("Vocabulary:", len(tokenizer))

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\nLoading tokenized dataset...")

    dataset = load_from_disk(str(DATASET_DIR))

    train_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    print("Train blocks:", len(train_dataset))
    print("Validation blocks:", len(eval_dataset))

    if len(train_dataset) != 428:
        raise ValueError("Unexpected train block count.")

    if len(eval_dataset) != 295:
        raise ValueError("Unexpected validation block count.")

    if len(train_dataset[0]["input_ids"]) != SEQUENCE_LENGTH:
        raise ValueError("Unexpected sequence length.")

    # --------------------------------------------------------
    # Load model explicitly onto GPU
    # --------------------------------------------------------

    print("\nLoading model directly onto cuda:0...")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False

    # Verify placement: no silent CPU offloading.
    devices = {
        str(parameter.device)
        for parameter in model.parameters()
    }

    print("Model parameter devices:", devices)

    if devices != {"cuda:0"}:
        raise RuntimeError(
            f"Unexpected model placement: {devices}"
        )

    print_memory("Model loaded")

    # --------------------------------------------------------
    # Enable gradient checkpointing
    # --------------------------------------------------------

    model.gradient_checkpointing_enable()

    model.enable_input_require_grads()

    # --------------------------------------------------------
    # LoRA configuration
    # --------------------------------------------------------

    print("\nApplying LoRA...")

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.print_trainable_parameters()

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------

    params = inspect.signature(
        TrainingArguments.__init__
    ).parameters

    eval_strategy_name = (
        "eval_strategy"
        if "eval_strategy" in params
        else "evaluation_strategy"
    )

    args = {
        "output_dir": str(OUTPUT_DIR / "checkpoints"),

        "num_train_epochs": EPOCHS,

        "per_device_train_batch_size": MICRO_BATCH_SIZE,
        "per_device_eval_batch_size": 1,

        "gradient_accumulation_steps": GRADIENT_ACCUMULATION,

        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": WARMUP_RATIO,
        "lr_scheduler_type": "cosine",

        "fp16": True,
        "bf16": False,

        "gradient_checkpointing": True,

        "optim": "adamw_torch",

        "logging_steps": 10,

        "save_strategy": "epoch",
        "save_total_limit": 2,

        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,

        "eval_accumulation_steps": 1,
        "prediction_loss_only": True,

        "dataloader_num_workers": 0,
        "dataloader_pin_memory": False,

        "remove_unused_columns": False,

        "max_grad_norm": 1.0,

        "seed": SEED,
        "data_seed": SEED,

        "report_to": "none",
    }

    args[eval_strategy_name] = "epoch"

    training_args = TrainingArguments(**args)

    # --------------------------------------------------------
    # Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CausalLMCollator(),
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nTraining configuration:")
    print("Precision: FP16")
    print("GPU: cuda:0")
    print("Micro batch:", MICRO_BATCH_SIZE)
    print("Gradient accumulation:", GRADIENT_ACCUMULATION)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    print("\nStarting training...\n")

    train_result = trainer.train()

    print_memory("Training completed")

    # --------------------------------------------------------
    # Save adapter
    # --------------------------------------------------------

    final_dir = get_path("windows", "robotics_dapt_adapter")

    print("\nSaving LoRA adapter...")

    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    print("\nRunning final validation...")

    eval_metrics = trainer.evaluate()

    metrics = {
        "model": "SmolLM2-360M-Instruct",
        "objective": "robotics_DAPT",
        "method": "LoRA",
        "gpu": torch.cuda.get_device_name(0),
        "precision": "FP16",
        "sequence_length": SEQUENCE_LENGTH,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "micro_batch": MICRO_BATCH_SIZE,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "lora_rank": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "train_metrics": train_result.metrics,
        "validation_metrics": eval_metrics,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
    }

    with open(
        OUTPUT_DIR / "training_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Adapter:", final_dir)
    print("Validation loss:", eval_metrics.get("eval_loss"))

    print(
        "Peak VRAM:",
        f"{metrics['peak_vram_gb']:.2f} GB",
    )

    print("\nBase model remains unchanged.")


if __name__ == "__main__":
    main()
