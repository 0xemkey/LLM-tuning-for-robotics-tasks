
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
import time
import traceback
from pathlib import Path

import torch

from evalplus.codegen import run_codegen
from evalplus.evaluate import evaluate
from evalplus.provider.hf import HuggingFaceDecoder
from stop_sequencer.stopping_criteria import StopSequenceCriteria


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODELS = {
    "base": str(PROJECT_DIR / "models" / "base" / "SmolLM2-360M-Instruct"),
    "robotics_dapt": str(PROJECT_DIR / "models" / "robotics_dapt" / "merged"),
}

DATASETS = ["humaneval", "mbpp"]

RESULTS_DIR = PROJECT_DIR / "results" / "humaneval" / "comparisons"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# BENCHMARK CONFIGURATION
# ============================================================

MAX_NEW_TOKENS = 256
BATCH_SIZE = 1
N_SAMPLES = 1
TEMPERATURE = 0.0
DTYPE = "float16"

STOP_STATS = {
    "calls": 0,
    "total_seconds": 0.0,
}

CODEGEN_STATS = {
    "calls": 0,
    "restorations": 0,
}


# ============================================================
# OPTIMIZED STOP CRITERIA
# ============================================================

def optimized_stop_call(self, input_ids, scores, **kwargs):

    start = time.perf_counter()

    try:
        if self.model_type == "causal":
            generated_ids = input_ids[:, self.input_length:]
        else:
            generated_ids = input_ids

        # Only transfer generated tokens to CPU.
        generated_cpu = (
            generated_ids.detach()
            .to("cpu")
            .tolist()
        )

        # Decode each sequence once.
        decoded_sequences = [
            self.tokenizer.decode(sequence)
            for sequence in generated_cpu
        ]

        # Preserve the original matching behavior.
        return any(
            all(
                stop_text in decoded
                for decoded in decoded_sequences
            )
            for stop_text in self.stop_texts
        )

    finally:
        STOP_STATS["calls"] += 1
        STOP_STATS["total_seconds"] += (
            time.perf_counter() - start
        )


StopSequenceCriteria.__call__ = optimized_stop_call


# ============================================================
# CRITICAL FIX:
# RESTORE STOP SEQUENCER WRAPPER AFTER EACH PROBLEM
# ============================================================

original_codegen = HuggingFaceDecoder.codegen


def safe_codegen(self, *args, **kwargs):

    # Save the clean method before StopSequencer modifies it.
    original_stopping_method = (
        self.model._get_stopping_criteria
    )

    CODEGEN_STATS["calls"] += 1

    try:
        return original_codegen(self, *args, **kwargs)

    finally:
        # Prevent recursive wrapper accumulation.
        self.model._get_stopping_criteria = (
            original_stopping_method
        )

        CODEGEN_STATS["restorations"] += 1


HuggingFaceDecoder.codegen = safe_codegen


# ============================================================
# GPU MODEL INITIALIZATION
# ============================================================

original_init = HuggingFaceDecoder.__init__


def optimized_gpu_init(self, *args, **kwargs):

    original_init(self, *args, **kwargs)

    self.max_new_tokens = MAX_NEW_TOKENS

    torch.cuda.synchronize()

    parameter = next(self.model.parameters())

    if parameter.device.type != "cuda":
        raise RuntimeError(
            f"Model is not on CUDA: {parameter.device}"
        )

    print("\n========== MODEL VERIFICATION ==========")
    print("Model:", self.name)
    print("Device:", parameter.device)
    print("Dtype:", parameter.dtype)
    print("Max new tokens:", self.max_new_tokens)

    print(
        "Allocated VRAM:",
        round(
            torch.cuda.memory_allocated(0) / 1024**3,
            3
        ),
        "GB"
    )

    print("Safe StopSequencer restoration: ACTIVE")
    print("Optimized stopping criteria: ACTIVE")
    print("GPU VERIFICATION: PASSED")
    print("========================================")


HuggingFaceDecoder.__init__ = optimized_gpu_init


# ============================================================
# CUDA PREFLIGHT
# ============================================================

def check_cuda():

    print("\n========== CUDA PREFLIGHT ==========")

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. CPU fallback is disabled."
        )

    torch.cuda.set_device(0)

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2
        ),
        "GB"
    )

    test = torch.randn(
        (1024, 1024),
        device="cuda",
        dtype=torch.float16
    )

    result = test @ test

    torch.cuda.synchronize()

    print("CUDA matrix multiplication: PASSED")

    del test, result
    torch.cuda.empty_cache()


# ============================================================
# ONE BENCHMARK
# ============================================================

def run_one(model_key, model_path, dataset):

    print("\n" + "=" * 70)
    print("MODEL:", model_key)
    print("DATASET:", dataset)
    print("MODEL PATH:", model_path)
    print("=" * 70)

    if not Path(model_path).exists():
        raise FileNotFoundError(model_path)

    run_root = RESULTS_DIR / model_key
    run_root.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(0)

    STOP_STATS["calls"] = 0
    STOP_STATS["total_seconds"] = 0.0

    CODEGEN_STATS["calls"] = 0
    CODEGEN_STATS["restorations"] = 0

    generation_start = time.perf_counter()

    sample_file = run_codegen(
        model=model_path,
        dataset=dataset,
        root=str(run_root),
        bs=BATCH_SIZE,
        n_samples=N_SAMPLES,
        temperature=TEMPERATURE,
        resume=False,
        greedy=True,
        backend="hf",
        dtype=DTYPE,
        attn_implementation="eager",
        trust_remote_code=False,
        jsonl_fmt=True,
    )

    torch.cuda.synchronize()

    generation_seconds = (
        time.perf_counter() - generation_start
    )

    sample_path = Path(sample_file)

    print("\nGenerated file:", sample_path)

    if not sample_path.resolve().is_relative_to(
        RESULTS_DIR.resolve()
    ):
        raise RuntimeError(
            f"Unexpected output location: {sample_path}"
        )

    if not sample_path.exists():
        raise FileNotFoundError(sample_path)

    with open(sample_path, "r", encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    unique_tasks = len({
        item.get("task_id")
        for item in records
    })

    short_outputs = sum(
        len(item.get("solution", "")) <= 3
        for item in records
    )

    print("\n========== GENERATION DIAGNOSTICS ==========")
    print("Generated records:", len(records))
    print("Unique tasks:", unique_tasks)
    print("Short outputs (<=3 chars):", short_outputs)
    print("Generation time:", round(generation_seconds, 2), "sec")

    print("Codegen calls:", CODEGEN_STATS["calls"])
    print("Wrapper restorations:", CODEGEN_STATS["restorations"])

    print("Stop criteria calls:", STOP_STATS["calls"])

    print(
        "Stop criteria total time:",
        round(STOP_STATS["total_seconds"], 3),
        "sec"
    )

    if STOP_STATS["calls"]:
        print(
            "Average stop check:",
            round(
                STOP_STATS["total_seconds"]
                / STOP_STATS["calls"]
                * 1000,
                3
            ),
            "ms"
        )

    print("============================================")

    # Every generated problem should have one codegen call.
    if CODEGEN_STATS["calls"] != CODEGEN_STATS["restorations"]:
        raise RuntimeError(
            "StopSequencer restoration count mismatch."
        )

    # Functional evaluation.
    print("\nStarting EvalPlus functional evaluation...")

    evaluation_start = time.perf_counter()

    eval_result = evaluate(
        dataset=dataset,
        samples=str(sample_path),
        parallel=2,
    )

    evaluation_seconds = (
        time.perf_counter() - evaluation_start
    )

    peak_vram = (
        torch.cuda.max_memory_allocated(0) / 1024**3
    )

    result = {
        "model": model_key,
        "dataset": dataset,
        "model_path": model_path,
        "sample_file": str(sample_path),
        "device": "cuda:0",
        "dtype": DTYPE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "generated_records": len(records),
        "unique_tasks": unique_tasks,
        "short_outputs": short_outputs,
        "generation_seconds": round(generation_seconds, 2),
        "evaluation_seconds": round(evaluation_seconds, 2),
        "codegen_calls": CODEGEN_STATS["calls"],
        "wrapper_restorations": CODEGEN_STATS["restorations"],
        "stop_criteria_calls": STOP_STATS["calls"],
        "stop_criteria_seconds": round(
            STOP_STATS["total_seconds"], 4
        ),
        "peak_vram_gb": round(peak_vram, 3),
        "evaluation_result": str(eval_result),
    }

    summary_path = (
        RESULTS_DIR
        / f"{model_key}_{dataset}_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== BENCHMARK RESULT ==========")
    print(json.dumps(result, indent=4, ensure_ascii=False))
    print("======================================")

    del eval_result
    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    check_cuda()

    print("\nBENCHMARK CONFIGURATION")
    print("Max new tokens:", MAX_NEW_TOKENS)
    print("Batch size:", BATCH_SIZE)
    print("Samples:", N_SAMPLES)
    print("Temperature:", TEMPERATURE)
    print("Dtype:", DTYPE)
    print("Output:", RESULTS_DIR)

    all_results = []

    total = len(MODELS) * len(DATASETS)
    current = 0

    for model_key, model_path in MODELS.items():

        for dataset in DATASETS:

            current += 1

            print(f"\n\nBENCHMARK {current}/{total}")

            try:

                result = run_one(
                    model_key,
                    model_path,
                    dataset
                )

                all_results.append(result)

            except Exception as error:

                print("\nBENCHMARK FAILED")
                print("Error:", error)
                traceback.print_exc()

                all_results.append({
                    "model": model_key,
                    "dataset": dataset,
                    "status": "FAILED",
                    "error": str(error),
                })

                if (
                    "cuda" in str(error).lower()
                    or "gpu" in str(error).lower()
                ):
                    raise

    summary_path = (
        RESULTS_DIR / "comparison_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            all_results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== PIPELINE COMPLETED ==========")
    print("Summary:", summary_path)

    for result in all_results:
        print(
            result.get("model"),
            "|",
            result.get("dataset"),
            "|",
            result.get("status", "COMPLETED")
        )


if __name__ == "__main__":
    main()
