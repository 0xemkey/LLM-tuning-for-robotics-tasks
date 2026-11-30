import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
import random
import re
import subprocess
import time
import traceback
from collections import Counter
from pathlib import Path

import torch

from evalplus.codegen import run_codegen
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

# This run is intentionally HumanEval-only.
DATASET = "humaneval"

# Keep old results_gpu_fixed data untouched.
RESULTS_DIR = PROJECT_DIR / "results" / "humaneval"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# BENCHMARK CONFIGURATION
# ============================================================

MAX_NEW_TOKENS = 256
BATCH_SIZE = 1
N_SAMPLES = 10
TEMPERATURE = 0.8
DTYPE = "float16"
SEED = 20261128

# EvalPlus was installed in this WSL virtual environment.
WSL_EVALPLUS = "/home/mehmet/evalplus-env/bin/evalplus.evaluate"
WSL_PARALLEL = "4"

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

        generated_cpu = generated_ids.detach().to("cpu").tolist()

        decoded_sequences = [
            self.tokenizer.decode(sequence)
            for sequence in generated_cpu
        ]

        return any(
            all(stop_text in decoded for decoded in decoded_sequences)
            for stop_text in self.stop_texts
        )

    finally:
        STOP_STATS["calls"] += 1
        STOP_STATS["total_seconds"] += time.perf_counter() - start


StopSequenceCriteria.__call__ = optimized_stop_call


# ============================================================
# RESTORE STOP SEQUENCER WRAPPER AFTER EACH CODEGEN CALL
# ============================================================

original_codegen = HuggingFaceDecoder.codegen


def safe_codegen(self, *args, **kwargs):
    original_stopping_method = self.model._get_stopping_criteria
    CODEGEN_STATS["calls"] += 1

    try:
        return original_codegen(self, *args, **kwargs)
    finally:
        self.model._get_stopping_criteria = original_stopping_method
        CODEGEN_STATS["restorations"] += 1


HuggingFaceDecoder.codegen = safe_codegen


# ============================================================
# GPU MODEL INITIALIZATION
# ============================================================

original_init = HuggingFaceDecoder.__init__

# Force EvalPlus HuggingFace backend to place the entire model on CUDA:0.
_hf_init_globals = original_init.__globals__
_original_auto_model_class = _hf_init_globals["AutoModelForCausalLM"]


class _ForcedGPUAutoModel:
    @staticmethod
    def from_pretrained(model_name, *args, **kwargs):
        kwargs["device_map"] = {"": 0}
        print("[GPU ENFORCEMENT] Forcing device_map={'': 0} (CUDA GPU 0)")
        model = _original_auto_model_class.from_pretrained(
            model_name, *args, **kwargs
        )

        device_map = getattr(model, "hf_device_map", {})
        invalid = {
            name: device
            for name, device in device_map.items()
            if device not in (0, "cuda:0")
        }
        if invalid:
            raise RuntimeError(
                f"Model was not placed entirely on CUDA GPU 0: {invalid}"
            )
        return model


_hf_init_globals["AutoModelForCausalLM"] = _ForcedGPUAutoModel


def optimized_gpu_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.max_new_tokens = MAX_NEW_TOKENS

    torch.cuda.synchronize()

    parameter_devices = {
        str(parameter.device)
        for parameter in self.model.parameters()
    }
    buffer_devices = {
        str(buffer.device)
        for buffer in self.model.buffers()
    }
    if parameter_devices != {"cuda:0"}:
        raise RuntimeError(
            "GPU-only enforcement failed. Parameter devices: "
            f"{sorted(parameter_devices)}"
        )
    if buffer_devices and buffer_devices != {"cuda:0"}:
        raise RuntimeError(
            "GPU-only enforcement failed. Buffer devices: "
            f"{sorted(buffer_devices)}"
        )

    parameter = next(self.model.parameters())
    hf_device_map = getattr(self.model, "hf_device_map", {})

    print("\n========== MODEL VERIFICATION ==========")
    print("Model:", self.name)
    print("Device:", parameter.device)
    print("All parameter devices:", sorted(parameter_devices))
    print("All buffer devices:", sorted(buffer_devices))
    print("HF device map:", hf_device_map)
    print("Dtype:", parameter.dtype)
    print("Max new tokens:", self.max_new_tokens)
    print("GPU-ONLY PLACEMENT: PASSED")
    print(
        "Allocated VRAM:",
        round(torch.cuda.memory_allocated(0) / 1024**3, 3),
        "GB",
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
        raise RuntimeError("CUDA unavailable. CPU fallback is disabled.")

    torch.cuda.set_device(0)
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2,
        ),
        "GB",
    )

    test = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
    result = test @ test
    torch.cuda.synchronize()
    print("CUDA matrix multiplication: PASSED")

    del test, result
    torch.cuda.empty_cache()


# ============================================================
# VALIDATE GENERATED SAMPLE COUNT
# ============================================================

def validate_samples(sample_path):
    with open(sample_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    counts = Counter(item.get("task_id") for item in records)
    expected_tasks = 164

    print("\n========== GENERATION VALIDATION ==========")
    print("Generated records:", len(records))
    print("Unique tasks:", len(counts))
    print("Expected records:", expected_tasks * N_SAMPLES)

    wrong_counts = {
        task_id: count
        for task_id, count in counts.items()
        if count != N_SAMPLES
    }

    if len(records) != expected_tasks * N_SAMPLES:
        raise RuntimeError(
            f"Expected {expected_tasks * N_SAMPLES} records, "
            f"but found {len(records)}."
        )

    if len(counts) != expected_tasks:
        raise RuntimeError(
            f"Expected {expected_tasks} unique tasks, found {len(counts)}."
        )

    if wrong_counts:
        raise RuntimeError(
            f"Some tasks do not have exactly {N_SAMPLES} samples: "
            f"{wrong_counts}"
        )

    short_outputs = sum(
        len(item.get("solution", "")) <= 3
        for item in records
    )

    print("Samples per task: exactly", N_SAMPLES)
    print("Short outputs (<=3 chars):", short_outputs)
    print("SAMPLE VALIDATION: PASSED")
    print("===========================================")

    return len(records), len(counts), short_outputs


# ============================================================
# RUN EVALPLUS IN WSL
# ============================================================

def run_wsl_evaluation(sample_path, model_key):
    print("\nStarting EvalPlus evaluation inside WSL...")

    wslpath_result = subprocess.run(
        ["wsl", "wslpath", "-a", str(sample_path.resolve())],
        capture_output=True,
        text=True,
        check=True,
    )
    wsl_sample_path = wslpath_result.stdout.strip()

    if not wsl_sample_path:
        raise RuntimeError("wslpath returned an empty path.")

    command = [
        "wsl",
        WSL_EVALPLUS,
        DATASET,
        "--samples",
        wsl_sample_path,
        "--parallel",
        WSL_PARALLEL,
        "--test_details",
    ]

    print("WSL sample path:", wsl_sample_path)
    print("Evaluation command:", " ".join(command))

    start = time.perf_counter()
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - start

    output = (completed.stdout or "") + (completed.stderr or "")
    print("\n========== EVALPLUS OUTPUT ==========")
    print(output)
    print("=====================================")

    log_path = (
        RESULTS_DIR / f"{model_key}_{DATASET}_evalplus.log"
    )
    log_path.write_text(output, encoding="utf-8")

    if completed.returncode != 0:
        raise RuntimeError(
            f"WSL EvalPlus failed with exit code {completed.returncode}. "
            f"See log: {log_path}"
        )

    # Capture the printed Pass@k values for the summary JSON.
    pass_lines = [
        line.strip()
        for line in output.splitlines()
        if re.search(r"pass@\d+\s*:", line, flags=re.IGNORECASE)
    ]

    return {
        "evaluation_seconds": round(elapsed, 2),
        "evaluation_log": str(log_path),
        "pass_metrics_lines": pass_lines,
        "wsl_sample_path": wsl_sample_path,
    }


# ============================================================
# ONE MODEL RUN
# ============================================================

def run_one(model_key, model_path):
    print("\n" + "=" * 72)
    print("MODEL:", model_key)
    print("DATASET:", DATASET)
    print("MODEL PATH:", model_path)
    print("=" * 72)

    if not Path(model_path).exists():
        raise FileNotFoundError(model_path)

    # Reset random generators before each model for reproducibility.
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    run_root = RESULTS_DIR / model_key
    run_root.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(0)

    STOP_STATS["calls"] = 0
    STOP_STATS["total_seconds"] = 0.0
    CODEGEN_STATS["calls"] = 0
    CODEGEN_STATS["restorations"] = 0

    print("\n========== GENERATION CONFIGURATION ==========")
    print("Samples per task:", N_SAMPLES)
    print("Temperature:", TEMPERATURE)
    print("Greedy:", False)
    print("Batch size:", BATCH_SIZE)
    print("Max new tokens:", MAX_NEW_TOKENS)
    print("Dtype:", DTYPE)
    print("Seed:", SEED)
    print("==============================================")

    generation_start = time.perf_counter()

    sample_file = run_codegen(
        model=model_path,
        dataset=DATASET,
        root=str(run_root),
        bs=BATCH_SIZE,
        n_samples=N_SAMPLES,
        temperature=TEMPERATURE,
        resume=False,
        greedy=False,
        backend="hf",
        dtype=DTYPE,
        attn_implementation="eager",
        trust_remote_code=False,
        jsonl_fmt=True,
    )

    torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - generation_start

    sample_path = Path(sample_file)

    print("\nGenerated file:", sample_path)

    if not sample_path.resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise RuntimeError(f"Unexpected output location: {sample_path}")

    if not sample_path.exists():
        raise FileNotFoundError(sample_path)

    record_count, unique_tasks, short_outputs = validate_samples(sample_path)

    print("\n========== GENERATION DIAGNOSTICS ==========")
    print("Generation time:", round(generation_seconds, 2), "sec")
    print("Codegen calls:", CODEGEN_STATS["calls"])
    print("Wrapper restorations:", CODEGEN_STATS["restorations"])
    print("Stop criteria calls:", STOP_STATS["calls"])
    print(
        "Stop criteria total time:",
        round(STOP_STATS["total_seconds"], 3),
        "sec",
    )

    if STOP_STATS["calls"]:
        print(
            "Average stop check:",
            round(
                STOP_STATS["total_seconds"] / STOP_STATS["calls"] * 1000,
                3,
            ),
            "ms",
        )

    print("============================================")

    if CODEGEN_STATS["calls"] != CODEGEN_STATS["restorations"]:
        raise RuntimeError("StopSequencer restoration count mismatch.")

    evaluation_result = run_wsl_evaluation(sample_path, model_key)

    peak_vram = torch.cuda.max_memory_allocated(0) / 1024**3

    result = {
        "model": model_key,
        "dataset": DATASET,
        "model_path": model_path,
        "sample_file": str(sample_path),
        "device": "cuda:0",
        "dtype": DTYPE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "samples_per_task": N_SAMPLES,
        "temperature": TEMPERATURE,
        "greedy": False,
        "seed": SEED,
        "generated_records": record_count,
        "unique_tasks": unique_tasks,
        "short_outputs": short_outputs,
        "generation_seconds": round(generation_seconds, 2),
        "codegen_calls": CODEGEN_STATS["calls"],
        "wrapper_restorations": CODEGEN_STATS["restorations"],
        "stop_criteria_calls": STOP_STATS["calls"],
        "stop_criteria_seconds": round(STOP_STATS["total_seconds"], 4),
        "peak_vram_gb": round(peak_vram, 3),
        **evaluation_result,
    }

    summary_path = RESULTS_DIR / f"{model_key}_{DATASET}_pass10_summary.json"
    summary_path.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== MODEL RESULT ==========")
    print(json.dumps(result, indent=4, ensure_ascii=False))
    print("==================================")

    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    check_cuda()

    print("\nPASS@10 BENCHMARK PIPELINE")
    print("Dataset:", DATASET)
    print("Models:", ", ".join(MODELS.keys()))
    print("Samples per task:", N_SAMPLES)
    print("Temperature:", TEMPERATURE)
    print("Output:", RESULTS_DIR)

    all_results = []

    for model_key, model_path in MODELS.items():
        try:
            result = run_one(model_key, model_path)
            all_results.append(result)

        except Exception as error:
            print("\nBENCHMARK FAILED")
            print("Model:", model_key)
            print("Error:", error)
            traceback.print_exc()

            all_results.append({
                "model": model_key,
                "dataset": DATASET,
                "status": "FAILED",
                "error": str(error),
            })

            # Stop immediately on GPU errors or generation/evaluation errors.
            raise

    summary_path = RESULTS_DIR / "pass10_comparison_summary.json"
    summary_path.write_text(
        json.dumps(all_results, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== PIPELINE COMPLETED ==========")
    print("Comparison summary:", summary_path)

    for result in all_results:
        print(
            result.get("model"),
            "|",
            result.get("status", "COMPLETED"),
            "|",
            result.get("pass_metrics_lines", []),
        )


if __name__ == "__main__":
    main()
