import os

# Keep CUDA device selection automatic. Do not force CUDA_VISIBLE_DEVICES.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
import random
import re
import shutil
import subprocess
import time
import traceback

from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

from evalplus.codegen import run_codegen
from evalplus.provider.hf import HuggingFaceDecoder
from stop_sequencer.stopping_criteria import StopSequenceCriteria


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_DIR / "models" / "robotics_dapt" / "merged"

# EvalPlus uses this string to construct the output filename.
# Keep it relative so Windows backslashes do not enter the identifier.
MODEL_ARG = "models/robotics_dapt/merged"

DATASET = "humaneval"
N_SAMPLES = 10
TEMPERATURE = 0.8
MAX_NEW_TOKENS = 256
BATCH_SIZE = 1
DTYPE = "float16"
SEED = 20261128

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "humaneval"
    / "robotics_dapt"
    / "pass10_runs"
)

# Persistent directory: subsequent launches resume the same JSONL.
RUN_ROOT = RESULTS_DIR / "robotics_dapt_pass10_resume"

WSL_DISTRO = "Ubuntu"
WSL_EVALPLUS = "/home/mehmet/evalplus-env/bin/evalplus.evaluate"
WSL_PARALLEL = "4"

EXPECTED_TASKS = 164
EXPECTED_RECORDS = EXPECTED_TASKS * N_SAMPLES

LEGACY_DIR = (
    PROJECT_DIR
    / "results"
    / "humaneval"
    / "robotics_dapt"
    / "legacy_generation"
)

LEGACY_CLEAN = LEGACY_DIR / "merged_hf_temp_0.8.jsonl"
LEGACY_RAW = LEGACY_DIR / "merged_hf_temp_0.8.raw.jsonl"

STOP_STATS = {"calls": 0, "total_seconds": 0.0}
CODEGEN_STATS = {"calls": 0, "restorations": 0}


# ============================================================
# OUTPUT PATHS
# ============================================================

def get_sample_paths():
    identifier = (
        MODEL_ARG.strip("./").replace("/", "--")
        + f"_hf_temp_{TEMPERATURE}"
    )
    dataset_dir = RUN_ROOT / DATASET
    return (
        dataset_dir / f"{identifier}.jsonl",
        dataset_dir / f"{identifier}.raw.jsonl",
    )


# ============================================================
# STOP-CRITERIA OPTIMIZATION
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
# RESTORE STOPPING-CRITERIA GETTER AFTER EACH CODEGEN CALL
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
# NATIVE CUDA LOADING + STRICT GPU VERIFICATION
# ============================================================

original_init = HuggingFaceDecoder.__init__


def verified_cuda_init(self, *args, **kwargs):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. CPU fallback is disabled.")

    # Keep EvalPlus' native device_map="auto" and CUDA selection.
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

    invalid_parameter_devices = {
        device for device in parameter_devices
        if not device.startswith("cuda:")
    }
    invalid_buffer_devices = {
        device for device in buffer_devices
        if not device.startswith("cuda:")
    }

    if not parameter_devices or invalid_parameter_devices:
        raise RuntimeError(
            "GPU-only parameter check failed: "
            f"{sorted(parameter_devices)}"
        )

    if invalid_buffer_devices:
        raise RuntimeError(
            "GPU-only buffer check failed: "
            f"{sorted(buffer_devices)}"
        )

    first_parameter = next(self.model.parameters())

    print("\n========== MODEL VERIFICATION ==========")
    print("Model:", self.name)
    print("Device:", first_parameter.device)
    print("Parameter devices:", sorted(parameter_devices))
    print("Buffer devices:", sorted(buffer_devices))
    print("Dtype:", first_parameter.dtype)
    print("Max new tokens:", self.max_new_tokens)
    print(
        "Allocated VRAM:",
        round(torch.cuda.memory_allocated() / 1024**3, 3),
        "GB",
    )
    print(
        "Reserved VRAM:",
        round(torch.cuda.memory_reserved() / 1024**3, 3),
        "GB",
    )
    print("GPU-ONLY PLACEMENT: PASSED")
    print("========================================")


HuggingFaceDecoder.__init__ = verified_cuda_init


# ============================================================
# CUDA PREFLIGHT
# ============================================================

def check_cuda():
    print("\n========== CUDA PREFLIGHT ==========")
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. CPU fallback is disabled.")

    print("Current CUDA device:", torch.cuda.current_device())
    print("GPU:", torch.cuda.get_device_name())

    properties = torch.cuda.get_device_properties()
    print(
        "VRAM:",
        round(properties.total_memory / 1024**3, 2),
        "GB",
    )

    test = torch.randn(
        (1024, 1024),
        device="cuda",
        dtype=torch.float16,
    )
    result = test @ test
    torch.cuda.synchronize()

    if result.device.type != "cuda":
        raise RuntimeError("CUDA matrix multiplication failed.")

    del test, result
    gc.collect()
    torch.cuda.empty_cache()

    print("CUDA matrix multiplication: PASSED")
    print("CUDA PREFLIGHT: PASSED")
    print("===================================")


# ============================================================
# JSONL READER
# ============================================================

def read_jsonl_counts(path):
    counts = Counter()
    total = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise RuntimeError(
                    f"Invalid record type in {path}, line {line_number}"
                )

            if not {"task_id", "solution"}.issubset(record):
                raise RuntimeError(
                    f"Missing fields in {path}, line {line_number}"
                )

            counts[record["task_id"]] += 1
            total += 1

    return total, counts


# ============================================================
# PREPARE RESUME FILES
# ============================================================

def prepare_resume_files():
    print("\n========== RESUME PREPARATION ==========")

    if not LEGACY_CLEAN.is_file():
        raise FileNotFoundError(LEGACY_CLEAN)
    if not LEGACY_RAW.is_file():
        raise FileNotFoundError(LEGACY_RAW)

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    clean_target, raw_target = get_sample_paths()
    clean_target.parent.mkdir(parents=True, exist_ok=True)

    legacy_clean_total, legacy_clean_counts = read_jsonl_counts(LEGACY_CLEAN)
    legacy_raw_total, legacy_raw_counts = read_jsonl_counts(LEGACY_RAW)

    expected_legacy = Counter({
        "HumanEval/0": 10,
        "HumanEval/1": 10,
    })

    if legacy_clean_total != 20 or legacy_clean_counts != expected_legacy:
        raise RuntimeError("Legacy clean JSONL is not the expected 20-record seed.")

    if legacy_raw_total != 20 or legacy_raw_counts != expected_legacy:
        raise RuntimeError("Legacy raw JSONL is not the expected 20-record seed.")

    if clean_target.exists() and not raw_target.exists():
        current_total, current_counts = read_jsonl_counts(clean_target)

        if current_total == 20 and current_counts == expected_legacy:
            shutil.copy2(LEGACY_RAW, raw_target)
            print("Restored missing raw seed from legacy generation.")
        else:
            raise RuntimeError(
                "Clean resume file exists but raw file is missing. "
                "Refusing to overwrite or reconstruct it."
            )

    elif raw_target.exists() and not clean_target.exists():
        raise RuntimeError(
            "Raw resume file exists without clean resume file."
        )

    if not clean_target.exists():
        shutil.copy2(LEGACY_CLEAN, clean_target)
        shutil.copy2(LEGACY_RAW, raw_target)
        print("Copied legacy seed: 20 records.")
    else:
        print("Existing resume files detected; preserving them.")

    clean_total, clean_counts = read_jsonl_counts(clean_target)
    raw_total, raw_counts = read_jsonl_counts(raw_target)

    if clean_total > EXPECTED_RECORDS:
        raise RuntimeError("Resume file contains more records than expected.")

    expected_task_ids = {
        f"HumanEval/{i}" for i in range(EXPECTED_TASKS)
    }

    unexpected_tasks = sorted(
        task for task in clean_counts
        if task not in expected_task_ids
    )
    if unexpected_tasks:
        raise RuntimeError(f"Unexpected task IDs: {unexpected_tasks}")

    invalid_counts = {
        task: count
        for task, count in clean_counts.items()
        if count > N_SAMPLES
    }
    if invalid_counts:
        raise RuntimeError(
            f"Tasks have more than {N_SAMPLES} samples: {invalid_counts}"
        )

    # EvalPlus resumes from the clean JSONL. The raw file is retained
    # for diagnostics; a mismatch can happen if interruption occurred
    # between writing the clean and raw records.
    if raw_total != clean_total or raw_counts != clean_counts:
        print(
            "WARNING: raw and clean counts differ. "
            "EvalPlus resume uses the clean JSONL."
        )

    print("Resume target:", clean_target)
    print("Existing clean records:", clean_total)
    print("Existing tasks:", len(clean_counts))
    print("Expected final records:", EXPECTED_RECORDS)
    print("Expected remaining records:", EXPECTED_RECORDS - clean_total)
    print("========================================")

    return clean_target


# ============================================================
# STRICT SAMPLE VALIDATION
# ============================================================

def validate_samples(sample_path):
    total, counts = read_jsonl_counts(sample_path)

    expected_task_ids = {
        f"HumanEval/{i}" for i in range(EXPECTED_TASKS)
    }
    actual_task_ids = set(counts)

    missing_tasks = sorted(expected_task_ids - actual_task_ids)
    unexpected_tasks = sorted(actual_task_ids - expected_task_ids)

    wrong_counts = {
        task: count
        for task, count in counts.items()
        if count != N_SAMPLES
    }

    print("\n========== GENERATION VALIDATION ==========")
    print("Records:", total)
    print("Unique tasks:", len(counts))
    print("Expected records:", EXPECTED_RECORDS)
    print("Per-task distribution:", dict(sorted(Counter(counts.values()).items())))

    if missing_tasks:
        print("Missing tasks:", missing_tasks)
    if unexpected_tasks:
        print("Unexpected tasks:", unexpected_tasks)
    if wrong_counts:
        print("Incorrect counts:", wrong_counts)

    if total != EXPECTED_RECORDS or missing_tasks or unexpected_tasks or wrong_counts:
        raise RuntimeError(
            "Strict sample validation failed. EvalPlus evaluation will not start."
        )

    print("SAMPLE VALIDATION: PASSED")
    print("==========================================")

    return total, len(counts)


# ============================================================
# WSL EVALPLUS EVALUATION
# ============================================================

def run_wsl_evaluation(sample_path):
    print("\n========== WSL EVALPLUS EVALUATION ==========")

    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    path_result = subprocess.run(
        [
            "wsl",
            "-d",
            WSL_DISTRO,
            "--",
            "wslpath",
            "-a",
            str(sample_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if path_result.returncode != 0:
        raise RuntimeError(
            "wslpath failed:\n"
            + path_result.stdout
            + "\n"
            + path_result.stderr
        )

    wsl_sample_path = path_result.stdout.strip()
    evaluation_log = RUN_ROOT / "evalplus_evaluation.log"

    command = [
        "wsl",
        "-d",
        WSL_DISTRO,
        "--",
        WSL_EVALPLUS,
        DATASET,
        "--samples",
        wsl_sample_path,
        "--parallel",
        WSL_PARALLEL,
        "--test_details",
    ]

    print("Windows sample:", sample_path)
    print("WSL sample:", wsl_sample_path)
    print("EvalPlus executable:", WSL_EVALPLUS)
    print("Parallel workers:", WSL_PARALLEL)
    print("Starting EvalPlus...")

    start = time.perf_counter()

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    elapsed = time.perf_counter() - start
    output = result.stdout + "\n" + result.stderr

    evaluation_log.write_text(output, encoding="utf-8")

    print("\n========== EVALPLUS OUTPUT ==========")
    print(output[-12000:])
    print("=====================================")

    if result.returncode != 0:
        raise RuntimeError(
            f"EvalPlus exited with code {result.returncode}. "
            f"See {evaluation_log}"
        )

    pass_lines = [
        line.strip()
        for line in output.splitlines()
        if re.search(r"pass@\d+\s*:", line, flags=re.IGNORECASE)
    ]

    print("Evaluation time:", round(elapsed, 2), "seconds")
    print("Evaluation log:", evaluation_log)

    return {
        "evaluation_seconds": round(elapsed, 2),
        "evaluation_log": str(evaluation_log),
        "pass_metrics_lines": pass_lines,
        "wsl_sample_path": wsl_sample_path,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    os.chdir(PROJECT_DIR)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("ROBOTICS-DAPT ONLY - HUMAN-EVAL PASS@10")
    print("=" * 65)

    print("Project:", PROJECT_DIR)
    print("Model:", MODEL_PATH)
    print("Model argument:", MODEL_ARG)
    print("Dataset:", DATASET)
    print("Samples/task:", N_SAMPLES)
    print("Temperature:", TEMPERATURE)
    print("Batch size:", BATCH_SIZE)
    print("Dtype:", DTYPE)
    print("Seed:", SEED)
    print("Persistent run directory:", RUN_ROOT)

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Merged DAPT model not found: {MODEL_PATH}"
        )

    check_cuda()

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    sample_path = prepare_resume_files()

    print("\n========== GENERATION CONFIGURATION ==========")
    print("Samples per task:", N_SAMPLES)
    print("Greedy:", False)
    print("Batch size:", BATCH_SIZE)
    print("Max new tokens:", MAX_NEW_TOKENS)
    print("Temperature:", TEMPERATURE)
    print("Dtype:", DTYPE)
    print("Resume:", True)
    print("==============================================")

    generation_start = time.perf_counter()

    generated_path = run_codegen(
        model=MODEL_ARG,
        dataset=DATASET,
        root=str(RUN_ROOT),
        bs=BATCH_SIZE,
        n_samples=N_SAMPLES,
        temperature=TEMPERATURE,
        resume=True,
        greedy=False,
        backend="hf",
        dtype=DTYPE,
        attn_implementation="eager",
        trust_remote_code=False,
        jsonl_fmt=True,
    )

    torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - generation_start

    sample_path = Path(generated_path)

    print("\nGenerated file:", sample_path)
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    record_count, unique_tasks = validate_samples(sample_path)

    print("\n========== GENERATION DIAGNOSTICS ==========")
    print("Generation time:", round(generation_seconds, 2), "seconds")
    print("Codegen calls:", CODEGEN_STATS["calls"])
    print("Wrapper restorations:", CODEGEN_STATS["restorations"])
    print("Stop criteria calls:", STOP_STATS["calls"])
    print("Stop criteria seconds:", round(STOP_STATS["total_seconds"], 3))

    if CODEGEN_STATS["calls"] != CODEGEN_STATS["restorations"]:
        raise RuntimeError("StopSequencer restoration count mismatch.")

    print("============================================")

    evaluation = run_wsl_evaluation(sample_path)

    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    reserved_vram = torch.cuda.max_memory_reserved() / 1024**3

    summary = {
        "model": "robotics_dapt",
        "model_path": str(MODEL_PATH),
        "dataset": DATASET,
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(),
        "dtype": DTYPE,
        "temperature": TEMPERATURE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "samples_per_task": N_SAMPLES,
        "total_records": record_count,
        "unique_tasks": unique_tasks,
        "generation_seconds": round(generation_seconds, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "reserved_vram_gb": round(reserved_vram, 3),
        "codegen_calls": CODEGEN_STATS["calls"],
        "stop_criteria_calls": STOP_STATS["calls"],
        "stop_criteria_seconds": round(STOP_STATS["total_seconds"], 3),
        "sample_file": str(sample_path),
        "evaluation": evaluation,
        "completed_at": datetime.now().isoformat(),
    }

    summary_path = RUN_ROOT / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== BENCHMARK COMPLETE ==========")
    print("Model: Robotics-DAPT")
    print("Records:", record_count)
    print("Tasks:", unique_tasks)
    print("GPU:", summary["gpu"])
    print("Peak VRAM:", summary["peak_vram_gb"], "GB")
    print("Generation time:", generation_seconds)
    print("Summary:", summary_path)

    print("\nPass metrics:")
    for line in evaluation["pass_metrics_lines"]:
        print(line)

    print("========================================")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
        print(
            "Generated JSONL has been preserved. "
            "Run this script again to resume."
        )
        raise
    except Exception:
        print("\nBENCHMARK FAILED")
        traceback.print_exc()
        print(
            "\nCompleted JSONL records have been preserved. "
            "Inspect the error before restarting."
        )
        raise
