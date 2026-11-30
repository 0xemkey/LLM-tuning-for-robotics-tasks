# LLM Tuning for Robotics Tasks
A Windows + WSL research workspace for SmolLM2 robotics domain-adaptive pretraining (DAPT), HumanEval generation, and EvalPlus evaluation.

A research workspace for compact language models, robotics-domain adaptation, and code-generation evaluation.

The project currently focuses on adapting small language models to robotics-related text and evaluating their code-generation capabilities using established benchmarks.

## Research Scope

- **Robotics Domain-Adaptive Pretraining (DAPT):** Preparing a robotics simulation text corpus and adapting a compact language model.
- **Parameter-Efficient Fine-Tuning:** Using LoRA-based adaptation to reduce training and storage requirements.
- **Code Generation Evaluation:** Running HumanEval benchmarks through EvalPlus.
- **Model Comparison:** Exploring compact models from the SmolLM2 and Qwen3 families.

## Models

### Primary DAPT Model

| Model | Role | Model Repository |
|---|---|---|
| SmolLM2-360M-Instruct | Main model for robotics DAPT and subsequent evaluation | [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |

### Additional Models

| Model | Role | Model Repository |
|---|---|---|
| Qwen3-0.6B | Compact model for local inference and code-generation benchmarking | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3-1.7B | Larger compact-model comparison and experimentation | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |

The SmolLM2 model is the primary model used in the robotics DAPT pipeline. Qwen3 models are maintained as additional local research and comparison models; they are not assumed to have undergone the same DAPT procedure.

## Research Pipeline

The current SmolLM2 robotics DAPT workflow consists of:

1. **Dataset preparation**
   - Robotics simulation text corpus.
   - Separate training and validation JSONL files.
   - Dataset validation and metadata generation.

2. **Tokenization**
   - Local SmolLM2 tokenizer.
   - Causal language modeling objective.
   - Configurable block size (512 in the recorded experiment).
   - Hugging Face Datasets storage format.

3. **Domain adaptation**
   - SmolLM2-360M-Instruct as the base model.
   - LoRA-based parameter-efficient training.
   - Training checkpoints and metrics.

4. **Model export**
   - Adapter export.
   - Adapter merging with the base model.
   - Separate merged-model directory for inference and evaluation.

5. **Benchmarking**
   - Pass@10 sample generation.
   - HumanEval evaluation through EvalPlus.
   - Separate result directories for different model configurations.

## Benchmarks

| Benchmark / Tool | Purpose | Reference |
|---|---|---|
| HumanEval | Python code-generation benchmark | [OpenAI HumanEval](https://github.com/openai/human-eval) |
| MBPP | Mostly Basic Python Problems benchmark | [Google Research MBPP](https://github.com/google-research/google-research/tree/master/mbpp) |
| EvalPlus | Extended test suites and evaluation framework for HumanEval+ and MBPP+ | [EvalPlus](https://github.com/evalplus/evalplus) |

HumanEval is used in the current benchmark workflow. MBPP is included as a relevant benchmark reference and evaluation target supported by EvalPlus; its inclusion here does not imply that a completed MBPP experiment is available.

EvalPlus extends the original benchmark test suites to provide more rigorous correctness evaluation:
- HumanEval+ expands the HumanEval test coverage.
- MBPP+ expands the MBPP test coverage.

## External Repositories and Libraries

### Model Development

| Project | Usage | Repository |
|---|---|---|
| SmolLM | SmolLM family resources, training and evaluation references | [huggingface/smollm](https://github.com/huggingface/smollm) |
| Transformers | Model loading, tokenization and inference | [huggingface/transformers](https://github.com/huggingface/transformers) |
| PEFT | Parameter-efficient fine-tuning and LoRA | [huggingface/peft](https://github.com/huggingface/peft) |
| Datasets | Dataset preparation, tokenization and storage | [huggingface/datasets](https://github.com/huggingface/datasets) |
| PyTorch | Deep learning and GPU training | [pytorch/pytorch](https://github.com/pytorch/pytorch) |

### Evaluation

| Project | Usage | Repository |
|---|---|---|
| EvalPlus | Code-generation benchmark execution and evaluation | [evalplus/evalplus](https://github.com/evalplus/evalplus) |
| HumanEval | Original benchmark implementation and task reference | [openai/human-eval](https://github.com/openai/human-eval) |
| MBPP | Original benchmark dataset and task reference | [google-research/google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp) |

### Robotics Dataset Source

The robotics DAPT corpus is prepared using a separate robotics dataset-building pipeline.

The local dataset builder produces:
- `train.jsonl`
- `validation.jsonl`
- `train_manifest.jsonl`
- `validation_manifest.jsonl`

The dataset-builder source is maintained separately from this repository. A public source link is not listed because a public repository URL has not been established.

## Technology Stack

| Area | Technologies |
|---|---|
| Deep learning | PyTorch |
| Model loading | Hugging Face Transformers |
| Dataset processing | Hugging Face Datasets |
| Fine-tuning | PEFT / LoRA |
| Model hub | Hugging Face Hub |
| Benchmarking | EvalPlus |
| Operating environment | Windows + WSL2 |
| GPU acceleration | NVIDIA CUDA |

## Repository Structure

```text
llm-research/
│
├── configs/
│   └── paths.json
│
├── data/
│   └── processed/
│
├── docs/
│
├── environment/
│   ├── windows/
│   └── wsl/
│
├── models/
│   ├── base/
│   └── robotics_dapt/
│       ├── adapter/
│       ├── checkpoints/
│       └── merged/
│
├── reports/
│
├── results/
│   └── humaneval/
│
├── scripts/
│   ├── python/
│   ├── windows/
│   └── wsl/
│
├── src/
│   └── llm_research/
│       └── paths.py
│
└── tests/
```

Large model weights, datasets, checkpoints, and generated benchmark outputs are excluded from Git by default.

## Configuration

Machine-specific paths are separated from shared project configuration.

- `configs/paths.json`: portable repository defaults.
- `configs/paths.local.json`: local machine overrides; excluded from Git.

Create `configs/paths.local.json` using your own local paths:

```json
{
  "windows": {
    "raw_dataset": "D:/datasets/robotics_simulation"
  },
  "wsl": {
    "evalplus_environment": "/home/your-user/evalplus-env",
    "distribution": "Ubuntu"
  }
}
```

The local configuration overrides shared defaults without exposing machine-specific paths in the repository.

Python scripts access configured paths through:

```python
from llm_research.paths import get_path

model_dir = get_path("windows", "base_model")
dataset_dir = get_path("windows", "raw_dataset")
```

## Running the Pipeline

### 1. Prepare the Tokenized Dataset

```powershell
python .\scripts\python\prepare_smollm.py
```

This script validates the raw dataset and base model, tokenizes the training and validation splits, and saves the processed dataset.

### 2. Run Robotics DAPT

```powershell
python .\scripts\python\train_smollm_dapt.py
```

Training outputs are stored under:

```text
models/robotics_dapt/
├── checkpoints/
├── adapter/
└── training_metrics.json
```

### 3. Evaluate with EvalPlus

Example PowerShell command:

```powershell
.\scripts\windows\evaluate_evalplus.ps1 `
    -Samples .\results\humaneval\base\pass10_attempt\SmolLM2-360M-Instruct_hf_temp_0.8_clean_pass10.jsonl `
    -Dataset humaneval `
    -Parallel 4
```

The WSL EvalPlus environment must be installed separately; it is not copied into this repository.

## Reproducibility and Data Management

- Model weights are not committed to Git.
- Raw and tokenized datasets are stored locally.
- Training checkpoints and generated outputs are excluded from Git by default.
- Machine-specific paths belong in `configs/paths.local.json`.
- Benchmark runs should be kept in separate directories.
- Preserve benchmark configuration, sample-generation parameters, and evaluation logs when comparing models.
- Record model identifiers and revisions when reproducing experiments.

## Notes

This repository contains research scripts, configuration, documentation, and experiment records. It does not redistribute the original model weights, benchmark datasets, or third-party repositories.

Refer to the original model cards and repository documentation for licensing, usage restrictions, and citation requirements.
