# LLM Tuning for Robotics Tasks
A Windows + WSL research workspace for SmolLM2 robotics domain-adaptive pretraining (DAPT), HumanEval generation, and EvalPlus evaluation.

## Execution split
- Windows: Hugging Face model files, training, CUDA inference, sample generation.
- WSL: EvalPlus execution using the existing `/home/mehmet/evalplus-env` environment.
- Shared repository: this folder is visible to WSL under `/mnt/c/Users/<windows-user>/projects/llm-research-reorganized`.

## Layout
- `scripts/python`: Python training, merge, data preparation, and benchmark scripts copied from the previous project.
- `scripts/windows`: PowerShell launchers, including the EvalPlus bridge.
- `scripts/wsl`: Linux EvalPlus wrapper.
- `data/processed`: tokenized robotics DAPT dataset.
- `models/base`: base SmolLM2 inference files (ONNX exports and Hugging Face cache intentionally excluded).
- `models/robotics_dapt`: merged model, adapter, and training checkpoints.
- `results/humaneval`: historical benchmark generations, kept in separate run folders.
- `environment`: snapshots of the Windows and WSL environments at discovery time.

## Important path note
Copied Python scripts may contain absolute paths from the old workspace. Review `configs/paths.json` and each script's path constants before running. The migration does not silently rewrite experiment code or benchmark parameters.

## EvalPlus from PowerShell
```powershell
.\scripts\windows\evaluate_evalplus.ps1 -Samples .\results\humaneval\base\pass10_attempt\SmolLM2-360M-Instruct_hf_temp_0.8_clean_pass10.jsonl -Dataset humaneval -Parallel 4
```

The WSL virtual environment is deliberately not copied into the repository. It remains at `/home/mehmet/evalplus-env`.
