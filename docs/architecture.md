# Execution architecture

Windows hosts model training and CUDA inference. WSL hosts EvalPlus execution. Both access the shared repository through the Windows filesystem mount at /mnt/c. The WSL virtual environment remains outside the repository.
