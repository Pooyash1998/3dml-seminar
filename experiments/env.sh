# keep uv, python, and caches inside this folder (source it from experiments/)
HERE="$PWD"
export UV_CACHE_DIR=$HERE/.uv-cache
export UV_PYTHON_INSTALL_DIR=$HERE/.uv-python
export UV_PROJECT_ENVIRONMENT=$HERE/.venv
export HF_HOME=$HERE/.hf
export TORCH_HOME=$HERE/.torch
export MPLCONFIGDIR=$HERE/.mpl
export PYTORCH_ENABLE_MPS_FALLBACK=1
