# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Megatron-LM is NVIDIA's framework for training large language models at scale. It has two main components:
- **Megatron Core** (`megatron/core/`): Composable, GPU-optimized library for building custom training frameworks
- **Megatron Training** (`megatron/training/`): Reference training implementation with pre-configured scripts

## Build & Install

```bash
# Install from source (development)
MAX_JOBS=4 uv pip install -e .

# With all dev dependencies
uv pip install -e ".[dev,test]"
```

Requires Python >=3.10, PyTorch >=2.6.0. Uses `uv` as the package manager.

## Testing

```bash
# Run all unit tests
pytest tests/unit_tests/ -v

# Run a single test file
pytest tests/unit_tests/path/to/test_file.py -v

# Run a specific test
pytest tests/unit_tests/path/to/test_file.py::TestClass::test_name -v

# With coverage
pytest tests/ --cov=megatron
```

Default pytest options (from pyproject.toml): `--durations=15 -s -rA -x`

Functional tests in `tests/functional_tests/` run end-to-end training with golden value comparison.

## Linting & Formatting

```bash
# Auto-format changed files (runs black, isort, pylint, ruff, mypy)
tools/autoformat.sh

# Check only (no modifications)
CHECK_ONLY=true tools/autoformat.sh

# Skip docstring checks
SKIP_DOCS=true tools/autoformat.sh
```

The formatter operates on files changed vs `main` branch in `megatron/core/` and `tests/`.

**Style rules:**
- Line length: 100 characters
- Black with `--skip-magic-trailing-comma --skip-string-normalization` (preserves single quotes)
- isort with black-compatible profile
- Pre-commit hooks enforce black, isort, pylint on `megatron/core/` and `tests/unit_tests/`

## Architecture

### Parallelism Strategies (core differentiator)
- **Tensor Parallelism (TP)**: `megatron/core/tensor_parallel/` — splits layers across GPUs
- **Pipeline Parallelism (PP)**: `megatron/core/pipeline_parallel/` — splits model depth across GPUs
- **Data Parallelism (DP)**: `megatron/core/distributed/` — DDP and FSDP
- **Sequence Parallelism (SP)**: reduces activation memory by parallelizing sequence dimension
- **Context Parallelism (CP)**: handles long sequences across GPUs
- **Expert Parallelism (EP)**: distributes MoE experts across GPUs

### Training Pipeline Flow
Entry points (e.g., `pretrain_gpt.py`) follow this pattern:
1. `get_args()` → parse config (`megatron/training/arguments.py`)
2. `initialize_megatron()` → setup parallel groups (`megatron/training/initialize.py`)
3. `model_provider()` → build model from `megatron/core/models/`
4. `train()` → main loop (`megatron/training/training.py`)

### Key Modules
- `megatron/core/transformer/transformer_config.py`: Central configuration for all transformer models
- `megatron/core/models/`: Model implementations (GPT, BERT, T5, Mamba, Multimodal)
- `megatron/core/dist_checkpointing/`: Distributed checkpoint save/load with resharding support
- `megatron/core/datasets/`: Data loading and preprocessing
- `megatron/core/optimizer/`: Distributed optimizer implementations
- `megatron/core/inference/`: Inference engine and serving
- `megatron/rl/`: RLHF training support

### Quick Start Example
`examples/run_simple_mcore_train_loop.py` — minimal training loop demonstrating core API usage.

## Code Ownership

Changes to `megatron/core/` require expert reviewers + final reviewers (see `.github/CODEOWNERS`). Specialized teams own: GPT, Multimodal, Mamba, Datasets, Inference, Pipeline Parallelism, MoE, Post-training, RL.
