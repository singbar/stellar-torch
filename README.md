# Temporal Python SDK Project Template

A modern, production-ready template for building Temporal applications using the Temporal Python SDK. It includes a fully working example workflow package, comprehensive tests, and modern Python tooling.

## Features

- Temporal workflows and activities with Pydantic models
- Async-first testing with a Temporal test environment
- Ruff linting/formatting and pre-commit hooks
- uv-based dependency and virtualenv management
- Reference ML workflow: Stellar Torch (PyTorch + MLflow)

## Prerequisites

- uv (https://docs.astral.sh/uv/)
- Temporal CLI (https://docs.temporal.io/cli#install)

## Setup

```bash
uv sync --dev
```

Optionally install pre-commit hooks:

```bash
uv run poe pre-commit-install
```

## Run Tests

Always run tests via the Poe task to ensure `PYTHONPATH` is configured:

```bash
uv run poe test
```

Tests will be skipped if heavy optional deps (`torch`, `mlflow`) are missing.

## Start Temporal Locally

```bash
temporal server start-dev
```

## Example: Stellar Torch Workflow

This repository ships with a single example workflow that demonstrates a full ML pipeline using Temporal, PyTorch, and MLflow.

- Package docs: `src/workflows/stellar_torch/README.md`
- Worker entrypoint: `src/workflows/stellar_torch/worker.py`
- Workflow module: `src/workflows/stellar_torch/workflow.py`

Start the worker in one terminal:

```bash
uv run -m src.workflows.stellar_torch.worker
```

Trigger a workflow execution from another terminal:

```bash
uv run -m src.workflows.stellar_torch.workflow
```

Artifacts and MLflow telemetry are written under `artifacts/stellar_torch` by default.

## Project Commands

```bash
# Run tests with coverage
uv run poe test

# Lint and format
uv run poe lint
uv run poe format

# Pre-commit utilities
uv run poe pre-commit-install
uv run poe pre-commit-run
uv run poe pre-commit-update
```

## Documentation

- Temporal primitives: `docs/temporal-primitives.md`
- Temporal patterns: `docs/temporal-patterns.md`
- Testing guide: `docs/testing.md`
- Writing new workflows: `docs/write-new-workflow.md`

## License

[MIT License](LICENSE)
