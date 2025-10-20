# Stellar Torch Workflow

An end-to-end ML training pipeline using Temporal, PyTorch, and MLflow. The workflow orchestrates dataset materialization, model training, and evaluation with durable execution and rich telemetry.

## Components

- Workflow: `src/workflows/stellar_torch/workflow.py`
- Activities: `src/workflows/stellar_torch/activities.py`
- Worker: `src/workflows/stellar_torch/worker.py`
- Tests: `src/workflows/stellar_torch/activities_tests.py`, `src/workflows/stellar_torch/workflow_tests.py`

## Prerequisites

- Python 3.12+
- Temporal Server running locally: `temporal server start-dev`
- Dependencies installed: `uv sync --dev`

## Run

Start the worker:

```bash
uv run -m src.workflows.stellar_torch.worker
```

Execute the workflow (from another terminal):

```bash
uv run -m src.workflows.stellar_torch.workflow
```

## Configuration

Configure with Pydantic models in activities/workflow:

- DatasetConfig
  - `total_samples` (default 512)
  - `validation_split` (default 0.2)
  - `feature_count` (default 16)
  - `noise_std` (default 0.05)
  - `random_seed` (default 2025)
  - `artifact_root` (default `artifacts/stellar_torch`)

- TrainingConfig
  - `learning_rate` (default 0.01)
  - `epochs` (default 12)
  - `batch_size` (default 64)
  - `hidden_layers` (default `[128, 64, 32]`)
  - `gradient_clip_norm` (default 5.0)
  - `weight_decay` (default 1e-4)
  - `training_seed` (default 1337)
  - `mlflow_tracking_uri` (default `file:artifacts/stellar_torch/mlruns`)
  - `mlflow_experiment` (default `StellarTorchPipeline`)
  - `mlflow_run_name` (optional)
  - `checkpoint_subdir` (default `checkpoints`)

## Artifacts & Telemetry

- Dataset files per run UUID: `train.pt`, `validation.pt`
- Training checkpoint: `<run_uuid>/checkpoints/<mlflow_run_id>.pt`
- MLflow metrics: `train_loss` (per epoch), `val_loss`, `val_accuracy`
- MLflow tracking URI (default): `artifacts/stellar_torch/mlruns`

Override paths via `DatasetConfig.artifact_root` and `TrainingConfig.mlflow_tracking_uri`.

## Testing

Run from project root to ensure environment is configured:

```bash
uv run poe test
```

Tests skip if `torch` or `mlflow` are not installed.

## Notes

- Workflow remains deterministic; non-deterministic work happens in activities.
- Activities include retries, timeouts, and structured logging.
