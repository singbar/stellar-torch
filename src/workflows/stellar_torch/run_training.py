"""CLI entry point to launch the Stellar Torch Temporal training workflow."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Sequence

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter

from src.workflows.stellar_torch.activities import DatasetConfig, TrainingConfig
from src.workflows.stellar_torch.workflow import (
    StellarTorchWorkflow,
    StellarTorchWorkflowInput,
)

DEFAULT_TASK_QUEUE = "stellar-torch-task-queue"
DEFAULT_ARTIFACT_ROOT = Path("artifacts/stellar_torch")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for launching a training run."""

    parser = argparse.ArgumentParser(
        description="Launch the Stellar Torch Temporal training pipeline.",
    )
    parser.add_argument(
        "--task-queue",
        default=DEFAULT_TASK_QUEUE,
        help="Temporal task queue that the worker is polling (default: %(default)s).",
    )
    parser.add_argument(
        "--workflow-id",
        default=None,
        help="Optional custom workflow ID to aid traceability.",
    )
    parser.add_argument(
        "--total-samples",
        type=int,
        default=512,
        help="Total synthetic samples to generate (default: %(default)s).",
    )
    parser.add_argument(
        "--feature-count",
        type=int,
        default=16,
        help="Number of features per sample (default: %(default)s).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Training epochs (default: %(default)s).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Learning rate for AdamW (default: %(default)s).",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=f"file:{DEFAULT_ARTIFACT_ROOT / 'mlruns'}",
        help="MLflow tracking URI (default: %(default)s).",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default="StellarTorchPipeline",
        help="Target MLflow experiment (default: %(default)s).",
    )
    parser.add_argument(
        "--mlflow-run-name",
        default=None,
        help="Optional MLflow run display name.",
    )
    parser.add_argument(
        "--artifact-root",
        default=str(DEFAULT_ARTIFACT_ROOT),
        help="Directory to persist datasets and checkpoints (default: %(default)s).",
    )
    return parser.parse_args(argv)


async def run_workflow(args: argparse.Namespace) -> None:
    """Connect to Temporal and execute the Stellar Torch training workflow."""

    # Connecting with the Pydantic data converter keeps the same serialization
    # stack as the worker, making the tutorial behaviour identical in tests and
    # in production.
    client = await Client.connect("localhost:7233", data_converter=pydantic_data_converter)

    dataset_config = DatasetConfig(
        total_samples=args.total_samples,
        feature_count=args.feature_count,
        artifact_root=args.artifact_root,
    )
    training_config = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        mlflow_experiment=args.mlflow_experiment,
        mlflow_run_name=args.mlflow_run_name,
    )

    workflow_id = args.workflow_id or f"stellar-torch-{dataset_config.random_seed}"

    result = await client.execute_workflow(
        StellarTorchWorkflow.run,
        StellarTorchWorkflowInput(dataset=dataset_config, training=training_config),
        id=workflow_id,
        task_queue=args.task_queue,
    )
    print("Workflow completed!", result.model_dump())  # noqa: T201


def main() -> None:  # pragma: no cover
    """CLI entry point."""

    # The CLI mirrors standard Temporal best practices: parse -> connect -> run.
    asyncio.run(run_workflow(parse_args()))


if __name__ == "__main__":  # pragma: no cover
    main()
