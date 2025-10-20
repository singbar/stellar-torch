"""Workflow tests for the Stellar Torch Temporal training pipeline."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
from temporalio.client import Client
from temporalio.worker import Worker

from src.workflows.stellar_torch.activities import (
    DatasetConfig,
    TrainingConfig,
    evaluate_model,
    materialize_dataset,
    train_model,
)
from src.workflows.stellar_torch.workflow import (
    StellarTorchWorkflow,
    StellarTorchWorkflowInput,
    StellarTorchWorkflowOutput,
)

pytest.importorskip("torch", reason="PyTorch is required for the Stellar Torch tests.")
pytest.importorskip("mlflow", reason="MLflow is required for the Stellar Torch tests.")
# These guards keep CI pipelines green even when heavy ML dependencies are
# omitted, but also teach readers about graceful skipping patterns.


@pytest.fixture
def task_queue() -> str:
    """Provide an isolated task queue per test run."""

    return f"test-stellar-torch-{uuid.uuid4()}"


class TestStellarTorchWorkflow:
    """Integration tests covering the full training workflow lifecycle."""

    @pytest.mark.asyncio
    async def test_training_workflow_completes(
        self,
        client: Client,
        task_queue: str,
        tmp_path: Path,
    ) -> None:
        # Workflow tests mirror production configuration while still using
        # temporary directories to remain deterministic and isolated.
        artifact_root = tmp_path / "artifacts"
        tracking_uri = f"file:{tmp_path / 'mlruns'}"
        dataset_config = DatasetConfig(
            total_samples=192,
            validation_split=0.25,
            feature_count=10,
            random_seed=99,
            artifact_root=str(artifact_root),
        )
        training_config = TrainingConfig(
            epochs=4,
            batch_size=32,
            learning_rate=0.02,
            mlflow_tracking_uri=tracking_uri,
            mlflow_run_name="stellar-workflow-test",
        )

        async with Worker(
            client,
            task_queue=task_queue,
            workflows=[StellarTorchWorkflow],
            activities=[materialize_dataset, train_model, evaluate_model],
            activity_executor=ThreadPoolExecutor(max_workers=6),
        ):
            # Running the worker inside the context manager ensures activities
            # and workflows are available only for the duration of the test.
            result = await client.execute_workflow(
                StellarTorchWorkflow.run,
                StellarTorchWorkflowInput(
                    dataset=dataset_config,
                    training=training_config,
                ),
                id=f"stellar-torch-{uuid.uuid4()}",
                task_queue=task_queue,
                execution_timeout=timedelta(minutes=2),
            )

        assert isinstance(result, StellarTorchWorkflowOutput)
        assert result.training.run_id
        assert len(result.training.train_loss_history) == training_config.epochs
        assert Path(result.training.checkpoint_path).exists()
        assert 0.0 <= result.evaluation.validation_accuracy <= 1.0
        validation_samples = dataset_config.total_samples - int(
            dataset_config.total_samples * (1 - dataset_config.validation_split)
        )
        assert result.evaluation.samples_evaluated == validation_samples
