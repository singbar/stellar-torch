"""Activity tests for the Stellar Torch training pipeline."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from temporalio.testing import ActivityEnvironment

from src.workflows.stellar_torch.activities import (
    DatasetConfig,
    DatasetMaterializationInput,
    ModelEvaluationInput,
    ModelTrainingInput,
    TrainingConfig,
    evaluate_model,
    materialize_dataset,
    train_model,
)

pytest.importorskip("torch", reason="PyTorch is required for the Stellar Torch tests.")
pytest.importorskip("mlflow", reason="MLflow is required for the Stellar Torch tests.")
# The skips above demonstrate how to guard Temporal test suites when optional
# machine learning dependencies are not installed.


@pytest.fixture
def pipeline_configs(tmp_path: Path) -> tuple[DatasetConfig, TrainingConfig]:
    """Create dataset and training config tuned for fast feedback tests."""

    # Temporary directories keep filesystem state isolated between tests while
    # mirroring the structure the tutorial uses in production.
    artifact_root = tmp_path / "artifacts"
    tracking_uri = f"file:{tmp_path / 'mlruns'}"
    dataset_config = DatasetConfig(
        total_samples=160,
        validation_split=0.25,
        feature_count=10,
        random_seed=1234,
        artifact_root=str(artifact_root),
    )
    training_config = TrainingConfig(
        epochs=3,
        batch_size=16,
        learning_rate=0.02,
        mlflow_tracking_uri=tracking_uri,
        mlflow_run_name=f"stellar-tests-{uuid.uuid4()}",
    )
    return dataset_config, training_config


class TestStellarTorchActivities:
    """Exercise dataset creation, model training, and evaluation activities."""

    @pytest.mark.asyncio
    async def test_materialize_dataset_creates_artifacts(
        self,
        pipeline_configs: tuple[DatasetConfig, TrainingConfig],
    ) -> None:
        dataset_config, _ = pipeline_configs
        env = ActivityEnvironment()
        # ActivityEnvironment gives us a minimal harness for exercising
        # activities exactly as the worker would run them.
        result = await env.run(
            materialize_dataset,
            DatasetMaterializationInput(config=dataset_config),
        )
        assert Path(result.train_path).exists()
        assert Path(result.validation_path).exists()
        assert result.train_samples + result.validation_samples == dataset_config.total_samples

    @pytest.mark.asyncio
    async def test_train_model_emits_checkpoint(
        self,
        pipeline_configs: tuple[DatasetConfig, TrainingConfig],
    ) -> None:
        dataset_config, training_config = pipeline_configs
        env = ActivityEnvironment()
        dataset = await env.run(
            materialize_dataset,
            DatasetMaterializationInput(config=dataset_config),
        )
        # Training depends on the dataset activity output, showcasing how
        # Temporal input/output types compose naturally.
        training = await env.run(
            train_model,
            ModelTrainingInput(dataset=dataset, config=training_config),
        )
        assert Path(training.checkpoint_path).exists()
        assert training.train_loss_history
        assert training.final_train_loss >= 0.0

    @pytest.mark.asyncio
    async def test_evaluate_model_reports_accuracy(
        self,
        pipeline_configs: tuple[DatasetConfig, TrainingConfig],
    ) -> None:
        dataset_config, training_config = pipeline_configs
        env = ActivityEnvironment()
        dataset = await env.run(
            materialize_dataset,
            DatasetMaterializationInput(config=dataset_config),
        )
        training = await env.run(
            train_model,
            ModelTrainingInput(dataset=dataset, config=training_config),
        )
        # Evaluation reuses the MLflow run created by training so assertions can
        # inspect realistic metrics.
        evaluation = await env.run(
            evaluate_model,
            ModelEvaluationInput(
                dataset=dataset,
                training_config=training_config,
                run_id=training.run_id,
                checkpoint_path=training.checkpoint_path,
            ),
        )
        assert 0.0 <= evaluation.validation_accuracy <= 1.0
        assert evaluation.samples_evaluated == dataset.validation_samples
