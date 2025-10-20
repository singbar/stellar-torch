"""Workflow orchestrating the Stellar Torch training pipeline with MLflow telemetry."""

from __future__ import annotations

from datetime import timedelta

import asyncio

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from pydantic import BaseModel, Field
    from temporalio.common import RetryPolicy

    from src.workflows.stellar_torch.activities import (
        DatasetConfig,
        DatasetMaterializationInput,
        DatasetMaterializationResult,
        ModelEvaluationInput,
        ModelEvaluationResult,
        ModelTrainingInput,
        ModelTrainingResult,
        TrainingConfig,
        evaluate_model,
        materialize_dataset,
        train_model,
    )


class StellarTorchWorkflowInput(BaseModel):
    """Input payload for the Stellar Torch Temporal training pipeline."""

    dataset: DatasetConfig = Field(
        default_factory=DatasetConfig,
        description="Dataset generation configuration used by the pipeline.",
    )
    training: TrainingConfig = Field(
        default_factory=TrainingConfig,
        description="Training and MLflow configuration driving the run.",
    )


class StellarTorchWorkflowOutput(BaseModel):
    """Workflow output summarising the MLflow run and evaluation metrics."""

    dataset: DatasetMaterializationResult
    training: ModelTrainingResult
    evaluation: ModelEvaluationResult


@workflow.defn
class StellarTorchWorkflow:
    """Coordinate dataset materialisation, training, and evaluation as one durable unit."""

    @workflow.run
    async def run(
        self,
        input: StellarTorchWorkflowInput,
    ) -> StellarTorchWorkflowOutput:
        """Launch the full training pipeline and return the captured metadata."""

        # Workflow code must be deterministic. We log the incoming configuration
        # so tutorial readers can see how input parameters shape activity work.
        workflow.logger.info(
            "Starting Stellar Torch training pipeline for experiment %s",
            input.training.mlflow_experiment,
        )

        # Retry policies protect against transient issues (spotty storage,
        # flaky MLflow servers) without complicating activity code.
        retry_policy = RetryPolicy(
            initial_interval=timedelta(seconds=2),
            maximum_attempts=3,
            backoff_coefficient=2.0,
        )

        # Step 1: build or fetch the dataset in an activity. Workflows keep
        # orchestration logic simple and side-effect free.
        dataset: DatasetMaterializationResult = await workflow.execute_activity(
            materialize_dataset,
            DatasetMaterializationInput(config=input.dataset),
            schedule_to_close_timeout=timedelta(seconds=30),
            start_to_close_timeout=timedelta(seconds=25),
            retry_policy=retry_policy,
        )
        workflow.logger.info(
            "Dataset %s created with %s training samples and %s validation samples",
            dataset.dataset_id,
            dataset.train_samples,
            dataset.validation_samples,
        )

        # Step 2: train the model. Activities run with full Python power while
        # still benefiting from Temporal's retries and heartbeats.
        training: ModelTrainingResult = await workflow.execute_activity(
            train_model,
            ModelTrainingInput(dataset=dataset, config=input.training),
            schedule_to_close_timeout=timedelta(minutes=4),
            start_to_close_timeout=timedelta(minutes=3, seconds=30),
            retry_policy=retry_policy,
        )
        workflow.logger.info(
            "Training run %s finished with loss %.4f; artifacts at %s",
            training.run_id,
            training.final_train_loss,
            training.artifact_uri,
        )

        # Step 3: evaluate the trained checkpoint. Using a separate activity
        # keeps each responsibility small and easy to test.
        evaluation: ModelEvaluationResult = await workflow.execute_activity(
            evaluate_model,
            ModelEvaluationInput(
                dataset=dataset,
                training_config=input.training,
                run_id=training.run_id,
                checkpoint_path=training.checkpoint_path,
            ),
            schedule_to_close_timeout=timedelta(minutes=2),
            start_to_close_timeout=timedelta(minutes=1, seconds=30),
            retry_policy=retry_policy,
        )
        workflow.logger.info(
            "Run %s achieved validation accuracy %.4f and loss %.4f",
            training.run_id,
            evaluation.validation_accuracy,
            evaluation.validation_loss,
        )

        return StellarTorchWorkflowOutput(
            dataset=dataset,
            training=training,
            evaluation=evaluation,
        )


async def main() -> None:  # pragma: no cover
    """Execute the workflow manually for exploratory runs."""

    # Workflows normally run inside Temporal, but the tutorial keeps this helper
    # to illustrate how you might trigger runs interactively during demos.
    from temporalio.client import Client  # noqa: PLC0415
    from temporalio.contrib.pydantic import pydantic_data_converter  # noqa: PLC0415

    client = await Client.connect("localhost:7233", data_converter=pydantic_data_converter)

    result = await client.execute_workflow(
        StellarTorchWorkflow.run,
        StellarTorchWorkflowInput(),
        id="stellar-torch-demo",
        task_queue="stellar-torch-task-queue",
    )
    print(f"Workflow result: {result.model_dump()}\n")  # noqa: T201


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main())
