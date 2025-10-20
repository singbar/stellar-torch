"""Worker that serves the Stellar Torch training workflow and activities."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker

from src.workflows.stellar_torch.activities import (
    evaluate_model,
    materialize_dataset,
    train_model,
)
from src.workflows.stellar_torch.workflow import StellarTorchWorkflow


async def main() -> None:
    """Register the workflow and activities with Temporal and start polling."""

    # Workers should be lightweight to spawn. This helper mirrors the commands
    # shared in the README so newcomers can copy-paste it into their own apps.
    client = await Client.connect("localhost:7233", data_converter=pydantic_data_converter)
    task_queue = "stellar-torch-task-queue"
    worker = Worker(
        client,
        task_queue=task_queue,
        workflows=[StellarTorchWorkflow],
        activities=[materialize_dataset, train_model, evaluate_model],
        activity_executor=ThreadPoolExecutor(max_workers=8),
    )
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
