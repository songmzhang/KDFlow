import asyncio
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from typing import Any, Dict, List, Optional

from kdflow.trainer.data_processor.rollout_data_processor import (
    RolloutDataProcessor, init_prompt_worker, prepare_prompt,
)


class RolloutManager:
    """Manage batched rollout generation and data processing."""

    def __init__(
        self,
        strategy,
        rollout_group,
        is_same_tokenizer: bool,
        generate_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.args = strategy.args
        self.rollout_group = rollout_group
        self.generate_kwargs = generate_kwargs
        self.max_concurrent = (
            self.args.rollout.rollout_engine_concurrency
            * self.rollout_group.num_actors
        )
        if self.max_concurrent <= 0:
            raise ValueError(
                f"max_concurrent must be positive, got {self.max_concurrent}"
            )

        self.data_processor = RolloutDataProcessor(strategy, is_same_tokenizer)
        self.image_key = self.data_processor.image_key
        self.prompt_pool = ProcessPoolExecutor(
            max_workers=self.args.rollout.rollout_prompt_workers,
            mp_context=get_context("spawn"),
            initializer=init_prompt_worker,
            initargs=(self.args.model.student_name_or_path, self.image_key is not None),
        )
        # Keep teacher tokenization off the HTTP event loop, in the parent process.
        self.finish_pool = ThreadPoolExecutor(max_workers=1)

    def close(self):
        self.prompt_pool.shutdown(wait=True, cancel_futures=True)
        self.finish_pool.shutdown(wait=True, cancel_futures=True)

    def rollout(
        self,
        prompt_batch: List[Dict[str, Any]],
        global_step: int,
        mode: str = "train",
        **kwargs,
    ) -> tuple[List[dict], Dict[str, float]]:
        """Generate rollout samples and convert them into micro-batches."""
        if mode not in ("train", "eval"):
            raise ValueError(f"Unsupported rollout mode: {mode!r}")
        if not prompt_batch:
            return [], {}

        n_samples = self.args.rollout.n_samples_per_prompt if mode == "train" else 1
        if n_samples <= 0:
            raise ValueError(f"n_samples_per_prompt must be positive, got {n_samples}")

        sampling_params = kwargs or self.generate_kwargs
        if not sampling_params:
            raise ValueError("sampling_params must not be empty")

        with ExitStack() as rollout_memory:
            if self.args.train.enable_sleep:
                self.rollout_group.wakeup()
                rollout_memory.callback(self.rollout_group.sleep)
            groups, request_times = asyncio.run(
                self._collect(prompt_batch, n_samples, sampling_params, rollout_memory.close)
            )

        samples, outputs = zip(*(pair for group in groups for pair in group))
        batches, metrics = self.data_processor.collate(
            samples, outputs, sampling_params, global_step, mode,
        )
        metrics.update({
            "timing/rollout_per_sample/mean": sum(request_times) / len(request_times),
            "timing/rollout_per_sample/max": max(request_times),
        })
        return batches, metrics

    async def _collect(self, prompt_batch, n_samples, sampling_params, release_rollout):
        import aiohttp

        loop = asyncio.get_running_loop()
        num_requests = len(prompt_batch) * n_samples
        concurrency = min(num_requests, self.max_concurrent)
        rollout_slots = asyncio.Semaphore(concurrency)
        # Leave room for CPU stragglers while keeping rollout slots filled.
        window = 2 * ((concurrency + n_samples - 1) // n_samples)
        prompt_slots = asyncio.Semaphore(window)
        request_times = []
        generated = asyncio.Event()

        async def generate(index, prompt, images, session):
            async with rollout_slots:
                start = time.perf_counter()
                try:
                    output = await self.rollout_group.generate_one(
                        prompt=prompt, sampling_params=sampling_params, session=session, image_data=images,
                    )
                except Exception as error:
                    try:
                        health = self.rollout_group.health_check()
                    except Exception as health_error:
                        health = f"unavailable ({health_error!r})"
                    raise RuntimeError(f"Rollout request {index} failed, engine health={health}") from error
                request_times.append(time.perf_counter() - start)
            if len(request_times) == num_requests:
                generated.set()
            return output

        async def process_prompt(index, item, session):
            async with prompt_slots:
                prompt = item["stu_prompt"]
                routing_key = item.get("teacher_routing_key") if self.args.kd.multi_teacher_config else None
                images = item.get("images") if self.image_key else None
                prepared = loop.run_in_executor(self.prompt_pool, prepare_prompt, prompt, images)

                async def process_answer(offset):
                    tokens, output = await asyncio.gather(
                        prepared, generate(index * n_samples + offset, prompt, images, session),
                    )
                    sample = await loop.run_in_executor(
                        self.finish_pool, self.data_processor.finish_sample,
                        prompt, item["tea_prompt"], output, item["label"], tokens, images,
                        routing_key or None,
                    )
                    return sample, output

                return await asyncio.gather(*(process_answer(i) for i in range(n_samples)))

        async def sleep_after_generation():
            await generated.wait()
            await asyncio.to_thread(release_rollout)

        connector = aiohttp.TCPConnector(limit=concurrency)
        timeout = aiohttp.ClientTimeout(total=None, sock_read=None, sock_connect=60)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            prompts = asyncio.gather(*(
                process_prompt(i, item, session) for i, item in enumerate(prompt_batch)
            ))
            groups, _ = await asyncio.gather(prompts, sleep_after_generation())
        return groups, request_times
