import logging
import os
import socket
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from tqdm import tqdm

from kdflow.ray.train.student_actor import StudentRayActor


def _tensor_to_numpy(value):
    if isinstance(value, torch.Tensor) and value.device.type == "cpu" and not value.requires_grad:
        try:
            return value.numpy()
        except (TypeError, RuntimeError):
            return value  # Some dtypes or tensor views cannot be exposed as NumPy arrays.
    return value


def _prepare_ray_batch(micro_batch):
    payload = {key: _tensor_to_numpy(value) for key, value in micro_batch.items()}
    visual_inputs = micro_batch.get("stu_multi_modal_inputs")
    if visual_inputs:
        payload["stu_multi_modal_inputs"] = [
            {key: _tensor_to_numpy(value) for key, value in sample.items()} if sample is not None else None
            for sample in visual_inputs
        ]
    return payload


class StudentActorGroup:
    """
    A group of student actors

    Args:
        num_nodes (int): Number of nodes for this actor group.
        num_gpus_per_node (int): Number of gpus for this actor group.
        pg (PlacementGroup, optional): Placement group to schedule actor on.
            If none, create new placement group automatically. Defaults to None.
        num_gpus_per_actor (float, optional): Number of gpus allocated for each actor.
            If < 1.0, multiple models can share same gpu. Defaults to 1.
    """

    def __init__(
        self,
        args,
        num_nodes,
        num_gpus_per_node,
        pg=None,
        num_gpus_per_actor=1,
        resources: Dict[str, float] = None,
        num_resources_per_node: int = None,
    ) -> None:
        self._num_nodes = num_nodes
        self._num_gpus_per_node = num_gpus_per_node
        self.duplicate_actors = args.model.ring_attn_size

        # custom resources, see https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
        self._resources = resources
        self._num_resources_per_node = num_resources_per_node

        # Parse PG info (same pattern as RolloutActorGroup / TeacherActorGroup)
        if pg is not None and isinstance(pg, tuple):
            self._pg, self._reordered_bundle_indices = pg
        elif pg is not None:
            self._pg = pg
            self._reordered_bundle_indices = None
        else:
            self._pg = None
            self._reordered_bundle_indices = None

        self._initiate_actors(num_gpus_per_actor)

    def _initiate_actors(self, num_gpus_per_actor):
        world_size = self._num_nodes * self._num_gpus_per_node
        pg = self._pg

        # Use placement group to lock resources for models of same type
        if self._num_gpus_per_node > 1 and pg is None:
            bundles = [{"GPU": 1, "CPU": 1} for _ in range(self._num_nodes * self._num_gpus_per_node)]
            if self._resources:
                resources_name = list(self._resources.keys())[0]
                for i in range(len(bundles)):
                    bundles[i][resources_name] = self._num_resources_per_node

            pg = placement_group(bundles, strategy="PACK")
            ray.get(pg.ready())

        def _get_bundle_index(rank):
            """Map logical rank to actual PG bundle index using reordered_bundle_indices."""
            if self._reordered_bundle_indices is not None:
                return self._reordered_bundle_indices[rank]
            return rank

        if pg:
            master_actor = StudentRayActor.options(
                num_cpus=num_gpus_per_actor,
                num_gpus=num_gpus_per_actor,
                resources=self._resources,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=_get_bundle_index(0)
                ),
            ).remote(world_size, 0, None, None)
        else:
            master_actor = StudentRayActor.options(
                num_cpus=num_gpus_per_actor,
                num_gpus=num_gpus_per_actor,
                resources=self._resources,
            ).remote(world_size, 0, None, None)
        self._actor_handlers = [master_actor]

        # Create worker_actor
        if world_size > 1:
            master_addr, master_port = ray.get(master_actor.get_master_addr_port.remote())
            for rank in range(1, world_size):
                if pg:
                    worker_actor = StudentRayActor.options(
                        num_cpus=num_gpus_per_actor,
                        num_gpus=num_gpus_per_actor,
                        resources=self._resources,
                        scheduling_strategy=PlacementGroupSchedulingStrategy(
                            placement_group=pg,
                            placement_group_bundle_index=_get_bundle_index(rank),
                        ),
                    ).remote(world_size, rank, master_addr, master_port)
                else:
                    worker_actor = StudentRayActor.options(
                        num_cpus=num_gpus_per_actor,
                        num_gpus=num_gpus_per_actor,
                        resources=self._resources,
                    ).remote(world_size, rank, master_addr, master_port)
                self._actor_handlers.append(worker_actor)

    def async_init_model_from_pretrained(self, *args, **kwargs):
        """Init model from pretrained checkpoint.

        Returns:
            List: list of remote object refs.
        """
        return [actor.init_model_from_pretrained.remote(*args, **kwargs) for actor in self._actor_handlers]

    def async_save_model(self, save_path):
        return [actor.save_model.remote(save_path) for actor in self._actor_handlers]

    def async_save_checkpoint(self, epoch, global_step, **kwargs):
        return [actor.save_checkpoint.remote(epoch, global_step, **kwargs) for actor in self._actor_handlers]

    def load_checkpoint(self, checkpoint_path):
        states = ray.get([actor.load_checkpoint.remote(checkpoint_path) for actor in self._actor_handlers])
        return states[0]
    
    def async_run_distill(self, data):
        """ Send data to each distill worker and run distillation.

        Args: 
            data (list): global batch data
        Returns:
            List[ray.ObjectRef]: List of remote object references to the results
        """
        return self._run_all_actors(data, "fit")

    def async_run_eval(self, data):
        """Send evaluation data to every student worker."""
        data = list(data)
        if data:
            effective_actors = len(self._actor_handlers) // self.duplicate_actors
            padding_size = (-len(data)) % effective_actors
            data.extend({**data[-1], "_eval_weight": 0.0} for _ in range(padding_size))
        return self._run_all_actors(data, "evaluate")

    def _run_all_actors(self, data, actor_method):
        if not data:
            return []

        total_length = len(data)
        num_actors = len(self._actor_handlers)
        effective_actors = num_actors // self.duplicate_actors
        chunk_size = total_length // effective_actors
        refs = []
        for chunk_idx in range(effective_actors):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, total_length)
            # Convert Tensors to np.ndarray for Ray zero-copy deserialization
            chunk = [_prepare_ray_batch(mb) for mb in data[start_idx:end_idx]]
            chunk_ref = ray.put(chunk)
            for j in range(self.duplicate_actors):
                actor_idx = chunk_idx * self.duplicate_actors + j
                actor = self._actor_handlers[actor_idx]
                refs.append(getattr(actor, actor_method).remote(chunk_ref))
        return refs
    
    def sleep(self, **kwargs):
        return ray.get([actor.sleep.remote(**kwargs) for actor in self._actor_handlers])

    def wakeup(self):
        return ray.get([actor.wakeup.remote() for actor in self._actor_handlers])
    
    def export_lora_adapter(self):
        results = ray.get([actor.export_lora_adapter.remote() for actor in self._actor_handlers])
        if results[0] is None:
            raise RuntimeError("Student rank 0 did not export a LoRA adapter.")
        return results[0]

    def connect_rollout_engines(self, rollout_actors, rollout_tp_size=1):
        """Create Gloo IPC groups between training ranks and rollout engines.

        Following slime's approach: for each engine, create a Gloo group containing
        the training ranks that correspond to the engine's TP workers. This allows
        per-rank CUDA IPC serialization + gather to ensure IPC handles point to
        the same GPU as the receiving sglang TP worker.

        Args:
            rollout_actors: List of RolloutRayActor handles.
            rollout_tp_size: Number of GPUs per rollout engine (TP size).
        """
        refs = [
            actor.connect_rollout_engines.remote(rollout_actors, rollout_tp_size)
            for actor in self._actor_handlers
        ]
        ray.get(refs)

    def update_rollout_weights(self):
        """Stream FSDP weights to rollout engines via Gloo gather + CUDA IPC.

        All ranks participate: each rank serializes its local CUDA IPC data,
        gathers to the source rank via Gloo, and the source rank sends to sglang.
        """
        refs = [
            actor.update_rollout_weights.remote()
            for actor in self._actor_handlers
        ]
        ray.get(refs)
        
    def connect_teacher_actors(self, teacher_actors, num_gpus_per_actor):
        """Create Gloo IPC groups between training ranks and teacher actors.

        This process is exactly the same as connect_rollout_engines since teacher actors are also served with SGLang.

        Args:
            teacher_actors: List of TeacherRayActor handles.
            num_gpus_per_actor: Number of GPUs per teacher actor (tp_size * pp_size).
        """
        refs = [
            actor.connect_teacher_actors.remote(teacher_actors, num_gpus_per_actor)
            for actor in self._actor_handlers
        ]
        ray.get(refs)
        
    def update_teacher_weights(self, restore=False):
        """Stream FSDP weights to teacher_actors via Gloo gather + CUDA IPC.

        All ranks participate: each rank serializes its local CUDA IPC data,
        gathers to the source rank via Gloo, and the source rank sends to sglang.
        """
        refs = [
            actor.update_teacher_weights.remote(restore=restore)
            for actor in self._actor_handlers
        ]
        ray.get(refs)
