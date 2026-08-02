"""Reproducibility: seeding, determinism and RNG state capture.

A fairness study compares small differences between groups, and per-group
metrics on the smallest skin-tone bins are computed from a few hundred samples.
At that scale, run-to-run variance from non-deterministic kernels is easily
large enough to reverse a conclusion.  Everything in this module exists so that
a reported difference is a property of the method rather than of the run.

Three separate concerns are handled here:

* :func:`seed_everything` seeds every RNG the training stack touches.
* :func:`enable_determinism` restricts PyTorch to deterministic kernels.
* :func:`capture_rng_state` / :func:`restore_rng_state` serialise RNG state into
  checkpoints, so a resumed run continues the *same* stochastic trajectory
  rather than merely a statistically similar one.

Note:
    Determinism is not free.  Deterministic cuDNN kernels are typically 5-15%
    slower, and a handful of operations have no deterministic implementation at
    all.  :func:`enable_determinism` therefore defaults to ``warn_only=True``:
    training proceeds, and any offending operation is reported rather than
    aborting a long Colab run near its end.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

__all__ = [
    "RngState",
    "seed_everything",
    "enable_determinism",
    "seed_worker",
    "make_generator",
    "capture_rng_state",
    "restore_rng_state",
    "derive_seed",
]

_LOGGER = logging.getLogger(__name__)

#: cuBLAS requires this workspace configuration for deterministic GEMM kernels
#: on CUDA >= 10.2. It must be set before the first CUDA context is created.
_CUBLAS_WORKSPACE_CONFIG = ":4096:8"

#: Upper bound for derived seeds, chosen to stay inside the range accepted by
#: NumPy's legacy seeding API.
_SEED_MODULUS = 2**31 - 1


@dataclass(frozen=True)
class RngState:
    """Snapshot of every random number generator used during training.

    Attributes:
        python_state: State of the :mod:`random` module.
        numpy_state: State of the NumPy legacy global generator.
        torch_state: State of the PyTorch CPU generator.
        cuda_states: States of all PyTorch CUDA generators, or ``None`` when no
            CUDA device was available at capture time.
    """

    python_state: Any
    numpy_state: Any
    torch_state: torch.Tensor
    cuda_states: Optional[list[torch.Tensor]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the snapshot for inclusion in a checkpoint.

        Returns:
            A dictionary accepted by :func:`restore_rng_state`.
        """
        return {
            "python_state": self.python_state,
            "numpy_state": self.numpy_state,
            "torch_state": self.torch_state,
            "cuda_states": self.cuda_states,
        }

    @classmethod
    def from_dict(cls, state: Dict[str, Any]) -> "RngState":
        """Reconstruct a snapshot previously produced by :meth:`to_dict`.

        Args:
            state: The serialised snapshot.

        Returns:
            The reconstructed :class:`RngState`.

        Raises:
            KeyError: If the dictionary is missing a required entry.
        """
        return cls(
            python_state=state["python_state"],
            numpy_state=state["numpy_state"],
            torch_state=state["torch_state"],
            cuda_states=state.get("cuda_states"),
        )


def seed_everything(seed: int, *, set_env: bool = True) -> int:
    """Seed every random number generator used by the training stack.

    Args:
        seed: The base seed. Must be non-negative.
        set_env: Also export ``PYTHONHASHSEED``. This only affects processes
            started afterwards - notably ``DataLoader`` workers - because the
            hash seed of the current interpreter is fixed at start-up.

    Returns:
        The seed that was applied, for convenient logging.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    if set_env:
        os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    _LOGGER.debug("Seeded python, numpy and torch RNGs with %d", seed)
    return seed


def enable_determinism(
    deterministic: bool,
    *,
    cudnn_benchmark: bool = False,
    allow_tf32: bool = False,
    warn_only: bool = True,
) -> None:
    """Configure PyTorch's determinism and performance trade-offs.

    Args:
        deterministic: Restrict PyTorch and cuDNN to deterministic algorithms.
        cudnn_benchmark: Let cuDNN autotune convolution algorithms. Ignored
            when ``deterministic`` is ``True``, since autotuning can select a
            different kernel on each run.
        allow_tf32: Permit TF32 matrix multiplications and convolutions. TF32 is
            substantially faster on Ampere-class hardware and newer, but reduces
            mantissa precision, so it is disabled under determinism.
        warn_only: Report operations lacking a deterministic implementation
            instead of raising. Keeping this enabled prevents a long run from
            dying at the first unsupported kernel.

    Note:
        ``CUBLAS_WORKSPACE_CONFIG`` is exported here because deterministic cuBLAS
        GEMMs require it. If a CUDA context already exists, the setting only
        takes effect in the next process; call this before touching any tensor
        on the GPU.
    """
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", _CUBLAS_WORKSPACE_CONFIG)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _LOGGER.info(
            "Deterministic mode enabled (cudnn.benchmark=False, TF32 disabled, warn_only=%s)",
            warn_only,
        )
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.use_deterministic_algorithms(False)
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        _LOGGER.info(
            "Deterministic mode disabled (cudnn.benchmark=%s, TF32=%s)",
            cudnn_benchmark,
            allow_tf32,
        )


def derive_seed(base_seed: int, *components: int | str) -> int:
    """Derive a stable sub-seed from a base seed and identifying components.

    Used to give each split, fold, worker or bootstrap replicate its own
    reproducible stream without any of them colliding.  The derivation is a
    deterministic function of the inputs only, so it does not depend on the
    order in which sub-seeds are requested.

    Args:
        base_seed: The experiment's global seed.
        *components: Values identifying the stream, for example ``"val"`` or a
            fold index.

    Returns:
        A non-negative seed below ``2**31 - 1``.
    """
    import hashlib

    payload = "|".join([str(base_seed), *(str(component) for component in components)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % _SEED_MODULUS


def seed_worker(worker_id: int) -> None:
    """Seed a ``DataLoader`` worker process reproducibly.

    Each worker inherits a distinct ``torch`` seed from the loader's generator,
    but NumPy and :mod:`random` are *not* seeded automatically.  Albumentations
    draws from both, so without this hook every epoch would apply a different,
    unrecorded augmentation sequence.

    Pass this as ``DataLoader(worker_init_fn=seed_worker)``.

    Args:
        worker_id: Index of the worker, supplied by PyTorch.
    """
    worker_seed = torch.initial_seed() % _SEED_MODULUS
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    _LOGGER.debug("DataLoader worker %d seeded with %d", worker_id, worker_seed)


def make_generator(seed: int, device: str = "cpu") -> torch.Generator:
    """Create a seeded :class:`torch.Generator` for a ``DataLoader`` or sampler.

    Passing an explicit generator makes shuffling and weighted sampling depend
    on this seed alone, rather than on the global RNG state - which is what
    allows a resumed run to reproduce the original sample order.

    Args:
        seed: Seed for the generator.
        device: Device the generator serves.

    Returns:
        A seeded generator.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def capture_rng_state() -> RngState:
    """Capture the current state of every relevant random number generator.

    Returns:
        A snapshot suitable for embedding in a checkpoint.
    """
    cuda_states: Optional[list[torch.Tensor]] = None
    if torch.cuda.is_available():
        cuda_states = list(torch.cuda.get_rng_state_all())
    return RngState(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_state=torch.get_rng_state(),
        cuda_states=cuda_states,
    )


def restore_rng_state(state: RngState | Dict[str, Any]) -> None:
    """Restore every random number generator from a snapshot.

    Args:
        state: A snapshot from :func:`capture_rng_state`, or its dictionary form
            as stored in a checkpoint.

    Note:
        CUDA states are restored only when the current machine exposes the same
        number of devices as the machine that wrote the checkpoint.  A mismatch
        is logged and skipped rather than raised, so that a run started on a
        multi-GPU host can still be resumed on a single-GPU Colab runtime; CPU,
        NumPy and Python streams are restored exactly in either case.
    """
    snapshot = state if isinstance(state, RngState) else RngState.from_dict(state)

    random.setstate(snapshot.python_state)
    np.random.set_state(snapshot.numpy_state)
    torch.set_rng_state(snapshot.torch_state.cpu())

    if snapshot.cuda_states is None:
        return
    if not torch.cuda.is_available():
        _LOGGER.warning("Checkpoint holds CUDA RNG state but no CUDA device is available; skipping")
        return
    if len(snapshot.cuda_states) != torch.cuda.device_count():
        _LOGGER.warning(
            "Checkpoint holds CUDA RNG state for %d device(s) but %d are present; "
            "skipping CUDA RNG restore",
            len(snapshot.cuda_states),
            torch.cuda.device_count(),
        )
        return
    torch.cuda.set_rng_state_all([tensor.cpu() for tensor in snapshot.cuda_states])
