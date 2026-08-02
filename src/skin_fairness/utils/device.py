"""Device selection and mixed-precision capability detection.

The project targets a wide hardware range: a Colab T4 (no bfloat16, no TF32), a
Colab A100 (both available), and CPU-only CI.  Rather than let a configuration
silently request something the hardware cannot honour, the helpers here resolve
the device once and report exactly which precision features are usable, so the
training engine can downgrade explicitly and log the fact.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from skin_fairness.enums import AmpDtype

__all__ = [
    "DeviceInfo",
    "resolve_device",
    "get_device_info",
    "resolve_amp_dtype",
    "memory_summary",
    "empty_cache",
]

_LOGGER = logging.getLogger(__name__)

#: Compute capability at which bfloat16 tensor cores become available (Ampere).
_BFLOAT16_MIN_CAPABILITY = (8, 0)


@dataclass(frozen=True)
class DeviceInfo:
    """Description of the compute device actually in use.

    Attributes:
        device: The resolved :class:`torch.device`.
        name: Human-readable device name.
        is_cuda: Whether the device is a CUDA GPU.
        capability: CUDA compute capability as ``(major, minor)``, or ``None``
            on CPU.
        total_memory_gb: Total device memory in gibibytes, or ``None`` on CPU.
        supports_bfloat16: Whether bfloat16 autocast is usable.
        supports_tf32: Whether TF32 matrix multiplication is usable.
    """

    device: torch.device
    name: str
    is_cuda: bool
    capability: Optional[tuple[int, int]]
    total_memory_gb: Optional[float]
    supports_bfloat16: bool
    supports_tf32: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the description for logging and experiment tracking.

        Returns:
            A JSON-serialisable summary.
        """
        return {
            "device": str(self.device),
            "name": self.name,
            "is_cuda": self.is_cuda,
            "capability": (
                ".".join(str(value) for value in self.capability) if self.capability else None
            ),
            "total_memory_gb": self.total_memory_gb,
            "supports_bfloat16": self.supports_bfloat16,
            "supports_tf32": self.supports_tf32,
        }


def resolve_device(spec: str = "auto") -> torch.device:
    """Resolve a configured device specification into a concrete device.

    Args:
        spec: ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"cuda:N"``.

    Returns:
        The resolved device. ``"auto"`` selects CUDA when available and CPU
        otherwise. An explicit CUDA request on a machine without CUDA falls back
        to CPU with a warning rather than raising, so that a configuration
        written for a GPU run remains runnable in CPU-only CI.

    Raises:
        ValueError: If ``spec`` is not a recognised device specification, or
            names a CUDA index that does not exist.
    """
    normalised = spec.strip().lower()

    if normalised == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalised == "cpu":
        return torch.device("cpu")
    if normalised == "cuda" or normalised.startswith("cuda:"):
        if not torch.cuda.is_available():
            _LOGGER.warning(
                "device=%r requested but CUDA is unavailable; falling back to CPU", spec
            )
            return torch.device("cpu")
        if normalised.startswith("cuda:"):
            index_text = normalised.split(":", 1)[1]
            try:
                index = int(index_text)
            except ValueError as error:
                raise ValueError(f"invalid CUDA device index in {spec!r}") from error
            if index >= torch.cuda.device_count():
                raise ValueError(
                    f"device={spec!r} requested but only {torch.cuda.device_count()} "
                    "CUDA device(s) are present"
                )
            return torch.device(f"cuda:{index}")
        return torch.device("cuda")

    raise ValueError(
        f"unrecognised device specification {spec!r}; expected auto, cpu, cuda or cuda:N"
    )


def get_device_info(device: torch.device) -> DeviceInfo:
    """Describe a device, including its mixed-precision capabilities.

    Args:
        device: The device to describe.

    Returns:
        A populated :class:`DeviceInfo`.
    """
    if device.type != "cuda":
        return DeviceInfo(
            device=device,
            name="cpu",
            is_cuda=False,
            capability=None,
            total_memory_gb=None,
            supports_bfloat16=False,
            supports_tf32=False,
        )

    index = device.index if device.index is not None else torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    capability = torch.cuda.get_device_capability(index)

    supports_bfloat16 = capability >= _BFLOAT16_MIN_CAPABILITY
    if hasattr(torch.cuda, "is_bf16_supported"):
        supports_bfloat16 = bool(torch.cuda.is_bf16_supported())

    return DeviceInfo(
        device=device,
        name=properties.name,
        is_cuda=True,
        capability=capability,
        total_memory_gb=round(properties.total_memory / 1024**3, 2),
        supports_bfloat16=supports_bfloat16,
        supports_tf32=capability >= _BFLOAT16_MIN_CAPABILITY,
    )


def resolve_amp_dtype(
    requested: AmpDtype,
    info: DeviceInfo,
    *,
    enabled: bool = True,
) -> Optional[torch.dtype]:
    """Resolve the autocast dtype that the current hardware can actually honour.

    Args:
        requested: The dtype named in the configuration.
        info: Description of the device in use.
        enabled: Whether mixed precision is enabled at all.

    Returns:
        The torch dtype to pass to ``torch.autocast``, or ``None`` when mixed
        precision is disabled or unavailable.

    Note:
        A bfloat16 request on pre-Ampere hardware is downgraded to float16 with
        a warning rather than raising. Both are valid mixed-precision choices;
        silently continuing in float32 would instead make a run mysteriously
        slower, and aborting would make one configuration unusable across the
        two GPU types a Colab session may hand out.
    """
    if not enabled:
        return None
    if not info.is_cuda:
        _LOGGER.info("Mixed precision requested but the device is CPU; running in float32")
        return None
    if requested is AmpDtype.BFLOAT16:
        if info.supports_bfloat16:
            return torch.bfloat16
        _LOGGER.warning(
            "bfloat16 autocast requested but %s (compute capability %s) does not support it; "
            "using float16 with gradient scaling instead",
            info.name,
            ".".join(str(value) for value in info.capability or ()),
        )
        return torch.float16
    return torch.float16


def memory_summary(device: torch.device) -> Dict[str, float]:
    """Report current and peak CUDA memory usage in gibibytes.

    Args:
        device: The device to query.

    Returns:
        A mapping with ``allocated_gb``, ``reserved_gb``, ``max_allocated_gb``
        and ``max_reserved_gb``. Empty on CPU.
    """
    if device.type != "cuda":
        return {}
    scale = 1024**3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(device) / scale, 3),
        "reserved_gb": round(torch.cuda.memory_reserved(device) / scale, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(device) / scale, 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved(device) / scale, 3),
    }


def empty_cache(device: torch.device) -> None:
    """Release cached CUDA memory back to the driver.

    Args:
        device: The device to clear. Ignored on CPU.

    Note:
        This does not free memory held by live tensors and it costs a
        synchronisation, so it belongs between phases (for example after
        training, before a large external evaluation), not inside the inner
        loop.
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
