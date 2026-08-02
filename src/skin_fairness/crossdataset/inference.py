"""Checkpoint-driven inference, decoupled from training.

One checkpoint is loaded once and applied to every corpus. Nothing here builds
an optimizer, a scheduler or a loss: a cross-dataset evaluation is pure
inference, and constructing training machinery to perform it would make the
evaluation depend on hyperparameters that cannot affect its result.

That decoupling is also what makes this pipeline outlive the baseline. A future
bias-mitigation method changes how weights are *produced*; it does not change
what a forward pass means. As long as a method emits a checkpoint whose
classifier weights match the configured architecture, it is evaluated here
without a line of change - including a method that adds an adversary or an
auxiliary head, whose extra parameters are reported and ignored rather than
causing a load failure.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ContextManager, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from skin_fairness.config.schema import ExperimentConfig
from skin_fairness.crossdataset.protocol import CrossDatasetError
from skin_fairness.models.model import SkinDiseaseClassifier, build_model
from skin_fairness.training.checkpoint import CheckpointManager
from skin_fairness.utils.device import resolve_device
from skin_fairness.utils.logging import get_logger

__all__ = ["CheckpointInfo", "InferenceEngine", "InferenceOutput"]

_LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class CheckpointInfo:
    """Identity of the evaluated checkpoint.

    Attributes:
        path: File the weights were read from.
        sha256: Digest of the checkpoint file, so a reported number can be tied
            to the exact weights that produced it.
        epoch: Epoch the checkpoint was written at, when recorded.
        global_step: Optimiser step it was written at, when recorded.
        monitor: Metric that selected it, when recorded.
        monitor_value: Value of that metric.
        missing_keys: Architecture parameters absent from the checkpoint.
        unexpected_keys: Checkpoint parameters the architecture does not use -
            an auxiliary head from a mitigation method, typically.
    """

    path: Path
    sha256: str
    epoch: Optional[int] = None
    global_step: Optional[int] = None
    monitor: Optional[str] = None
    monitor_value: Optional[float] = None
    missing_keys: Tuple[str, ...] = ()
    unexpected_keys: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the checkpoint identity.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "selected_by": self.monitor,
            "selected_value": self.monitor_value,
            "missing_keys": list(self.missing_keys),
            "unexpected_keys": list(self.unexpected_keys),
        }


@dataclass
class InferenceOutput:
    """Per-sample model output for one corpus.

    Attributes:
        targets: Integer ground truth.
        predictions: Integer predictions.
        probabilities: ``(N, C)`` class probabilities.
        groups: Skin-tone group index per sample.
        skin_tones: Raw Fitzpatrick type per sample.
        indices: Row positions into the prepared metadata table.
        image_ids: Identifier per sample.
    """

    targets: np.ndarray
    predictions: np.ndarray
    probabilities: np.ndarray
    groups: np.ndarray
    skin_tones: np.ndarray
    indices: np.ndarray
    image_ids: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        """Return the number of samples.

        Returns:
            Sample count.
        """
        return int(self.targets.size)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Compute the SHA-256 digest of a file.

    Args:
        path: File to digest.
        chunk: Read size in bytes.

    Returns:
        The hex digest.
    """
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _extract_state_dict(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Find the model weights inside a checkpoint payload.

    Args:
        payload: The loaded checkpoint.

    Returns:
        The state dictionary.

    Raises:
        CrossDatasetError: If no recognisable state dictionary is present.

    Note:
        The exponential-moving-average weights are preferred when the run kept
        them, because that is the model the run's own validation metrics
        describe. Evaluating the raw weights instead would report a different
        model from the one the checkpoint was selected on.
    """
    for key in ("ema", "model", "model_state_dict", "state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, dict) and candidate:
            if key == "ema":
                _LOGGER.info(
                    "Using the EMA weights: they are the ones the run's own metrics describe"
                )
            return {str(name): value for name, value in candidate.items()}
    raise CrossDatasetError(
        "the checkpoint contains no model weights. Expected one of 'ema', 'model', "
        f"'model_state_dict' or 'state_dict'; found {sorted(payload)}"
    )


class InferenceEngine:
    """Applies one checkpoint to any number of loaders.

    The model is constructed and loaded once. Each corpus is then a forward
    pass, which is what makes "the same trained checkpoint on every dataset"
    true by construction rather than by discipline.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        checkpoint_path: Path,
        *,
        device: Optional[torch.device] = None,
        strict: bool = False,
    ) -> None:
        """Load the checkpoint and prepare the model for evaluation.

        Args:
            config: The experiment configuration, supplying the architecture and
                the class count.
            checkpoint_path: Checkpoint to evaluate.
            device: Device to run on. Resolved from the configuration when
                omitted.
            strict: Require an exact parameter match. Left ``False`` so that a
                checkpoint carrying an auxiliary head - which a future
                mitigation method will produce - loads and is reported, rather
                than failing an evaluation that does not use that head.

        Raises:
            CrossDatasetError: If the checkpoint is missing, unreadable, or
                lacks the weights for the configured architecture.
        """
        self.config = config
        path = Path(checkpoint_path)
        if not path.is_file():
            raise CrossDatasetError(
                f"checkpoint not found: {path}. Train a model first, or pass --checkpoint."
            )

        self.device = device if device is not None else resolve_device(config.device)
        model, summary = build_model(config.model, config.num_classes, device=self.device)
        self.model: SkinDiseaseClassifier = model
        self.summary = summary

        try:
            payload = CheckpointManager.load(path, map_location="cpu")
        except Exception as error:  # noqa: BLE001 - surfaced with the path that failed
            raise CrossDatasetError(f"could not read the checkpoint {path}: {error}") from error

        state = _extract_state_dict(payload)
        result = self.model.load_state_dict(state, strict=strict)
        missing = tuple(getattr(result, "missing_keys", ()) or ())
        unexpected = tuple(getattr(result, "unexpected_keys", ()) or ())

        if missing:
            raise CrossDatasetError(
                f"the checkpoint {path} is missing {len(missing)} parameter(s) the configured "
                f"architecture needs, for example {list(missing[:5])}. It was written for a "
                f"different model than {config.model.backbone!r}."
            )
        if unexpected:
            _LOGGER.info(
                "Ignoring %d checkpoint parameter(s) the evaluated architecture does not use "
                "(for example %s). This is expected for a checkpoint carrying an auxiliary head.",
                len(unexpected),
                list(unexpected[:5]),
            )

        record = payload.get("state")
        state_record: Dict[str, Any] = record if isinstance(record, dict) else {}
        self.checkpoint = CheckpointInfo(
            path=path,
            sha256=_sha256(path),
            epoch=state_record.get("epoch"),
            global_step=state_record.get("global_step"),
            monitor=payload.get("monitor"),
            monitor_value=payload.get("metric"),
            missing_keys=missing,
            unexpected_keys=unexpected,
        )

        self.model.eval()

        _LOGGER.info(
            "Loaded checkpoint %s (epoch %s) onto %s",
            path.name,
            self.checkpoint.epoch if self.checkpoint.epoch is not None else "?",
            self.device,
        )

    def _autocast(self) -> ContextManager[Any]:
        """Return the mixed-precision context used for inference.

        Returns:
            An autocast context when AMP applies to this device, otherwise a
            null context.

        Note:
            The same precision policy as training is used, so a number reported
            here matches what the run itself measured. No gradient scaler is
            needed: scaling exists to keep gradients representable, and there
            are none.
        """
        amp = self.config.training.amp
        if not amp.enabled or self.device.type != "cuda":
            return nullcontext()
        dtype = torch.bfloat16 if amp.dtype.value == "bfloat16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)

    @torch.no_grad()
    def run(self, loader: DataLoader, *, image_ids: Optional[List[str]] = None) -> InferenceOutput:
        """Run the model over one loader.

        Args:
            loader: Loader for a prepared corpus.
            image_ids: Identifiers indexed by the loader's row positions, used
                to label the exported predictions.

        Returns:
            The per-sample outputs.

        Raises:
            CrossDatasetError: If the loader yields no batches.
        """
        self.model.eval()

        targets: List[np.ndarray] = []
        predicted: List[np.ndarray] = []
        probabilities: List[np.ndarray] = []
        groups: List[np.ndarray] = []
        tones: List[np.ndarray] = []
        indices: List[np.ndarray] = []

        for batch in loader:
            images = batch.images.to(self.device, non_blocking=True)
            if self.config.model.channels_last:
                # Matches the trainer, which sets the memory format on the
                # batch and not on the module. Diverging here would evaluate
                # under a different memory layout than training used.
                images = images.contiguous(memory_format=torch.channels_last)

            with self._autocast():
                logits = self.model(images)

            probability = torch.softmax(logits.float(), dim=1)
            targets.append(_numpy(batch.labels))
            predicted.append(_numpy(probability.argmax(dim=1)))
            probabilities.append(_numpy(probability))
            groups.append(_numpy(batch.groups))
            tones.append(_numpy(batch.skin_tones))
            indices.append(_numpy(batch.indices))

        if not targets:
            raise CrossDatasetError("the loader produced no batches, so nothing could be scored")

        row_indices = np.concatenate(indices)
        identifiers: List[str] = []
        if image_ids is not None:
            identifiers = [
                image_ids[int(position)] if 0 <= int(position) < len(image_ids) else str(position)
                for position in row_indices
            ]

        return InferenceOutput(
            targets=np.concatenate(targets),
            predictions=np.concatenate(predicted),
            probabilities=np.concatenate(probabilities),
            groups=np.concatenate(groups),
            skin_tones=np.concatenate(tones),
            indices=row_indices,
            image_ids=identifiers,
        )


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    """Move a tensor to a NumPy array on the CPU.

    Args:
        tensor: The tensor to convert.

    Returns:
        The detached array.
    """
    array: np.ndarray = tensor.detach().cpu().numpy()
    return array
