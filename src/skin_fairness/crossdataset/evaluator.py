"""Sequential evaluation of one checkpoint across every configured corpus.

The order of operations per corpus is deliberate: prepare, check for
contamination, infer, then score. Scoring a corpus that shares images with the
training set produces a number that looks like generalisation and is not, so the
check happens *before* the metrics exist to be quoted.

Two choices here shape everything downstream.

**The reference is the training corpus's test split, never its training rows.**
A model's accuracy on data it fitted is not a baseline for generalisation; using
it would make every external corpus look worse than it is by exactly the amount
the model memorised.

**Grouping schemes are filtered per corpus.** A corpus whose skin tone is only
band-resolved reports the binned view alone, because the six-way view would name
a precision its annotations never had.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from skin_fairness.config.schema import ExperimentConfig
from skin_fairness.crossdataset.inference import CheckpointInfo, InferenceEngine, InferenceOutput
from skin_fairness.crossdataset.protocol import (
    CrossDatasetError,
    DatasetPlan,
    build_plans,
    label_space,
    tone_coverage,
)
from skin_fairness.data.columns import IMAGE_ID, LABEL
from skin_fairness.data.contamination import ContaminationReport
from skin_fairness.data.datamodule import PreparedDataset, SkinDataModule
from skin_fairness.data.dataset import SkinDiseaseDataset
from skin_fairness.data.loaders import build_dataloader
from skin_fairness.enums import SplitName
from skin_fairness.evaluation.metrics import EvaluationResult, compute_metrics, predictions_frame
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.fairness.evaluator import FairnessEvaluator, FairnessReport
from skin_fairness.fairness.groups import build_grouping_schemes
from skin_fairness.utils.logging import get_logger, log_key_values, log_section
from skin_fairness.utils.paths import PathResolver

__all__ = ["CrossDatasetEvaluator", "DatasetEvaluation", "CrossDatasetResult"]

_LOGGER = get_logger(__name__)


@dataclass
class DatasetEvaluation:
    """Everything measured on one corpus.

    Attributes:
        plan: What was evaluated and what may be reported.
        num_images: Samples scored.
        overall: Whole-corpus standard metrics.
        fairness: Group-conditional report, ``None`` when no sample carried a
            usable skin tone.
        predictions: Per-sample predictions, in the schema Milestone 5 consumes.
        covered_classes: Classes the corpus's ground truth populates.
        class_counts: Ground-truth count per class.
        tone_counts: Count per Fitzpatrick type, plus unknown.
        contamination: Overlap with the training corpus, when checked.
        retention_rate: Fraction of source rows that survived harmonisation.
        provenance: Dataset identity and checksums, when recorded.
        failed: Whether evaluation could not be completed.
        failure_reason: Why, when it failed.
    """

    plan: DatasetPlan
    num_images: int = 0
    overall: Optional[EvaluationResult] = None
    fairness: Optional[FairnessReport] = None
    predictions: Optional[pd.DataFrame] = None
    covered_classes: Tuple[str, ...] = ()
    class_counts: Dict[str, int] = field(default_factory=dict)
    tone_counts: Dict[str, int] = field(default_factory=dict)
    contamination: Optional[ContaminationReport] = None
    retention_rate: float = float("nan")
    provenance: Optional[Dict[str, Any]] = None
    failed: bool = False
    failure_reason: Optional[str] = None

    @property
    def name(self) -> str:
        """Return the corpus name.

        Returns:
            The registry name.
        """
        return self.plan.name

    @property
    def is_reference(self) -> bool:
        """Report whether this corpus is the comparison baseline.

        Returns:
            ``True`` for the training corpus.
        """
        return self.plan.is_reference

    @property
    def usable(self) -> bool:
        """Report whether this corpus produced metrics.

        Returns:
            ``True`` when overall metrics exist.
        """
        return not self.failed and self.overall is not None

    @property
    def contaminated(self) -> bool:
        """Report whether the corpus shares images with the training set.

        Returns:
            ``True`` when a contamination check found overlap.
        """
        report = self.contamination
        return bool(report is not None and report.num_contaminated)

    def metric(self, name: str) -> float:
        """Read one overall metric.

        Args:
            name: Metric key.

        Returns:
            The value, or ``NaN`` when the corpus produced no metrics.
        """
        if self.overall is None:
            return float("nan")
        return float(self.overall.metrics.get(name, float("nan")))

    def fairness_metric(self, scheme: str, name: str) -> float:
        """Read one fairness metric.

        Args:
            scheme: Grouping scheme key.
            name: Fairness metric name.

        Returns:
            The value, or ``NaN`` when it was not computed for this corpus.
        """
        if self.fairness is None:
            return float("nan")
        try:
            report = self.fairness.scheme(scheme)
        except KeyError:
            return float("nan")
        value = report.metrics.get(name)
        return float(value.value) if value is not None else float("nan")

    def worst_group_accuracy(self, scheme: str) -> float:
        """Read the worst-served group's accuracy.

        Args:
            scheme: Grouping scheme key.

        Returns:
            The value, or ``NaN`` when unavailable.
        """
        return self.fairness_metric(scheme, "worst_group_accuracy")

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the evaluation.

        Returns:
            A JSON-serialisable dictionary. Per-sample predictions are excluded;
            they are exported separately as CSV.
        """
        return {
            "dataset": self.name,
            "plan": self.plan.to_dict(),
            "num_images": self.num_images,
            "covered_classes": list(self.covered_classes),
            "class_counts": dict(self.class_counts),
            "tone_counts": dict(self.tone_counts),
            "retention_rate": _clean(self.retention_rate),
            "overall": self.overall.to_dict() if self.overall is not None else None,
            "fairness": self.fairness.to_dict() if self.fairness is not None else None,
            "contamination": {
                "checked": self.contamination is not None,
                "contaminated_images": (
                    int(self.contamination.num_contaminated)
                    if self.contamination is not None
                    else 0
                ),
                "contaminated_fraction": (
                    round(self.contamination.contaminated_fraction, 6)
                    if self.contamination is not None
                    else 0.0
                ),
            },
            "provenance": self.provenance,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
        }


@dataclass
class CrossDatasetResult:
    """The complete cross-dataset evaluation.

    Attributes:
        evaluations: One entry per corpus, reference first.
        checkpoint: Identity of the evaluated weights.
        class_names: Class vocabulary.
        positive_classes: Classes treated as positive for the rate metrics.
        seed: Seed the evaluation ran under.
        context: Free-form provenance recorded with the report.
    """

    evaluations: List[DatasetEvaluation]
    checkpoint: Optional[CheckpointInfo] = None
    class_names: Tuple[str, ...] = ()
    positive_classes: Tuple[str, ...] = ()
    seed: int = 0
    context: Dict[str, Any] = field(default_factory=dict)

    @property
    def reference(self) -> Optional[DatasetEvaluation]:
        """Return the training corpus's evaluation.

        Returns:
            The reference evaluation, or ``None`` when it was not run.
        """
        for item in self.evaluations:
            if item.is_reference:
                return item
        return None

    @property
    def externals(self) -> List[DatasetEvaluation]:
        """Return the external corpora's evaluations.

        Returns:
            Every non-reference evaluation, in protocol order.
        """
        return [item for item in self.evaluations if not item.is_reference]

    @property
    def usable(self) -> List[DatasetEvaluation]:
        """Return the evaluations that produced metrics.

        Returns:
            Successful evaluations.
        """
        return [item for item in self.evaluations if item.usable]

    def get(self, name: str) -> Optional[DatasetEvaluation]:
        """Look up one corpus's evaluation.

        Args:
            name: Registry name.

        Returns:
            The evaluation, or ``None``.
        """
        for item in self.evaluations:
            if item.name == name:
                return item
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the whole evaluation.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "checkpoint": self.checkpoint.to_dict() if self.checkpoint is not None else None,
            "class_names": list(self.class_names),
            "positive_classes": list(self.positive_classes),
            "seed": self.seed,
            "context": dict(self.context),
            "datasets": [item.to_dict() for item in self.evaluations],
        }


def _clean(value: float) -> Optional[float]:
    """Render a float for JSON.

    Args:
        value: The value.

    Returns:
        The float, or ``None`` when not finite.
    """
    return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None


def _describe_size(size: Any) -> Any:
    """Render the configured input size for the report context.

    Args:
        size: A square edge length, or an explicit ``(height, width)``.

    Returns:
        A JSON-serialisable description. The size is recorded because a model
        evaluated at a different resolution than it was trained at is a
        different experiment, and the report must make that checkable.
    """
    if isinstance(size, (list, tuple)):
        return [int(value) for value in size]
    return int(size)


class CrossDatasetEvaluator:
    """Applies one checkpoint to every corpus in the protocol."""

    def __init__(
        self,
        config: ExperimentConfig,
        checkpoint_path: Path,
        *,
        resolver: Optional[PathResolver] = None,
        configs_root: Optional[Path] = None,
        datasets: Optional[List[str]] = None,
        check_contamination: bool = True,
        write_dataset_reports: bool = False,
    ) -> None:
        """Prepare the evaluation.

        Args:
            config: The experiment configuration.
            checkpoint_path: Checkpoint to evaluate on every corpus.
            resolver: Path resolver. Built from the configuration when omitted.
            configs_root: Root of the configuration tree.
            datasets: External corpora to evaluate. Defaults to
                ``evaluation.external_datasets``.
            check_contamination: Check each external corpus for images shared
                with the training corpus.
            write_dataset_reports: Also write each corpus's Milestone 2 data
                report. Off by default: this milestone's output is the
                comparison, and the data reports are produced by
                ``prepare_data``.

        Raises:
            CrossDatasetError: If the checkpoint or a corpus configuration
                cannot be loaded.
        """
        self.config = config
        self.resolver = resolver or PathResolver(config.paths)
        self.module = SkinDataModule(config, self.resolver)
        self.plans = build_plans(config, configs_root=configs_root, datasets=datasets)
        self.check_contamination = check_contamination
        self.write_dataset_reports = write_dataset_reports
        self.engine = InferenceEngine(config, checkpoint_path)
        self._all_schemes = {
            scheme.key: scheme for scheme in build_grouping_schemes(config.data.sensitive_attribute)
        }

    # -- Per-corpus ---------------------------------------------------------

    def _fairness_evaluator(self, plan: DatasetPlan) -> FairnessEvaluator:
        """Build a fairness evaluator restricted to a corpus's usable schemes.

        Args:
            plan: The dataset plan.

        Returns:
            An evaluator reporting only the schemes the corpus's annotation
            supports.
        """
        schemes = [self._all_schemes[key] for key in plan.schemes if key in self._all_schemes]
        return FairnessEvaluator(self.config, schemes=schemes or None)

    def _evaluation_frame(self, plan: DatasetPlan, prepared: PreparedDataset) -> pd.DataFrame:
        """Select the rows a corpus is scored on.

        Args:
            plan: The dataset plan.
            prepared: The prepared corpus.

        Returns:
            The rows to evaluate: the held-out test split for the training
            corpus, and the whole corpus for an external one.

        Raises:
            CrossDatasetError: If no rows remain.
        """
        if plan.is_reference:
            frame = prepared.subset(SplitName.TEST)
            if frame.empty:
                raise CrossDatasetError(
                    f"the training corpus {plan.name!r} has an empty test split, so there is no "
                    "held-out baseline to compare the external corpora against. Check "
                    "data.split fractions."
                )
            return frame

        frame = prepared.frame.reset_index(drop=True)
        if frame.empty:
            raise CrossDatasetError(f"{plan.name!r} produced no usable rows")
        return frame

    def _infer(self, plan: DatasetPlan, frame: pd.DataFrame) -> InferenceOutput:
        """Run the model over one corpus.

        Args:
            plan: The dataset plan.
            frame: Rows to score.

        Returns:
            The per-sample outputs.
        """
        split = SplitName.TEST
        dataset = SkinDiseaseDataset(
            frame=frame,
            transform=self.module.transforms[split],
            class_names=self.config.class_names,
            group_names=self.config.group_names,
            split=split.value,
        )
        loader = build_dataloader(
            dataset,
            self.config.data.loader,
            split,
            sampler_config=None,
            seed=self.config.seed,
        )
        identifiers = [str(value) for value in frame[IMAGE_ID].tolist()]
        return self.engine.run(loader, image_ids=identifiers)

    def evaluate_dataset(self, plan: DatasetPlan) -> DatasetEvaluation:
        """Prepare, score and audit one corpus.

        Args:
            plan: The dataset plan.

        Returns:
            The evaluation. A corpus that cannot be loaded yields a failed
            evaluation rather than aborting the run, so one missing download
            does not discard the corpora that are present.
        """
        log_section(_LOGGER, f"evaluating: {plan.name}")

        try:
            prepared = self.module.prepare(
                dataset_config=plan.data_config,
                write_reports_to_disk=self.write_dataset_reports,
            )
        except SkinFairnessError as error:
            _LOGGER.error("Skipping %s: %s", plan.name, error)
            plan.available = False
            plan.skip_reason = str(error)
            return DatasetEvaluation(
                plan=plan, failed=True, failure_reason=f"could not prepare the corpus: {error}"
            )

        contamination: Optional[ContaminationReport] = None
        if self.check_contamination and not plan.is_reference:
            try:
                contamination = self.module.check_contamination(
                    prepared, data_config=plan.data_config
                )
            except SkinFairnessError as error:
                _LOGGER.warning("Contamination check failed for %s: %s", plan.name, error)

        try:
            frame = self._evaluation_frame(plan, prepared)
            output = self._infer(plan, frame)
        except SkinFairnessError as error:
            _LOGGER.error("Scoring %s failed: %s", plan.name, error)
            return DatasetEvaluation(
                plan=plan,
                contamination=contamination,
                failed=True,
                failure_reason=str(error),
            )

        table = predictions_frame(
            output.image_ids or [str(index) for index in output.indices],
            output.targets,
            output.predictions,
            output.probabilities,
            self.config.class_names,
            groups=output.groups,
            group_names=self.config.group_names,
            skin_tones=output.skin_tones,
            split=plan.name,
        )

        overall = compute_metrics(
            output.targets,
            output.predictions,
            output.probabilities,
            self.config.class_names,
            split=plan.name,
        )

        fairness: Optional[FairnessReport] = None
        try:
            fairness = self._fairness_evaluator(plan).evaluate_frame(
                table,
                split=plan.name,
                context={
                    "dataset": plan.name,
                    "role": "reference" if plan.is_reference else "external",
                    "checkpoint": str(self.engine.checkpoint.path),
                },
            )
        except SkinFairnessError as error:
            _LOGGER.warning("No group-conditional metrics for %s: %s", plan.name, error)

        counts = frame[LABEL].value_counts().to_dict() if LABEL in frame.columns else {}
        class_counts = {
            name: int(counts.get(index, 0)) for index, name in enumerate(self.config.class_names)
        }

        evaluation = DatasetEvaluation(
            plan=plan,
            num_images=len(output),
            overall=overall,
            fairness=fairness,
            predictions=table,
            covered_classes=label_space(frame, self.config.class_names),
            class_counts=class_counts,
            tone_counts=tone_coverage(frame),
            contamination=contamination,
            retention_rate=float(prepared.statistics.retention_rate),
            provenance=(prepared.provenance.to_dict() if prepared.provenance is not None else None),
        )
        self._log_dataset(evaluation)
        return evaluation

    @staticmethod
    def _log_dataset(evaluation: DatasetEvaluation) -> None:
        """Write one corpus's headline numbers to the run log.

        Args:
            evaluation: The completed evaluation.
        """
        if evaluation.overall is None:
            return
        payload: Dict[str, Any] = {
            "images scored": f"{evaluation.num_images:,}",
            "classes present": ", ".join(evaluation.covered_classes) or "none",
            "accuracy": f"{evaluation.metric('accuracy'):.4f}",
            "balanced accuracy": f"{evaluation.metric('balanced_accuracy'):.4f}",
            "macro F1": f"{evaluation.metric('macro_f1'):.4f}",
            "MCC": f"{evaluation.metric('mcc'):.4f}",
        }
        if evaluation.fairness is not None:
            for scheme in evaluation.fairness.schemes:
                key = scheme.scheme.key
                payload[f"{key}: worst-group accuracy"] = (
                    f"{evaluation.worst_group_accuracy(key):.4f}"
                )
        if evaluation.contaminated:
            report = evaluation.contamination
            assert report is not None  # guarded by `contaminated`
            payload["CONTAMINATION"] = (
                f"{report.num_contaminated} image(s) ({report.contaminated_fraction:.1%}) also "
                "appear in the training corpus"
            )
        log_key_values(_LOGGER, payload)

    # -- Whole protocol -----------------------------------------------------

    def run(self) -> CrossDatasetResult:
        """Evaluate every corpus in the protocol.

        Returns:
            The complete result.

        Raises:
            CrossDatasetError: If no corpus could be evaluated at all.
        """
        evaluations = [self.evaluate_dataset(plan) for plan in self.plans]

        if not any(item.usable for item in evaluations):
            reasons = {item.name: item.failure_reason or "unknown" for item in evaluations}
            raise CrossDatasetError(f"no corpus could be evaluated. Reasons: {reasons}")

        result = CrossDatasetResult(
            evaluations=evaluations,
            checkpoint=self.engine.checkpoint,
            class_names=self.config.class_names,
            positive_classes=tuple(self.config.fairness.positive_classes),
            seed=self.config.seed,
            context={
                "experiment": self.config.name,
                "backbone": self.config.model.backbone,
                "label_scheme": self.config.data.label.scheme.value,
                "image_size": _describe_size(self.config.data.transforms.image_size),
                "reference_split": SplitName.TEST.value,
            },
        )

        contaminated = [item.name for item in result.externals if item.contaminated]
        if contaminated:
            _LOGGER.error(
                "CONTAMINATION: %s share image content with the training corpus. Their external "
                "generalisation numbers do not measure generalisation and must not be reported "
                "as such.",
                ", ".join(contaminated),
            )
        return result
