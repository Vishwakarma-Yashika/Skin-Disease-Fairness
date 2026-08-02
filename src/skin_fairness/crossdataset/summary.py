"""Automatic narration of a cross-dataset evaluation.

Every sentence produced here is conditional on the numbers. Nothing is
templated prose with values interpolated into it: if performance did *not* fall
on every external corpus, the summary says so, and if the dark group was not
consistently worst it does not claim that it was. A summary that always tells
the expected story is worse than no summary, because it reads as evidence.

The generated text also carries its own caveats. A drop measured against a
different label space, a corpus that shares images with the training set, and a
group too small to support an estimate are all stated in the same paragraph as
the finding they qualify, rather than in a footnote a reader can skip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skin_fairness.crossdataset.comparison import ComparisonReport, DatasetComparison
from skin_fairness.crossdataset.evaluator import CrossDatasetResult, DatasetEvaluation

__all__ = ["ExperimentSummary", "summarise"]

#: Group names understood as the darker end of the tone scale, in the order a
#: report should mention them.
_DARK_GROUPS = ("dark", "fitzpatrick_vi", "fitzpatrick_v")

#: Headline metric for "performance", chosen because it is the least sensitive
#: of the standard metrics to the class prevalence differences between corpora.
_HEADLINE = "balanced_accuracy"


def _finite(value: float) -> bool:
    """Report whether a value is usable.

    Args:
        value: The value to test.

    Returns:
        ``True`` when finite.
    """
    return isinstance(value, (int, float)) and math.isfinite(float(value))


@dataclass
class ExperimentSummary:
    """The generated narrative and the findings behind it.

    Attributes:
        headline: The one-paragraph summary.
        findings: Individual statements, in reporting order.
        caveats: Statements that qualify the findings.
        facts: Machine-readable values the narrative was derived from.
    """

    headline: str = ""
    findings: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    facts: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Render the summary as a paragraph.

        Returns:
            The findings and caveats as flowing text.
        """
        return "\n\n".join(part for part in (self.headline, *self.findings, *self.caveats) if part)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the summary.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "headline": self.headline,
            "findings": list(self.findings),
            "caveats": list(self.caveats),
            "facts": dict(self.facts),
        }


def _best_dataset(evaluations: Sequence[DatasetEvaluation]) -> Optional[DatasetEvaluation]:
    """Find the corpus with the highest headline metric.

    Args:
        evaluations: Usable evaluations.

    Returns:
        The best-performing corpus, or ``None``.
    """
    scored = [item for item in evaluations if _finite(item.metric(_HEADLINE))]
    if not scored:
        return None
    return max(scored, key=lambda item: item.metric(_HEADLINE))


def _worst_comparison(report: ComparisonReport) -> Optional[DatasetComparison]:
    """Find the external corpus that degraded most on the headline metric.

    Args:
        report: The comparison report.

    Returns:
        The worst comparison, or ``None``.
    """
    candidates = [
        item
        for item in report.comparisons
        if _HEADLINE in item.overall and _finite(item.overall[_HEADLINE].delta)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item.overall[_HEADLINE].delta)


def _dark_group_finding(
    result: CrossDatasetResult, scheme: str
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Determine whether the darker groups were consistently worst served.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme to read.

    Returns:
        A ``(statement, facts)`` pair. The statement is ``None`` when no corpus
        reported the scheme.

    Note:
        The claim is only made when it holds on *every* corpus that reported the
        scheme. Where it holds on some and not others, the corpora that dissent
        are named - a fairness claim that quietly averages away its own
        counter-examples is the failure this project exists to avoid.
    """
    worst_by_dataset: Dict[str, str] = {}
    accuracy_by_dataset: Dict[str, Dict[str, float]] = {}

    for evaluation in result.usable:
        if evaluation.fairness is None or scheme not in evaluation.plan.schemes:
            continue
        try:
            report = evaluation.fairness.scheme(scheme)
        except KeyError:
            continue
        stats = {item.name: float(item.accuracy) for item in report.stats}
        usable = {name: value for name, value in stats.items() if _finite(value)}
        if not usable:
            continue
        accuracy_by_dataset[evaluation.name] = usable
        worst_by_dataset[evaluation.name] = min(usable, key=lambda name: usable[name])

    if not worst_by_dataset:
        return None, {}

    dark_worst = {
        dataset: group for dataset, group in worst_by_dataset.items() if group in _DARK_GROUPS
    }
    others = sorted(set(worst_by_dataset) - set(dark_worst))
    facts: Dict[str, Any] = {
        "scheme": scheme,
        "worst_group_by_dataset": worst_by_dataset,
        "per_group_accuracy": accuracy_by_dataset,
    }

    total = len(worst_by_dataset)
    if len(dark_worst) == total:
        statement = (
            f"Fairness metrics indicate that darker skin groups experienced the lowest "
            f"predictive performance on every one of the {total} corpus/corpora that could "
            f"report the {scheme.replace('_', ' ')} grouping."
        )
    elif dark_worst:
        statement = (
            f"Darker skin groups were the worst-served group on {len(dark_worst)} of {total} "
            f"corpora ({', '.join(sorted(dark_worst))}), but not on "
            f"{', '.join(others)}, where the worst-served group was "
            + ", ".join(f"{worst_by_dataset[name]} on {name}" for name in others)
            + ". The disparity is therefore not uniform across populations."
        )
    else:
        statement = (
            "The darker skin groups were not the worst-served group on any corpus; the "
            "worst-served group was "
            + ", ".join(
                f"{group} on {dataset}" for dataset, group in sorted(worst_by_dataset.items())
            )
            + ". This does not establish that the model is fair, only that the disparity does "
            "not follow the expected direction here."
        )
    return statement, facts


def _degradation_sentence(report: ComparisonReport) -> Tuple[str, Dict[str, Any]]:
    """Describe whether performance fell on the external corpora.

    Args:
        report: The comparison report.

    Returns:
        A ``(statement, facts)`` pair.
    """
    deltas = {
        item.dataset: item.overall[_HEADLINE].delta
        for item in report.comparisons
        if _HEADLINE in item.overall and _finite(item.overall[_HEADLINE].delta)
    }
    if not deltas:
        return "No external corpus produced a comparable headline metric.", {}

    fell = {name: value for name, value in deltas.items() if value < 0}
    rose = {name: value for name, value in deltas.items() if value >= 0}
    facts = {"headline_metric": _HEADLINE, "delta_by_dataset": deltas}

    if len(fell) == len(deltas):
        return (
            f"Performance decreased on every external dataset " f"({len(fell)} of {len(deltas)}).",
            facts,
        )
    if not fell:
        return (
            "Performance did not decrease on any external dataset, which is unusual for a "
            "cross-population shift and warrants checking the label mapping and the "
            "contamination report before the result is relied upon.",
            facts,
        )
    return (
        f"Performance decreased on {len(fell)} of {len(deltas)} external datasets "
        f"({', '.join(sorted(fell))}) and did not decrease on "
        f"{', '.join(sorted(rose))}.",
        facts,
    )


def _significance_caveat(report: ComparisonReport) -> Optional[str]:
    """Warn where a reported drop is not distinguishable from zero.

    Args:
        report: The comparison report.

    Returns:
        The caveat, or ``None`` when every drop is significant.
    """
    if report.bootstrap_samples <= 0:
        return (
            "Confidence intervals were not estimated (bootstrap disabled), so none of the "
            "differences above can be distinguished from sampling noise."
        )
    unresolved = [
        item.dataset
        for item in report.comparisons
        if _HEADLINE in item.overall
        and item.overall[_HEADLINE].degraded
        and not item.overall[_HEADLINE].significant
    ]
    if not unresolved:
        return None
    return (
        f"On {', '.join(sorted(unresolved))} the {_HEADLINE.replace('_', ' ')} difference has a "
        f"{report.confidence:.0%} interval that includes zero, so it is not distinguishable from "
        "sampling variation at this corpus size and should not be reported as a degradation."
    )


def _label_space_caveat(report: ComparisonReport) -> Optional[str]:
    """Describe which comparisons needed a restricted reference.

    Args:
        report: The comparison report.

    Returns:
        The caveat, or ``None``.
    """
    matched = [item for item in report.comparisons if item.label_space_matched]
    if not matched:
        return None
    parts = [
        f"{item.dataset} covers {', '.join(item.covered_classes) or 'no class'} "
        f"({item.dropped_reference_rows:,} reference row(s) excluded to match)"
        for item in matched
    ]
    return (
        "Label spaces differ across corpora, so every drop above is measured against the "
        "reference corpus restricted to the same classes: " + "; ".join(parts) + ". The "
        "unrestricted reference values are retained in the exported tables, but subtracting "
        "them directly would confound the population shift with the difference in taxonomy."
    )


def _contamination_caveat(result: CrossDatasetResult) -> Optional[str]:
    """Warn when an external corpus shares images with the training set.

    Args:
        result: The completed evaluation.

    Returns:
        The caveat, or ``None``.
    """
    affected = [item for item in result.externals if item.contaminated]
    if not affected:
        return None
    parts = [
        f"{item.name} ({item.contamination.num_contaminated:,} image(s), "
        f"{item.contamination.contaminated_fraction:.1%})"
        for item in affected
        if item.contamination is not None
    ]
    return (
        "CONTAMINATION: " + ", ".join(parts) + " share image content with the training corpus. "
        "Their numbers do not measure generalisation to unseen data and must not be reported "
        "as external validation until the overlap is resolved."
    )


def _coverage_caveat(result: CrossDatasetResult) -> Optional[str]:
    """Note corpora whose skin-tone annotation restricts what can be reported.

    Args:
        result: The completed evaluation.

    Returns:
        The caveat, or ``None``.
    """
    parts = [
        f"{item.name} ({reason})"
        for item in result.evaluations
        for reason in item.plan.suppressed_schemes.values()
    ]
    if not parts:
        return None
    return "Grouping restrictions: " + "; ".join(parts)


def _low_support_caveat(result: CrossDatasetResult, scheme: str) -> Optional[str]:
    """Name the groups too small to support a per-group claim.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme to inspect.

    Returns:
        The caveat, or ``None`` when every group is adequately sampled.

    Note:
        Worst-group accuracy is by construction read off the *smallest*
        estimate, so it is the metric most exposed to a thin group. Quoting it
        without its group size is how a 9-image stratum becomes a headline.
    """
    thin: List[str] = []
    for evaluation in result.usable:
        if evaluation.fairness is None or scheme not in evaluation.plan.schemes:
            continue
        try:
            report = evaluation.fairness.scheme(scheme)
        except KeyError:
            continue
        for item in report.stats:
            if item.low_support:
                thin.append(f"{evaluation.name}/{item.name} (n={item.size})")
    if not thin:
        return None
    return (
        "Thin groups: " + ", ".join(thin) + ". Any per-group metric for these - worst-group "
        "accuracy above all - rests on very few samples and must be quoted with its group "
        "size, never as a bare point estimate."
    )


def _prevalence_caveat(result: CrossDatasetResult) -> Optional[str]:
    """Warn when corpora differ in class balance.

    Args:
        result: The completed evaluation.

    Returns:
        The caveat, or ``None`` when the corpora are comparably balanced.

    Note:
        Plain accuracy moves with class prevalence even when the model's
        behaviour is unchanged, which is why the headline metric here is
        balanced accuracy. The caveat fires when the corpora differ enough for
        that distinction to matter to a reader of the accuracy column.
    """
    profiles: Dict[str, Dict[str, float]] = {}
    for evaluation in result.usable:
        total = sum(evaluation.class_counts.values())
        if total <= 0:
            continue
        profiles[evaluation.name] = {
            name: count / total for name, count in evaluation.class_counts.items()
        }
    if len(profiles) < 2:
        return None

    class_names = sorted({name for values in profiles.values() for name in values})
    spreads = {
        name: max(values.get(name, 0.0) for values in profiles.values())
        - min(values.get(name, 0.0) for values in profiles.values())
        for name in class_names
    }
    largest = max(spreads.values()) if spreads else 0.0
    if largest < 0.15:
        return None
    return (
        f"Class prevalence differs across corpora by up to {largest:.0%} for a single class. "
        "Plain accuracy moves with prevalence even when the model's behaviour does not, so the "
        f"headline metric used throughout is {_HEADLINE.replace('_', ' ')}, which averages "
        "per-class recall and is unaffected by the mix. Read the accuracy column beside the "
        "class-support table, not on its own."
    )


def _multiplicity_caveat(report: ComparisonReport) -> Optional[str]:
    """Note that many comparisons were made without correction.

    Args:
        report: The comparison report.

    Returns:
        The caveat, or ``None`` when too few comparisons were made to matter.
    """
    total = sum(len(item.overall) + len(item.fairness) for item in report.comparisons)
    if total < 10 or report.bootstrap_samples <= 0:
        return None
    return (
        f"{total} comparisons were computed and each interval is marginal: no correction for "
        "multiplicity was applied. At the stated level roughly one in twenty would be expected "
        "to exclude zero by chance, so an isolated significant result among many should be "
        "treated as a hypothesis rather than a finding."
    )


def _failure_caveat(result: CrossDatasetResult) -> Optional[str]:
    """Note corpora that could not be evaluated at all.

    Args:
        result: The completed evaluation.

    Returns:
        The caveat, or ``None``.
    """
    failed = [item for item in result.evaluations if not item.usable]
    if not failed:
        return None
    parts = [f"{item.name} ({item.failure_reason or 'unknown reason'})" for item in failed]
    return (
        f"{len(failed)} corpus/corpora could not be evaluated and are absent from every table "
        "above: " + "; ".join(parts) + ". The comparison therefore covers fewer populations "
        "than the protocol specifies."
    )


def summarise(
    result: CrossDatasetResult,
    report: ComparisonReport,
    *,
    scheme: str = "fitzpatrick_binned",
) -> ExperimentSummary:
    """Generate the experiment summary from the measured numbers.

    Args:
        result: The completed cross-dataset evaluation.
        report: The reference-versus-external comparisons.
        scheme: Grouping scheme the fairness statement is drawn from.

    Returns:
        The summary, with each finding accompanied by the facts it rests on.
    """
    summary = ExperimentSummary()
    usable = result.usable
    if not usable:
        summary.headline = "No corpus could be evaluated, so no baseline was established."
        return summary

    best = _best_dataset(usable)
    if best is not None:
        summary.findings.append(
            f"The model achieved its highest {_HEADLINE.replace('_', ' ')} on {best.name} "
            f"({best.metric(_HEADLINE):.4f} over {best.num_images:,} image(s))."
        )
        summary.facts["best_dataset"] = best.name
        summary.facts["best_value"] = best.metric(_HEADLINE)

    degradation, facts = _degradation_sentence(report)
    summary.findings.append(degradation)
    summary.facts.update(facts)

    worst = _worst_comparison(report)
    if worst is not None:
        delta = worst.overall[_HEADLINE]
        metric_name = _HEADLINE.replace("_", " ")
        if delta.delta < 0:
            # Only call it a degradation when the value actually fell. Naming
            # the minimum delta a "largest degradation" regardless of its sign
            # would report a decline on a corpus that improved.
            relative = (
                f", {delta.drop_percent:.1f}% relative"
                if _finite(delta.drop_percent or float("nan"))
                else ""
            )
            summary.findings.append(
                f"The largest degradation occurred on {worst.dataset}: {metric_name} fell from "
                f"{delta.matched_reference:.4f} to {delta.external:.4f} "
                f"({delta.delta:+.4f}{relative})."
            )
        else:
            summary.findings.append(
                f"No external corpus scored below the reference on {metric_name}. The smallest "
                f"margin was on {worst.dataset} ({delta.matched_reference:.4f} to "
                f"{delta.external:.4f}, {delta.delta:+.4f}). A baseline that does not degrade "
                "off-distribution is unusual and is more often a sign of a label-mapping or "
                "contamination problem than of genuine robustness."
            )
        summary.facts["largest_degradation"] = {
            "dataset": worst.dataset,
            "delta": delta.delta,
            "drop_percent": delta.drop_percent,
            "is_degradation": bool(delta.delta < 0),
        }

    fairness_statement, fairness_facts = _dark_group_finding(result, scheme)
    if fairness_statement:
        summary.findings.append(fairness_statement)
        summary.facts["fairness"] = fairness_facts

    summary.findings.append(
        "These results establish the baseline against which fairness-aware methods will be "
        "evaluated. No mitigation was applied and no hyperparameter was tuned for any corpus; "
        "a single checkpoint was scored on all of them under identical preprocessing."
    )

    for caveat in (
        _contamination_caveat(result),
        _label_space_caveat(report),
        _prevalence_caveat(result),
        _significance_caveat(report),
        _multiplicity_caveat(report),
        _low_support_caveat(result, scheme),
        _coverage_caveat(result),
        _failure_caveat(result),
    ):
        if caveat:
            summary.caveats.append(caveat)

    reference = result.reference
    summary.headline = (
        f"Cross-dataset baseline for {result.context.get('experiment', 'the experiment')}: one "
        f"checkpoint ({result.context.get('backbone', 'unknown backbone')}) scored on "
        f"{len(usable)} corpus/corpora"
        + (f", referenced against {reference.name}" if reference is not None else "")
        + "."
    )
    return summary
