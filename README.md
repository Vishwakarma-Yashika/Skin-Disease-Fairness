# Fairness in Deep Learning-Based Skin Disease Classification Across Diverse Skin Tones

Reproducible research pipeline for training dermatological image classifiers and
auditing their performance disparities across Fitzpatrick skin tones.

| | |
|---|---|
| **Primary training dataset** | Fitzpatrick17k |
| **External evaluation** | DDI, PASSION, DermaCon-IN |
| **Sensitive attribute** | Fitzpatrick skin type — 6 groups (I–VI) or 3 bins (light I–II / medium III–IV / dark V–VI, **default**) |
| **Primary task** | 3-class: benign / malignant / non-neoplastic |
| **Secondary task** | 9-class diagnostic partitions |
| **Stack** | Python 3.10+ · PyTorch · timm · Albumentations · Weights & Biases |

---

## Milestone status

| # | Milestone | Status |
|---|---|---|
| **1** | **Project foundation** — configuration system, reproducibility, paths, logging, device handling, W&B facade | ✅ **Complete** |
| **2** | **Data layer** — registry, metadata validation, class mapping, splitting, duplicate + contamination detection, transforms, Dataset/DataLoader, statistics, reports, figures | ✅ **Complete, reviewed** |
| **3** | **Baseline model & training system** — timm backbones, losses, optimizer, scheduler, AMP, checkpoint/resume, metrics, W&B | ✅ **Complete** |
| 4 | (folded into Milestone 3) | — |
| **5** | **Fairness evaluation framework** — per-group metrics at both skin-tone granularities, disparity metrics incl. ABROCA, bootstrap intervals, figures, CSV/JSON/Markdown/PNG export, W&B logging | ✅ **Complete** |
| **6** | **Cross-dataset evaluation** — one checkpoint on every corpus, label-space-matched generalisation deltas with bootstrap intervals, master table, 7 figures, automatic summary | ✅ **Code complete, reviewed** — `results/` awaits data, see below |
| **7** | **Bias mitigation methods** — strategy interface, registry, and the five objective-level methods: `none`, `reweight`, `resample`, `group_dro`, `fair_mixup` | 🟨 **Five of seven done** — `adversarial` and `domain_independent` outstanding |
| 8 | Post-hoc calibration | Not started |
| 9 | Reproduction, reporting, notebooks | Not started |

**755 tests pass.** `black`, `isort`, `flake8` (with docstring and complexity
checks) and `mypy` (`disallow_untyped_defs`, `strict_equality`) are all clean
across 81 source files.

> **No result in this repository has been produced from real data yet.** The
> corpora are not redistributable and must be obtained separately, so
> `results/baseline_cross_dataset/` does not exist until you run the pipeline.
> [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md) is the verified end-to-end
> sequence that produces it on a GPU Colab session. Every number in this
> repository's test suite comes from synthetic corpora built by the fixtures.

Milestone 2 has been through an adversarial code review; the defects it found —
including unseeded augmentation, a validator that passed images the loader could
not read, and undetected train/external image overlap — are fixed and guarded by
regression tests in `tests/data/test_review_regressions.py`.

---

## Installation

### Local

```bash
git clone <your-repo-url> Skin_Disease_Fairness
cd Skin_Disease_Fairness

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

pip install -e ".[dev]"
pre-commit install
```

### Google Colab

```python
!git clone <your-repo-url> /content/Skin_Disease_Fairness
%cd /content/Skin_Disease_Fairness
!pip install -q -r requirements.txt
!pip install -q -e .
```

Colab already ships compatible `torch` and `numpy` builds, and the pinned lower
bounds in `requirements.txt` are chosen so that pip does **not** reinstall
`torch` — the CUDA build is preserved.

---

## Quick start

Nothing needs to be downloaded to inspect a configuration:

```bash
# Derived quantities: class and group vocabularies, effective batch size, ...
python -m skin_fairness.cli.inspect_config \
    configs/experiment/baseline_resnet50_three_class.yaml --show summary

# Everything: summary, full YAML, resolved paths, environment
python -m skin_fairness.cli.inspect_config \
    configs/experiment/baseline_resnet50_three_class.yaml --show all

# Override anything from the command line
python -m skin_fairness.cli.inspect_config \
    configs/experiment/baseline_resnet50_three_class.yaml \
    -o data.sensitive_attribute.granularity=six \
    -o fairness.mitigation.method=group_dro \
    -o training.epochs=5
```

From Python:

```python
from skin_fairness import load_config

config = load_config("configs/experiment/baseline_resnet50_three_class.yaml")

config.num_classes            # 3
config.class_names            # ('benign', 'malignant', 'non-neoplastic')
config.num_groups             # 3
config.group_names            # ('light', 'medium', 'dark')
config.positive_class_indices # (1,)
config.effective_batch_size   # 64
```

---

## Data layer

### Preparing datasets

Run this once per download. It harmonises the metadata, detects near-duplicates,
runs every data-quality check, computes the split, and writes reports and
figures — all before any GPU time is committed.

```bash
# Primary corpus only
python -m skin_fairness.cli.prepare_data \
    configs/experiment/baseline_resnet50_three_class.yaml

# Primary + DDI, PASSION, DermaCon-IN, and pull one batch from every loader
python -m skin_fairness.cli.prepare_data \
    configs/experiment/baseline_resnet50_three_class.yaml \
    --external --check-loaders

# Thorough one-off check of a fresh download (decodes every image)
python -m skin_fairness.cli.prepare_data \
    configs/experiment/baseline_resnet50_three_class.yaml \
    -o data.validation.verify_images_decodable=true
```

Reports land in `outputs/dataset_reports/<dataset>/` as CSV, JSON, Markdown and
publication-quality PNGs.

### Using it from Python

```python
from skin_fairness import load_config
from skin_fairness.data import SkinDataModule
from skin_fairness.enums import SplitName

config = load_config("configs/experiment/baseline_resnet50_three_class.yaml")
module = SkinDataModule(config)
module.prepare()

for batch in module.dataloader(SplitName.TRAIN):
    batch.images     # (B, 3, H, W) normalised float
    batch.labels     # (B,) diagnosis targets
    batch.groups     # (B,) skin-tone group — travels with every batch
    batch.skin_tones # (B,) raw Fitzpatrick type
    batch.indices    # (B,) row positions, to join predictions back to metadata
```

### Adding a dataset

One class plus one YAML file. No other code changes:

```python
from skin_fairness.data.registry import register_source
from skin_fairness.data.sources.base import TabularDatasetSource

@register_source("my_corpus")
class MyCorpusSource(TabularDatasetSource):
    """Loader for My Corpus."""
```

Column names, the diagnosis mapping, the skin-tone column and the image layout
all come from `configs/data/my_corpus.yaml`.

### What the data layer guarantees

- **Fatal problems stop the run.** A duplicated image identifier, a blank
  diagnosis, an under-supported class or group aborts before training. Which
  findings are fatal is configurable under `data.validation`.
- **Nothing is dropped without being counted.** Unmappable diagnoses and
  unusable skin tones are reported with counts and examples, then removed. The
  retention rate appears in every report, because it — not the headline dataset
  size — is the effective sample size of the fairness analysis.
- **Validation proves a property about training.** The validator and the
  `Dataset` share one decoder, so "passed validation" means "will load in an
  epoch", not "its header parses".
- **Splits are exactly reproducible.** Allocation is largest-remainder within
  each (class × skin-tone) stratum, depends only on the seed, and is serialised
  to disk keyed by image identifier so it can be replayed verbatim.
- **Splits are re-validated after they are made.** Adequate support overall does
  not imply adequate support per split; a cell with 40 samples can leave two in
  test. Per-split occupancy is checked separately and thin evaluation cells are
  reported with their sample size.
- **Near-duplicates are removed by default** on the primary corpus. They matter
  here beyond the usual leakage argument: duplication is not uniform across skin
  tones, so leaving them in distorts the measured disparity itself.
- **Cross-corpus contamination is detected.** Fitzpatrick17k is built from public
  atlases, so an image may reappear in DDI, PASSION or DermaCon-IN. Overlap is
  found by fingerprint and *reported, never silently removed* — deleting it
  changes what the external metric measures, which is a disclosure decision.
- **Augmentation is reproducible.** Albumentations 2.x does not draw from
  `random`/`numpy.random`, so pipelines are seeded explicitly and reseeded per
  worker from the DataLoader generator: same seed → same images, different
  workers → different streams, and the stream still advances each epoch.
- **Skin tone is first-class.** It flows through the dataset, collate function,
  sampler and batch, so a group-conditional loss cannot desynchronise from the
  batch it describes.
- **Every corpus is identified by content.** Name, version, download date,
  image count and SHA256 checksums of both the images and the metadata are
  recorded in `outputs/dataset_reports/version.json`, and re-checked on every
  later run.

### Dataset provenance

Every prepared corpus is recorded in a single manifest at
`outputs/dataset_reports/version.json`, and the same record is embedded in that
dataset's `report.md`, `report.json` and `provenance.csv`.

| Field | Source |
|---|---|
| `dataset` | registry name |
| `version` | `data.dataset.version`, else `auto-<metadata digest>` |
| `download_date` | `data.dataset.download_date`, else the metadata file's mtime |
| `sha256` | order-independent digest over the image corpus |
| `image_count` | image files actually present |
| `metadata_sha256` | digest of the metadata file |

```yaml
data:
  dataset:
    version: "2021-cvprw"        # set this before publishing
    download_date: "2026-03-14"
  provenance:
    checksum_mode: full          # full | fast | none
    fail_on_mismatch: false      # true when reproducing published results
```

Two properties make this a reproducibility guarantee rather than documentation:

- **The dataset digest is order-independent.** Per-file digests are paired with
  paths relative to the dataset root and combined in sorted order, so the same
  corpus yields the same checksum on Colab and locally regardless of metadata
  row order. Editing a single image changes it.
- **The manifest is checked, not just written.** On a later run the observed
  provenance is compared against the recorded entry and any drift is reported —
  in the log, in `report.md`, and as `provenance_drift` in `report.json`. Set
  `fail_on_mismatch: true` to make it abort.

Why this matters here specifically: Fitzpatrick17k is distributed as a list of
URLs, some of which have rotted. Two downloads a year apart are measurably
different corpora, and the URLs that rot are **not** evenly distributed across
skin tones — so an unrecorded dataset version silently changes the disparity
being measured.

If no version is declared a content-derived one is recorded instead. That is
reproducible but identifies *this copy*, not a published release, so the record
is flagged and the report says so.

## Training

```bash
# Train the Milestone 3 baseline
python -m skin_fairness.cli.train \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml

# Resume after a Colab disconnect — the same command.
# resume_mode: auto reuses the run directory and restores the RNG state,
# so the run continues its original trajectory rather than a similar one.

# Swap the backbone: a YAML change, no Python edit
python -m skin_fairness.cli.train \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    -o model.backbone=convnext_tiny
```

### Module layout

The modules the milestone asked for, placed in the packages the architecture
already defines:

| Requested | Location |
|---|---|
| `model.py` | `models/model.py` |
| `losses.py` | `training/losses.py` |
| `optimizer.py` | `training/optimizer.py` |
| `scheduler.py` | `training/scheduler.py` |
| `trainer.py` | `training/trainer.py` |
| `metrics.py` | `evaluation/metrics.py` |
| `train.py` | `cli/train.py` |

### What a run produces

```
outputs/<project>/<run_name>/
├── config.yaml / environment.json    exactly what ran, and on what
├── checkpoints/   best.ckpt, last.ckpt, top-k
├── logs/          run.log
├── reports/       metrics.csv, metrics_per_class.csv, confusion_matrix_*.csv,
│                  training_history.csv, training_summary.json
├── predictions/   per-sample predictions, with the skin-tone group
├── fairness/      the Milestone 5 report — see "Fairness evaluation" below
└── figures/       training_curves, learning_rate, confusion_matrix_*,
                   per_class_metrics_*
```

### Adding a backbone

Set `model.backbone` to any name `timm` knows. Every backbone is built as a
feature extractor and given this project's own head, so the trainer sees one
interface regardless of architecture — `efficientnet_b0`, `resnet50`,
`efficientnet_b3`, `convnext_tiny`, `vit_base_patch16_224` and
`swin_tiny_patch4_window7_224` are all covered by the test suite.

`SkinDiseaseClassifier.forward_features` exposes the shared representation. That
is the attachment point for the Milestone 6 adversary and per-group heads, so
those need no change to the model or the trainer.

### Reviewing a prepared corpus

Read these three numbers before trusting any result built on it:

| Where | What it tells you |
|---|---|
| `report.md` §0 | Provenance — *which copy* of the data every other number describes |
| `report.md` §1 | Retention rate — the *real* sample size of the study |
| `report.md` §5 | Empty and thin (class × skin-tone) cells — where metrics are undefined or unstable |
| `contamination.csv` | External images that also appear in training — if non-empty, the external claim is compromised |

---

## Fairness evaluation

Fairness is measured from the predictions a run already wrote — never by
retraining. `predictions_*.csv` records the target, the prediction, the class
probabilities and the **raw Fitzpatrick type** of every sample, which is
everything a group-conditional analysis needs.

```bash
# Evaluate the most recent run of an experiment (val and test)
python -m skin_fairness.cli.evaluate \
  configs/experiment/baseline_efficientnet_b0_three_class.yaml

# A specific run, test split only
python -m skin_fairness.cli.evaluate configs/experiment/baseline_efficientnet_b0_three_class.yaml \
  --run outputs/skin-disease-fairness/my-run --split test

# A predictions file directly, with a different positive class
python -m skin_fairness.cli.evaluate configs/experiment/baseline_efficientnet_b0_three_class.yaml \
  --predictions path/to/predictions_test.csv \
  -o fairness.positive_classes=[malignant] -o fairness.bootstrap_samples=2000
```

Because the analysis is decoupled from training, adding a metric, changing the
positive class or re-cutting the groups costs seconds rather than GPU hours —
and the numbers stay comparable across attempts.

### Both skin-tone granularities, every time

Every report covers **both** views, computed from the same predictions:

| Scheme key | Groups |
|---|---|
| `fitzpatrick_six` | Fitzpatrick I, II, III, IV, V, VI |
| `fitzpatrick_binned` | Light (I–II), Medium (III–IV), Dark (V–VI) |

Reporting only one invites a conclusion the data does not support: the six-way
view exposes where a bin hides a within-bin disparity, and the binned view keeps
group sizes large enough for the estimates to mean anything. Samples whose
Fitzpatrick type is unknown are **excluded and counted** — never folded into a
real group, and never quietly dropped.

### What is measured

Per group: accuracy, precision, recall, macro F1, ROC-AUC, balanced accuracy,
**MCC**, plus TPR, FPR, selection rate, PPV, expected calibration error and mean
confidence.

Across groups (all configurable via `fairness.metrics`):

| Metric | Reads as |
|---|---|
| `accuracy_gap` | Largest minus smallest per-group accuracy |
| `worst_group_accuracy` | The level of the worst-served group (higher is better) |
| `equal_opportunity_difference` | Gap in sensitivity to the positive class |
| `equalized_odds_difference` | The larger of the TPR and FPR gaps |
| `demographic_parity_difference` | Gap in how often the positive class is predicted |
| `abroca` | Area between a reference group's ROC curve and each other group's |
| `tpr_gap`, `fpr_gap`, `auc_gap`, `f1_gap`, `mcc_gap` | Per-quantity max−min gaps |
| `calibration_gap` | Gap in expected calibration error |
| `predictive_parity_difference` | Gap in precision on the positive class |

**ABROCA earns its place next to `auc_gap`.** Two groups can have *identical*
AUC while their ROC curves cross — the model ranks one group well at high
sensitivity and the other well at high specificity. The AUC gap is then exactly
zero and reports no disparity; ABROCA is large and reports the real one. Since a
deployed classifier runs at *one* threshold, that disagreement is what matters
clinically. `tests/fairness/test_groups_and_abroca.py` constructs exactly this
case.

Multi-class tasks are reduced to a binary question through
`fairness.positive_classes` (default `[malignant]`): the score is the total
probability mass on that set and the label is membership in it. TPR, FPR,
selection rate, PPV and ABROCA all share that one reduction, so every rate in
the report answers the same question.

### Why every disparity carries an interval

An accuracy gap of 0.04 means one thing when the dark-skin group holds 900
images and something else entirely when it holds 30. Reported bare, the two are
indistinguishable.

Every metric therefore gets a percentile bootstrap interval, resampled **within
each group with the group sizes held fixed** — resampling the split as a whole
would let a small group's size fluctuate between replicates, mixing uncertainty
about the metric with uncertainty about the composition of the corpus. The
interval widens exactly where a group is thin, and a gap whose interval spans
zero is reported as *not distinguishable from parity* rather than as a finding.

Set `fairness.bootstrap_samples: 0` to skip interval estimation.

A rate over an empty denominator is reported as **undefined**, never as zero —
a group with no positive cases has no TPR, and calling it `0.0` would
manufacture a maximal disparity out of missing data.

### What an evaluation produces

```
<run>/fairness/
├── fairness_<split>.md                       the report to read
├── fairness_<split>.json                     every number, machine-readable
├── fairness_metrics_<split>.csv              one row per (scheme, metric) + CI
├── fairness_group_metrics_<split>.csv        one row per (scheme, group)
├── fairness_per_group_values_<split>.csv     the values behind each gap
└── figures/
    ├── group_metrics_<scheme>_<split>.png    standard metrics per group
    ├── disparities_<scheme>_<split>.png      gaps with CIs; hollow = spans zero
    ├── roc_<scheme>_<split>.png              per-group ROC, ABROCA area shaded
    ├── rates_<scheme>_<split>.png            TPR / FPR / selection rate
    └── calibration_<scheme>_<split>.png      reliability curve per group
```

Everything also goes to W&B as flat scalars under `fairness/<split>/<scheme>/…`
when `wandb.enabled` is true. Non-finite values are omitted rather than logged
as zero.

The Markdown report opens with what *qualifies* the numbers — the effective
sample size, which groups fall below the reliability threshold, and which
disparities survive their confidence interval — because a table of gaps without
those three facts is easy to over-read.

### Adding a fairness metric

One decorated function. Nothing in the evaluator, the reports, the figures or
the W&B logging changes:

```python
from skin_fairness.fairness import FairnessValue, GroupContext, register_metric

@register_metric("recall_gap_over_65", description="Recall gap on older patients.")
def _recall_gap_over_65(context: GroupContext) -> FairnessValue:
    values = context.finite("macro_recall")
    return FairnessValue(
        metric="recall_gap_over_65",
        value=max(values.values()) - min(values.values()),
        per_group=values,
        worst_group=min(values, key=lambda name: values[name]),
    )
```

`GroupContext` carries the per-group statistics *and* the raw arrays, so a
metric can work from either. Add the name to `FairnessMetric` in `enums.py` to
make it nameable from YAML — the config layer validates against that enum, so a
typo in `fairness.metrics` fails at load time rather than mid-analysis. A test
asserts the enum and the registry stay in exact correspondence.

### Module layout

| File | Responsibility |
|---|---|
| `fairness/groups.py` | The two grouping schemes; unknown-tone exclusion |
| `fairness/metrics.py` | Per-group statistics and every registered metric |
| `fairness/registry.py` | The extension point: register / compute / describe |
| `fairness/abroca.py` | ROC interpolation onto a shared grid; the area between |
| `fairness/evaluator.py` | Orchestration, bootstrap intervals, the report object |
| `fairness/reports.py` | CSV, JSON and Markdown export |
| `fairness/plots.py` | The five figures, per scheme |
| `cli/evaluate.py` | The command |

---

## Cross-dataset evaluation

The Milestone 6 baseline. **One** checkpoint is scored on the training corpus's
held-out test split and on every external corpus under identical preprocessing —
no retraining, no fine-tuning, no per-corpus threshold tuning.

```bash
# Score the best checkpoint of the most recent run on every configured corpus
python -m skin_fairness.cli.cross_dataset   configs/experiment/baseline_efficientnet_b0_three_class.yaml

# A specific checkpoint, one corpus, into a chosen directory
python -m skin_fairness.cli.cross_dataset configs/experiment/baseline_efficientnet_b0_three_class.yaml   --checkpoint outputs/.../checkpoints/best.ckpt --dataset ddi   --output results/baseline_cross_dataset --bootstrap 1000
```

Exit code `2` means the evaluation completed **but** an external corpus shares
images with the training set — the results exist and must not be reported as
external validation.

### The three things that make the comparison honest

**Label spaces are matched before anything is subtracted.** DDI holds no
`non-neoplastic` samples; PASSION is almost entirely that one class. A
three-class model scored on a two-class corpus is solving an easier problem, so
subtracting its accuracy from the three-class reference measures the *corpora*,
not the model. Every drop is therefore computed against the reference
**restricted to exactly the classes the external corpus covers**, with the
number of excluded reference rows stated. The unrestricted values are kept in
the exported tables.

**Every drop carries an interval.** DDI is 656 images; a four-point difference
there may be noise. Both sides are bootstrapped independently and the difference
is reported with a percentile interval. A drop whose interval spans zero is
labelled *not distinguishable from zero* and drawn as a hollow bar.

**A corpus only reports what its annotation supports.** DDI records the bands
12 / 34 / 56, and the loader maps each onto its band's lowest type so one
grouping path serves every corpus. A six-way table built on that would print
"Fitzpatrick I" for a row known only to be I *or* II — so the six-way view is
suppressed for DDI and the reason is printed in the report. Loaders declare this
via `tone_resolution`.

### What it produces

```
results/baseline_cross_dataset/
├── cross_dataset_report.md          the report to read
├── experiment_summary.md            the automatic narrative
├── cross_dataset_results.json       every number, machine-readable
├── master_comparison.csv            one row per dataset — the headline table
├── metric_deltas.csv                every drop, with CI and verdict
├── per_group_metrics.csv            one row per (dataset, scheme, group)
├── class_support.csv                class prevalence per corpus
├── dataset_coverage.csv             what was scored, and what qualifies it
├── predictions/predictions_<name>.csv
└── figures/
    ├── overall_comparison.png       standard metrics, all datasets
    ├── per_group_accuracy_*.png     per skin-tone group
    ├── worst_group_comparison_*.png overall vs worst-group, with the shortfall
    ├── metric_heatmap_*.png         datasets × metrics
    ├── radar_profile.png            metric profile per dataset
    ├── fairness_comparison_*.png    disparity metrics per dataset
    ├── accuracy_drop.png            degradation with intervals
    └── cross_dataset_figures.pdf    every figure, one multi-page PDF
```

Everything is logged to W&B as scalars, a table, images and a versioned
artifact.

### The automatic summary is conditional on the data

It is generated from the measured numbers, never templated. If performance did
not fall on every external corpus it says so — and says that a baseline which
does not degrade off-distribution is more often a label-mapping or contamination
problem than genuine robustness. If the darker groups were not the worst served,
it reports which group was, and states that this is not evidence of fairness.
Caveats for contamination, label-space mismatch, prevalence differences, absent
intervals, multiplicity, thin groups, suppressed groupings and failed corpora
are emitted only when they apply.

### Evaluating a mitigation method

Nothing in this pipeline is specific to the baseline. A method that produces a
checkpoint is evaluated by the same command. Checkpoints carrying an auxiliary
head — an adversary, a per-group head — load with the extra parameters reported
and ignored rather than causing a failure, and EMA weights are preferred when
present because they are the ones the run's own metrics describe.

---

## Bias mitigation

Selected by `fairness.mitigation.method`; each preset in `configs/fairness/`
sets the method and its hyper-parameters, so switching arms is a `-o` override.

```bash
python -m skin_fairness.cli.train configs/experiment/baseline_resnet50_three_class.yaml \
    -o fairness.mitigation.method=group_dro
```

| Method | What it changes | Notes |
|---|---|---|
| `none` | nothing — the control arm | A literal pass-through. Every mitigated arm is measured against it, so it must stay one |
| `reweight` | scales each sample's loss by the inverse frequency of its (class, group) cell | Weights are fitted once from the whole training split and normalised to mean 1.0, so the effective learning rate is unchanged |
| `resample` | draws balanced batches instead of weighting the loss | Refuses to run unless `data.sampler.name` actually balances — otherwise the arm would be an unmitigated baseline wearing a mitigation label |
| `group_dro` | minimises the worst group's loss (Sagawa et al., ICLR 2020) | Group weights evolve during training and are **checkpointed**; resuming from uniform would silently restart the robust objective |
| `fair_mixup` | penalises output variation along cross-group interpolation paths (Chuang & Mroueh, ICLR 2021) | Needs a second-order gradient, so it refuses float16 loss scaling rather than computing a quietly wrong penalty. Use `bfloat16` or disable AMP |

`adversarial` and `domain_independent` change the model's architecture rather
than only its objective and are not yet implemented. `build_mitigator` **refuses
to run them** rather than silently training an unmitigated model under their
name — the one failure mode that would corrupt the study's central comparison
without leaving a trace.

Each method reports its own diagnostics into the per-epoch history and to W&B —
`mitigation/worst_group_loss` and a per-group weight under Group-DRO, the
penalty magnitude and pair count under Fair Mixup — so an accuracy/disparity
trade-off is legible while the run is still in progress rather than only
afterwards.

### Adding a method

Write one class and decorate it; nothing else changes.

```python
@register_mitigator
class MyMitigator(Mitigator):
    method = MitigationMethod.MY_METHOD

    def compute(self, *, model, criterion, batch, epoch) -> MitigationOutput:
        logits = model(batch.images)
        per_sample = elementwise_loss(criterion, logits, batch.labels)
        return MitigationOutput(loss=per_sample.mean(), logits=logits)
```

Override `prepare` when the method depends on the training distribution (it is
called once, with the whole split — never a batch), and `state_dict` /
`load_state_dict` when it carries state that must survive a resume.

---

## Configuration system

Every experiment is described **completely** by one YAML file. Nothing that
affects a result lives outside it.

### Composition

A config declares a `defaults:` list; later entries override earlier ones, and
the file's own body overrides everything it inherits.

```yaml
defaults:
  - base                    # merged at the root
  - data: fitzpatrick17k    # merged under the `data` key
  - model: resnet50         # merged under the `model` key
  - fairness: baseline      # merged under the `fairness` key
  - recipe/colab_t4         # merged at the root (adjusts several sections)

name: baseline_resnet50_three_class
seed: 42
```

Also supported: `_self_` to position the body earlier in the merge order, and
`{group: null}` to drop an inherited group.

### Configuration groups

| Directory | Merged under | Contents |
|---|---|---|
| `configs/base.yaml` | root | Project-wide defaults |
| `configs/data/` | `data` | `fitzpatrick17k`, `ddi`, `passion`, `dermacon_in` |
| `configs/model/` | `model` | `resnet50`, `efficientnet_b3`, `convnext_tiny`, `vit_base_patch16_224`, `swin_tiny_patch4_window7_224` |
| `configs/fairness/` | `fairness` | `baseline`, `reweight`, `resample`, `group_dro`, `adversarial`, `domain_independent`, `fair_mixup` |
| `configs/recipe/` | root | `colab_t4`, `colab_a100`, `transformer_finetune`, `quick_debug` |
| `configs/experiment/` | — | Runnable experiments |

### Interpolation

```yaml
project: skin-disease-fairness
wandb:
  project: ${project}                       # another key
  entity:  ${env:WANDB_ENTITY,my_team}      # env var with a fallback
  notes:   "started ${now:%Y-%m-%d}"        # timestamp
```

### Validation

Configurations are **frozen dataclasses**, and construction is strict:

- Unknown keys are rejected with a "did you mean" suggestion — `batchsize` fails
  immediately rather than silently leaving the default in place.
- Types are coerced narrowly. `backbone: 50` is an error, not `"50"`.
- Enum values are validated and normalised (`COSINE`, `cosine`, `Cosine` all work).
- Cross-section invariants are enforced, for example:
  - `model.num_classes` cannot contradict `data.label.scheme`;
  - `deterministic: true` and `cudnn_benchmark: true` cannot coexist;
  - skin-tone bins must be disjoint and cover Fitzpatrick I–VI;
  - `fairness.mitigation.method: reweight` cannot be combined with a
    group-balanced sampler (that would correct the same imbalance twice);
  - a calibrator cannot be fitted on the test split;
  - early-stopping patience cannot exceed the training horizon;
  - `data.dataset.download_date` must be a valid ISO date.

Every error names the offending key by its full dotted path.

---

## Design decisions worth knowing

**The number of classes is derived, never configured.** `data.label.scheme`
determines the head width. Switching between the 3-class and 9-class task is a
one-line YAML change and cannot desynchronise the model from the data.

**The sensitive attribute is first-class.** Skin-tone grouping flows through the
config, and in later milestones through the dataset, collate function, sampler,
loss and metric aggregator. It is never attached only at evaluation time — the
most common flaw in fairness reproductions.

**Checkpoint selection and fairness reporting are deliberately separate.**
`training.checkpoint.monitor` is a performance metric; `fairness.primary_metric`
is a fairness criterion. Keeping them distinct stops model selection from
quietly optimising the number being reported.

**`positive_classes` must be named.** A multi-class task has no intrinsic
positive class, and equal opportunity / equalised odds are undefined without
one. The 3-class task uses `[malignant]`; the 9-class task names the four
malignant partitions explicitly.

**Chromatic augmentation is flagged.** Hue and saturation jitter perturb skin
pigmentation itself — the attribute under study.
`data.augmentation.preserve_skin_tone: true` disables all chromatic transforms
for a clean ablation, and `config.data.augmentation.chromatic_enabled` reports
the current state so a paper can state it.

**Determinism is on by default.** Per-group metrics on the smallest skin-tone
bin come from a few hundred samples, where kernel non-determinism is large
enough to reverse a conclusion. The 5–15% throughput cost is the right trade.

**Resume is exact, not approximate.** Checkpoints carry the Python, NumPy and
Torch (CPU + CUDA) RNG states, so a run resumed after a Colab disconnect
continues the *same* stochastic trajectory. With `resume_mode: auto` and
`use_drive_for_outputs: true`, reconnecting and re-running the same command is
all that is required.

---

## Repository layout

```
Skin_Disease_Fairness/
├── configs/
│   ├── base.yaml
│   ├── data/          fitzpatrick17k, ddi, passion, dermacon_in
│   ├── model/         resnet50, efficientnet_b3, convnext_tiny, vit, swin
│   ├── fairness/      baseline + six mitigation presets
│   ├── recipe/        colab_t4, colab_a100, transformer_finetune, quick_debug
│   └── experiment/    runnable experiments
├── src/skin_fairness/
│   ├── config/        schema.py (typed, validated), loader.py (compose/override/interpolate)
│   ├── data/          registry, metadata, mapping, sources/, validation, imageio,
│   │                  hashing, duplicates, contamination, provenance, splitting,
│   │                  transforms, dataset, collate, samplers, loaders,
│   │                  statistics, reports, visualization, datamodule
│   ├── models/        model (timm backbones + head, EMA)
│   ├── training/      losses, optimizer, scheduler, checkpoint, trainer
│   ├── evaluation/    metrics, plots
│   ├── fairness/      groups, metrics, registry, abroca, evaluator, reports, plots
│   ├── crossdataset/  protocol, inference, evaluator, comparison, summary, reports, plots
│   ├── utils/         seed, paths, logging, device, plotting, wandb_logger
│   ├── cli/           inspect_config, prepare_data, train, evaluate, cross_dataset
│   ├── constants.py   class + skin-tone vocabularies, ITA boundaries
│   ├── enums.py       validated string enumerations
│   └── exceptions.py
├── tests/             713 tests
├── data/              datasets (git-ignored)
├── outputs/           run directories + dataset_reports/ (git-ignored)
└── pyproject.toml
```

### Dataset report layout

```
outputs/dataset_reports/
├── version.json                   provenance manifest for EVERY dataset
└── <dataset>/
    ├── report.md / report.json    narrative + machine-readable summary
    ├── provenance.csv             this dataset's provenance record
├── summary.csv                    headline statistics
├── class_distribution.csv         per class, with per-split counts
├── skin_tone_distribution.csv     per group, with per-split counts
├── class_by_skin_tone.csv         the joint grid
├── split_sizes.csv                split proportions
├── split_assignments.csv          per-image split, class and group
├── validation_issues.csv          every finding with severity and examples
├── duplicates.csv                 clusters, roles and annotation conflicts
├── contamination.csv              images shared with the training corpus (external sets only)
├── missing_values.csv             missing cells per source column
└── *.png                          distribution charts, joint heatmap, sample grids
```

### Run directory layout

```
outputs/<project>/<run_name>/
├── config.yaml        the fully resolved configuration that ran
├── environment.json   versions, hardware, git commit, dirty flag
├── checkpoints/       best.ckpt, last.ckpt, top-k
├── logs/              run.log
├── predictions/       per-sample predictions, targets, groups, probabilities
├── figures/           confusion matrices, reliability diagrams
└── reports/           fairness metric tables (JSON + CSV)
```

`config.yaml` is executable: pass it straight back to `load_config` to reproduce
the run.

---

## Datasets

Place datasets under `data/` (or under
`<drive_root>/Skin_Disease_Fairness/data/` on Colab). See
[data/README.md](data/README.md) for the expected layout of each corpus.

> **Note on PASSION and DermaCon-IN.** The metadata column names in
> `configs/data/passion.yaml` and `configs/data/dermacon_in.yaml` are marked
> `(verify)` and must be confirmed against the release archives you obtain
> before Milestone 2 runs against them. They are plain configuration values, so
> correcting them is a YAML edit with no code change, and the Milestone 2 loader
> fails at startup listing the columns actually present.

---

## Development

```bash
pytest                                   # run the test suite
pytest --cov=skin_fairness --cov-report=term-missing

black --target-version=py310 --line-length=100 src tests
isort --profile=black --line-length=100 src tests
flake8 src tests
mypy
```

`pre-commit install` wires all of the above into the commit hook.

---

## License

MIT. Dataset licences are separate and belong to their respective providers;
review each before use.
