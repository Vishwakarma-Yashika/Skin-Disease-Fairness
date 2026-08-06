# Colab runbook — producing the Milestone 6 baseline

This is the exact sequence that takes an empty Colab session to a populated
`results/baseline_cross_dataset/`. Every command below is run as-is; nothing in
the repository needs editing.

**What it produces.** A trained EfficientNet-B0 checkpoint, its fairness report,
and the cross-dataset baseline that Milestone 7 onwards is measured against.

**What it costs.** Roughly 40–60 min to download Fitzpatrick17k, 10 min to
prepare it, and 2–4 h to train 30 epochs on a T4. Budget one long session, or
use the resume step in §7 across several.

> **Read §2 and §5 before starting.** Two things routinely stop a first run: the
> output directory being ephemeral, and a single dead image URL aborting
> preparation. Both are avoidable and both are addressed below.

---

## 0. Prerequisites

| | |
|---|---|
| Runtime | **GPU** (Runtime → Change runtime type → T4 or better) |
| Drive | ~15 GB free — Fitzpatrick17k is ~11 GB decoded |
| Fitzpatrick17k | Public. Downloaded in §4. |
| DDI | Requires the Stanford AIMI data-use agreement. Optional — see §6. |
| PASSION, DermaCon-IN | Require registration. Optional — see §6. |

The cross-dataset command evaluates whatever corpora are present and records a
reason for each one that is absent, so **the baseline is worth producing with
Fitzpatrick17k alone.** Add the external corpora later and re-run §10 only; no
retraining is needed.

---

## 1. Confirm the GPU

```python
!nvidia-smi
import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

If `cuda.is_available()` is `False`, stop and change the runtime type. Training
on a Colab CPU is not viable for this model.

---

## 2. Clone and install

```python
!git clone <your-repo-url> /content/Skin_Disease_Fairness
%cd /content/Skin_Disease_Fairness
!pip install -q -r requirements.txt
!pip install -q -e .
```

Colab ships compatible `torch` and `numpy` builds and the pinned lower bounds are
chosen so pip does **not** reinstall `torch` — the CUDA build is preserved. If
pip does reinstall it, restart the runtime and re-run the check in §1.

---

## 3. Mount Drive and verify where paths resolve

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!python -m skin_fairness.cli.inspect_config \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml --show paths
```

`base.yaml` sets `mount_drive: true`, `use_drive_for_data: true` and
`use_drive_for_outputs: true`, so **data and run outputs resolve to
`/content/drive/MyDrive/Skin_Disease_Fairness/`**, not to the ephemeral clone.
Read the printed `data_root` and `output_root` and use them below — do not
assume them.

```python
DATA_ROOT = "/content/drive/MyDrive/Skin_Disease_Fairness/data"   # confirm against the output above
RESULTS   = "/content/drive/MyDrive/Skin_Disease_Fairness/results/baseline_cross_dataset"
```

> **`results/` is the one path that is _not_ Drive-aware.** The cross-dataset
> command defaults to a repository-relative `results/baseline_cross_dataset/`,
> because Milestone 6 specifies that location. On Colab that is inside the
> ephemeral clone and is lost when the session ends. Always pass
> `--output "$RESULTS"` as shown in §10.

---

## 4. Download Fitzpatrick17k

The project deliberately ships **no** downloader: the corpus is fetched once,
and a loader that silently re-fetches images would make a run's inputs depend on
network state rather than on the recorded provenance. This cell is part of the
runbook, not of the package.

```python
import csv, hashlib, os, pathlib, urllib.request, concurrent.futures as cf

ROOT = pathlib.Path(DATA_ROOT) / "fitzpatrick17k"
IMAGES = ROOT / "images"
IMAGES.mkdir(parents=True, exist_ok=True)

CSV_URL = ("https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/"
           "main/fitzpatrick17k.csv")
csv_path = ROOT / "fitzpatrick17k.csv"
if not csv_path.exists():
    urllib.request.urlretrieve(CSV_URL, csv_path)

with csv_path.open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
print(f"{len(rows):,} metadata rows")

def fetch(row):
    """Download one image, skipping any that already exists."""
    name, url = row["md5hash"], row.get("url") or ""
    target = IMAGES / f"{name}.jpg"
    if target.exists() and target.stat().st_size > 0:
        return None
    if not url:
        return name
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read()
        if not payload:
            return name
        target.write_bytes(payload)
        return None
    except Exception:
        return name

with cf.ThreadPoolExecutor(max_workers=16) as pool:
    failures = [name for name in pool.map(fetch, rows) if name]

present = len(list(IMAGES.glob("*.jpg")))
print(f"present: {present:,}   failed this pass: {len(failures):,}")
(ROOT / "download_failures.txt").write_text("\n".join(failures), encoding="utf-8")
```

**Re-run this cell.** It skips files already present, so a second pass picks up
transient failures. Expect a few hundred permanent failures: Fitzpatrick17k
links to external dermatology atlases and some URLs have rotted. That is normal
and is exactly what §5 accounts for.

---

## 5. Handle the missing images honestly

`data.validation.max_missing_image_fraction` defaults to **`0.0`** — a single
absent file aborts preparation. That default is right for a corpus you control
and wrong for one assembled from third-party URLs, so raise it deliberately and
record what you raised it to.

Compute the real fraction rather than guessing:

```python
missing = len(failures) / max(len(rows), 1)
print(f"missing fraction: {missing:.4f}")
```

Then allow slightly more than that, and **no more**:

```python
ALLOW_MISSING = round(missing + 0.01, 3)
```

Rows with no image are dropped and counted; the retention rate appears in the
dataset report and is the effective sample size of everything downstream. If
`missing` exceeds ~0.10, re-run §4 before continuing — losing a tenth of the
corpus will bias the skin-tone distribution in ways the report cannot correct.

---

## 6. Record provenance, and add external corpora (optional)

`configs/data/fitzpatrick17k.yaml` ships `version: null` and
`download_date: null`. Set them so `outputs/dataset_reports/version.json`
identifies *which copy* of the data every number describes. Pass them as
overrides rather than editing the file:

```python
import datetime
TODAY = datetime.date.today().isoformat()
PROVENANCE = [
    "-o", "data.dataset.version=2021-cvprw",
    "-o", f"data.dataset.download_date={TODAY}",
]
```

**External corpora.** Place them under `DATA_ROOT` following the layout in
`data/README.md`, then verify the column names — `configs/data/passion.yaml` and
`configs/data/dermacon_in.yaml` carry `(verify)` markers because their release
schemas vary. The loader fails at startup listing the columns actually present,
so a mismatch is caught immediately. Correcting it is a YAML edit, never a code
change.

If you have none of them, skip to §7 and drop `--external` from §8.

---

## 7. Prepare the data

```bash
!python -m skin_fairness.cli.prepare_data \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    -o data.validation.max_missing_image_fraction=$ALLOW_MISSING \
    -o data.dataset.version=2021-cvprw \
    -o data.dataset.download_date=$TODAY \
    --external --check-loaders
```

Drop `--external` if you have only Fitzpatrick17k. `--check-loaders` pulls one
batch through every loader, which catches an unreadable image now rather than in
epoch 3.

**Read three numbers in `outputs/dataset_reports/fitzpatrick17k/report.md`
before training:**

| Where | What it tells you |
|---|---|
| §0 | Provenance — which copy of the data this is |
| §1 | Retention rate — the real sample size |
| §5 | Empty and thin (class × skin-tone) cells — where metrics will be undefined |

And check `contamination.csv` for each external corpus. If it is non-empty,
those images also appear in training and the external result is not external
validation. The cross-dataset command exits `2` in that case.

---

## 8. Train

```bash
!python -m skin_fairness.cli.train \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    -o data.validation.max_missing_image_fraction=$ALLOW_MISSING
```

Nothing else is passed: the experiment already pins seed 42, 30 epochs,
EfficientNet-B0, AdamW, cosine schedule with warm-up, float16 AMP and the T4
recipe. **Milestone 7 must reuse this command with only the loss changed** — any
other difference makes the comparison meaningless.

Optional Weights & Biases:

```python
import os
os.environ["WANDB_API_KEY"] = "..."   # or run with -o wandb.enabled=false
```

### Resuming after a disconnect

Re-run the **identical** command. `resume_mode: auto` finds `last.ckpt` in the
previous run directory and restores the RNG state, so the run continues its
original trajectory rather than a similar one. Do not start a fresh run
directory — that would silently change the experiment.

---

## 9. Fairness evaluation (Milestone 5)

```bash
!python -m skin_fairness.cli.evaluate \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml
```

Reads the saved predictions; it never reloads the model. Writes
`<run>/fairness/` with per-group metrics at both granularities, disparity
metrics with bootstrap intervals, and figures.

---

## 10. Cross-dataset baseline (Milestone 6)

```bash
!python -m skin_fairness.cli.cross_dataset \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    -o data.validation.max_missing_image_fraction=$ALLOW_MISSING \
    --output "$RESULTS" \
    --bootstrap 1000
```

This is the deliverable. It loads the best checkpoint of the most recent run,
scores it on the Fitzpatrick17k **test split** and on every external corpus
under identical preprocessing, and writes:

```
results/baseline_cross_dataset/
├── cross_dataset_report.md          the report to read
├── experiment_summary.md            the automatic narrative
├── cross_dataset_results.json       every number, machine-readable
├── master_comparison.csv            one row per dataset
├── metric_deltas.csv                every drop, with CI and verdict
├── per_group_metrics.csv            one row per (dataset, scheme, group)
├── class_support.csv                class prevalence per corpus
├── dataset_coverage.csv             what was scored and what qualifies it
├── predictions/predictions_<name>.csv
└── figures/  7 PNGs + cross_dataset_figures.pdf
```

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Completed |
| `1` | Nothing could be evaluated — read the error |
| `2` | Completed, **but an external corpus shares images with training.** The numbers exist and are not external validation. Resolve the overlap before quoting them. |

To evaluate a specific checkpoint or a single corpus:

```bash
!python -m skin_fairness.cli.cross_dataset \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    --checkpoint /path/to/best.ckpt --dataset ddi --output "$RESULTS"
```

---

## 10b. Mitigation arms (Milestone 7)

Run these **only after** the baseline above has completed and its cross-dataset
report exists. Every arm reuses the same experiment file, the same seed and the
same splits; the only difference is the objective. Any other change makes the
comparison measure the recipe rather than the mitigation.

```bash
for ARM in reweight group_dro; do
  python -m skin_fairness.cli.train \
      configs/experiment/baseline_efficientnet_b0_three_class.yaml \
      -o fairness.mitigation.method=$ARM \
      -o data.validation.max_missing_image_fraction=$ALLOW_MISSING \
      --run-name "arm_$ARM"
done
```

`resample` additionally needs the sampler that performs the balancing — the
run refuses to start without it, on purpose:

```bash
!python -m skin_fairness.cli.train \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    -o fairness.mitigation.method=resample \
    -o data.sampler.name=class_group_balanced \
    -o data.validation.max_missing_image_fraction=$ALLOW_MISSING \
    --run-name arm_resample
```

`fair_mixup` needs a second-order gradient, which float16 loss scaling computes
incorrectly — so it **refuses to run under the T4 recipe's default AMP**. On a
T4 turn AMP off (roughly 2× slower); on an A100 use bfloat16 instead, which
needs no gradient scaler:

```bash
# T4
!python -m skin_fairness.cli.train \
    configs/experiment/baseline_efficientnet_b0_three_class.yaml \
    -o fairness.mitigation.method=fair_mixup \
    -o training.amp.enabled=false \
    -o data.validation.max_missing_image_fraction=$ALLOW_MISSING \
    --run-name arm_fair_mixup

# A100
#   -o training.amp.dtype=bfloat16   instead of disabling AMP
```

Then evaluate each arm exactly as the baseline was evaluated — same two
commands, pointed at the arm's run directory:

```bash
!python -m skin_fairness.cli.evaluate <config> --run-name arm_group_dro
!python -m skin_fairness.cli.cross_dataset <config> \
    --checkpoint /path/to/arm_group_dro/checkpoints/best.ckpt \
    --output "$RESULTS/arm_group_dro"
```

**What to look at, and in what order.** Read the *external* disparity before the
in-distribution one. An arm that reduces the Fitzpatrick17k accuracy gap while
leaving the DDI gap untouched has not made the model fairer; it has fitted the
disparity of one corpus. That comparison is the study's actual finding, and it
is the reason every arm must be scored on every corpus rather than only on the
test split.

**Report trade-off curves, not points.** Disparity can always be reduced by
degrading the majority group. Sweep the knob that controls each method's
strength — `reweight_temperature`, `group_dro_step_size`, `fair_mixup_lambda` —
and plot worst-group accuracy against overall accuracy. A single operating point
per method is not a result.

---

## 11. Confirm the artefacts survived the session

```python
import pathlib
for path in sorted(pathlib.Path(RESULTS).rglob("*")):
    if path.is_file():
        print(f"{path.stat().st_size:>10,}  {path.relative_to(RESULTS)}")
```

If this prints nothing, `--output` did not point at Drive — see §3.

---

## 12. What to read first

1. `experiment_summary.md` — the generated narrative. It is conditional on the
   measured numbers: if performance did not fall on every external corpus it
   says so, and says that a baseline which does not degrade off-distribution is
   more often a label-mapping or contamination problem than genuine robustness.
2. `cross_dataset_report.md` §0 — what qualifies every number below it.
3. `master_comparison.csv` — the headline table.

Treat a drop whose confidence interval includes zero as **not established**. The
report labels these explicitly and draws them as hollow bars in
`figures/accuracy_drop.png`.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `max_missing_image_fraction` fatal error | §5 — compute the real fraction and allow it explicitly |
| `no run directory found for experiment ...` | Training never completed. Check `outputs/` under the resolved `output_root`. |
| `the training corpus has an empty test split` | The retention rate collapsed. Re-read the §7 report; too many images failed to download. |
| Preparation fails naming missing columns | An external corpus's `(verify)` columns — fix the YAML, not the data |
| `results/` empty after the session | `--output` pointed at the ephemeral clone — §3 |
| Exit code `2` | Contamination. Read `dataset_coverage.csv` and the report's caveats. |
