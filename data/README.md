# Datasets

This directory holds the image corpora. **Nothing here is version-controlled**
except this file and `.gitkeep` — see the project `.gitignore`.

On Colab with `paths.use_drive_for_data: true` (the default), this directory
resolves to `<drive_root>/Skin_Disease_Fairness/data/` instead, so datasets are
downloaded once and reused across sessions.

Verify the resolved location before downloading anything:

```bash
python -m skin_fairness.cli.inspect_config \
    configs/experiment/baseline_resnet50_three_class.yaml --show paths
```

---

## Expected layout

```
data/
├── fitzpatrick17k/
│   ├── fitzpatrick17k.csv
│   └── images/<md5hash>.jpg
├── ddi/
│   ├── ddi_metadata.csv
│   └── images/<DDI_file>
├── passion/
│   ├── <metadata_file>
│   └── images/...
└── dermacon_in/
    ├── <metadata_file>
    └── images/...
```

Each dataset's exact expectations live in its configuration file under
`configs/data/`. Change the layout there rather than renaming files on disk.

---

## Fitzpatrick17k — primary training dataset

Groh et al., *Evaluating Deep Neural Networks Trained on Clinical Images in
Dermatology with the Fitzpatrick 17k Dataset*, CVPR Workshops 2021.

~16,577 clinical images with Fitzpatrick skin type annotations (1–6, or `-1`
when unassignable) and diagnoses at three granularities: 114 conditions,
9 partitions, and 3 partitions.

The public release distributes **URLs**, not images. The Milestone 2 data
preparation script downloads them into `images/` keyed by `md5hash`. Some URLs
have rotted since publication; the script records every failure so the effective
sample size is known rather than assumed.

**Two properties matter for this project:**

1. **The skin-tone distribution is heavily light-skewed.** Types V–VI are a
   small minority. This is the imbalance the study measures, so it must not be
   "fixed" by discarding data.
2. **There is no patient or lesion identifier.** Grouped splitting is therefore
   impossible, and `configs/data/fitzpatrick17k.yaml` sets
   `split.strategy: stratified`. Near-duplicate images of the same lesion can
   land in different splits, which inflates validation accuracy. The image-hash
   de-duplication pass in Milestone 2 is what bounds that leakage — it is not
   optional for this dataset.

---

## DDI — external evaluation

Daneshjou et al., *Disparities in dermatology AI performance on a diverse,
curated clinical image set*, Science Advances 2022.

656 **biopsy-proven** clinical images, deliberately balanced across skin tones.
Requires a data use agreement with Stanford AIMI. Never trained on.

Two harmonisations are applied by the loader, not by the config:

- `skin_tone` is already binned as `12` / `34` / `56`, matching light / medium /
  dark exactly. DDI can therefore only be evaluated at `granularity: binned`;
  requesting `six` is rejected rather than silently approximated.
- `malignant` is a boolean, so DDI yields only the `benign` and `malignant`
  classes and contributes **no** `non-neoplastic` samples. Its per-class metrics
  are a two-class subset of the three-class task, and the evaluation report says
  so rather than printing a misleading three-class accuracy.

---

## PASSION — external evaluation

Dermatological images from Sub-Saharan Africa, dominated by Fitzpatrick IV–VI.
Its value is that it **inverts** the Fitzpatrick17k skin-tone distribution: a
model whose apparent fairness comes from a light-skinned majority prior will
show it here.

Predominantly inflammatory conditions, so under the three-class task it
populates `non-neoplastic` almost exclusively — a targeted test of one class on
dark skin rather than a balanced benchmark.

> Column names in `configs/data/passion.yaml` are marked `(verify)` and must be
> confirmed against the release archive.

---

## DermaCon-IN — external evaluation

Clinical dermatology images from the Indian subcontinent, concentrated in
Fitzpatrick III–V. It fills the middle of the tone range that Fitzpatrick17k
(light-skewed) and PASSION (dark-skewed) both under-represent, so the three
external corpora together span the scale rather than sampling only its ends.

Ships a hierarchical diagnosis taxonomy; `label.label_column` should name the
level closest to the neoplastic / non-neoplastic distinction, and
`dataset.label_mapping` maps that vocabulary onto the three classes. Any
diagnosis left unmapped is dropped rather than guessed.

> Column names in `configs/data/dermacon_in.yaml` are marked `(verify)` and must
> be confirmed against the release archive.

---

## Recording which copy you have

Set the provenance fields in each dataset's YAML **before** producing any result
you intend to publish:

```yaml
data:
  dataset:
    version: "2021-cvprw"        # the release identifier or DOI
    download_date: "2026-03-14"  # ISO date you obtained it
    source_url: https://...
```

Preparation then records the name, version, download date, image count and
SHA256 checksums of both the images and the metadata into
`outputs/dataset_reports/version.json`, and compares them against that file on
every later run.

This is not bookkeeping. Fitzpatrick17k is distributed as a URL list, some of
which have rotted; two downloads a year apart are different corpora, and the
rotted URLs are not evenly distributed across skin tones. Without a recorded
version, a change in the measured disparity cannot be attributed to the method
rather than to the data.

Leaving the fields unset is permitted — a content-derived `auto-<digest>`
identifier is recorded instead — but the report flags it, because a
content-derived identifier names *your copy*, not a citable release.

## Licensing and ethics

Each dataset carries its own licence and access conditions; several require a
data use agreement. Review and comply with each before downloading. Redistributing
any of these images through this repository is not permitted — that is why this
directory is git-ignored.
