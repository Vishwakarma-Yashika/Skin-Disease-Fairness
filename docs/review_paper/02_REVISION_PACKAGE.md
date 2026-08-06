# Revision Package — paste-ready replacement text

Everything below is written in the manuscript's own voice and IEEE conference
register. Citation numbers `[23]`–`[36]` refer to `03_NEW_REFERENCES.md`.

**Two rules while you use this file.**

1. Placeholders in `«guillemets»` are values only you can supply — real PRISMA
   counts, real measured distributions. **Fill them from actual searches and
   actual pipeline output. Never estimate a count and present it as measured.**
2. Anything marked **(verify)** is a figure I believe to be correct but which
   you must confirm against the primary source before it goes in print. A wrong
   number in a review paper is the one error reviewers never forgive.

---

## A. Title

Current title is generic (Finding F11). Preferred:

> **From Benchmark Accuracy to Equitable Diagnosis: A Critical Review of Deep
> Learning for Skin Disease Detection Across Diverse Skin Tones (2019–2026)**

Alternatives:

- *Deep Learning for Skin Disease Detection: A Critical Review of Accuracy,
  Skin-Tone Bias, and Clinical Deployability*
- *Accurate but Not Equitable? A Review of Deep Learning for Skin Disease
  Detection and the Skin-Tone Evaluation Gap*

Pick one and keep the same emphasis in the abstract's first and last sentences.

---

## B. Abstract (replacement)

> Skin diseases are among the most common human illnesses worldwide, yet expert
> dermatological diagnosis remains costly, subjective, and inaccessible in many
> regions. Deep learning — particularly the convolutional neural network (CNN)
> and, more recently, the vision transformer — has emerged as a powerful tool
> for automated, image-based skin disease detection. This paper reviews
> «N_primary» representative studies published between 2019 and 2026 together
> with «N_fairness» works on dataset diversity and algorithmic fairness in
> dermatology, selected through a documented search protocol. We organise the
> literature along six dimensions: datasets and image acquisition, skin-tone
> representation, preprocessing and segmentation, model architectures,
> comparative performance, and real-world deployment. Our analysis shows a clear
> evolution from handcrafted-feature classifiers and shallow custom CNNs toward
> transfer learning with deep backbones, hybrid CNN–classifier pipelines,
> GAN-augmented ensembles, and vision-transformer–ConvNeXt hybrids with
> explainable-AI overlays. Reported accuracies range from roughly 73% to over
> 99%, but we find that many high figures rest on small, class-imbalanced, or
> duplicated datasets. Critically, we show that the field's dominant benchmarks
> — HAM10000, ISIC 2018/2019 and PH2 — carry no skin-tone annotation whatsoever,
> so the fairness of the models trained on them cannot be audited even in
> principle; and of the reviewed studies, «k» report any performance breakdown
> across skin tones. We argue that the field's central research gap is therefore
> not raw accuracy but clinically trustworthy, equitable, externally validated
> and deployable systems, and we outline future directions toward
> tone-annotated datasets, standardised fairness reporting, bias-mitigation
> methods, lightweight on-device models, and interpretable predictions.

> **Index Terms** — skin disease detection, deep learning, convolutional neural
> network, vision transformer, algorithmic fairness, skin tone, Fitzpatrick
> scale, dataset bias, external validation, computer-aided diagnosis.

*Note:* `«k»` is almost certainly **0 or 1** across your 22 studies. Count it
honestly and state the number — a hard zero is a powerful sentence and it is the
whole justification for your thesis.

---

## C. Section I — add contributions paragraph and research questions

Insert immediately before "The remainder of the paper is organized as follows."

> This review is guided by four questions. **RQ1:** which datasets, architectures
> and preprocessing pipelines dominate automated skin disease detection, and how
> have they evolved between 2019 and 2026? **RQ2:** to what extent are reported
> accuracies attributable to dataset construction rather than modelling? **RQ3:**
> how is skin-tone diversity represented in the datasets the field relies on, and
> how many studies evaluate performance across skin tones? **RQ4:** which gaps
> most obstruct clinical deployment, and what would close them?
>
> Our contributions are threefold. First, we combine an architectural review with
> an equity review: unlike prior surveys of deep learning in dermatology, which
> organise the literature by model family and report accuracy, we treat skin-tone
> representation and fairness evaluation as first-class review dimensions
> alongside architecture and performance. Second, rather than asserting that
> public benchmarks under-represent darker skin, we quantify it — reporting the
> documented skin-tone composition of the principal datasets and identifying
> which of them carry no skin-tone annotation at all. Third, we extend coverage
> through 2026, including transformer–ConvNeXt hybrids and recent tone-annotated
> corpora that earlier surveys predate.

---

## D. Section III — Review Methodology (full replacement)

> ### III. REVIEW METHODOLOGY
>
> **A. Search strategy.** We searched IEEE Xplore, Scopus, PubMed, ScienceDirect
> and SpringerLink for work published between January 2019 and «March 2026»,
> supplemented by backward and forward snowballing from the included studies and
> from the survey in [14]. Two query families were used. The first targeted
> methods:
>
> `("skin disease" OR "skin lesion" OR "skin cancer" OR dermatolog*) AND ("deep
> learning" OR "convolutional neural network" OR CNN OR "vision transformer" OR
> "transfer learning") AND (classification OR detection OR diagnosis)`
>
> The second targeted data diversity and equity, a dimension the first query does
> not reliably retrieve:
>
> `(dermatolog* OR "skin lesion" OR "skin disease") AND (fairness OR bias OR
> "skin tone" OR Fitzpatrick OR disparit* OR equity OR "under-represent*")`
>
> **B. Inclusion and exclusion criteria.** We included peer-reviewed primary
> studies and surveys that (i) perform image-based automated detection,
> classification or segmentation of skin conditions, (ii) report at least one
> quantitative performance measure, and (iii) are written in English. We excluded
> work that used non-image modalities exclusively, reported no quantitative
> evaluation, or appeared only as an extended abstract. One preprint [8] is
> retained because it provides a direct machine-learning versus deep-learning
> comparison that is otherwise unrepresented; it is identified as
> non-peer-reviewed wherever it is cited.
>
> **C. Selection.** «N_identified» records were identified, «N_dedup» remained
> after duplicate removal, «N_screened» were screened on title and abstract,
> «N_fulltext» were assessed in full text, and «N_primary» primary studies plus
> «N_fairness» dataset-and-fairness works were included. Fig. «X» summarises this
> flow.
>
> **D. Data extraction.** For each study we extracted the objective and target
> conditions, model architecture, dataset and number of classes, preprocessing
> and segmentation pipeline, best reported performance metric, whether any
> skin-tone or demographic stratification was reported, whether evaluation was
> internal or external, and whether a working web, mobile or cloud system was
> deployed. Because reported metrics are heterogeneous — ranging from overall
> accuracy to per-class detection rate, sensitivity, F1-score and area under the
> curve — we record figures exactly as published and interpret them in the
> context of dataset size and balance rather than ranking studies on a single
> number.
>
> **E. Critical appraisal.** We read reported figures against the construction of
> the dataset that produced them. Where a figure appears to be an artifact of
> that construction — the perfect accuracy in [1] obtained on a handful of test
> images, or the reordered and duplicated dataset in [11] — we record the caveat
> alongside the number rather than propagating it uncritically.
>
> **F. Limitations of this review.** Our sample of «N_primary» primary studies is
> selective rather than exhaustive and is weighted towards frequently cited and
> recent work; we restricted to English-language publications; we did not attempt
> a meta-analysis, because differing datasets, class counts and metrics make the
> reported figures statistically incommensurable; and we did not independently
> reproduce any reported result. Findings should therefore be read as a
> characterisation of the field's methodological practice rather than as a
> ranking of methods.

**PRISMA figure.** Draw a four-box flow diagram (Identification → Screening →
Eligibility → Included) with your real counts. Any drawing tool is fine; keep it
single-column to save space.

---

## E. New Section IV-C — Skin-Tone Representation in Dermatology Datasets

Insert as a subsection at the end of Section IV. **This is the section that
makes the paper publishable.**

> ### C. Skin-Tone Representation
>
> The datasets in Table I differ not only in size but in whether they permit any
> assessment of equity at all. HAM10000, ISIC 2018/2019 and PH2 — which together
> account for the majority of evaluations in this review — record no skin-tone or
> ethnicity attribute for their images. A model trained and tested on these
> corpora therefore cannot be audited for skin-tone disparity even in principle,
> irrespective of the intentions of the investigator. This absence, rather than a
> measured imbalance, is the field's primary equity obstacle.
>
> Where auditing has been attempted, the imbalance is severe. A systematic review
> of 21 open-access skin cancer datasets comprising 106,950 images found skin
> tone documented for only about 2% of images, with a negligible number recorded
> as brown or dark-brown/black skin [25] **(verify exact figures)**. Estimating
> tone photometrically rather than from metadata, Kinyanjui et al. [26] applied
> individual typology angle (ITA) analysis to ISIC and SD-198 and found both
> concentrated in the lighter categories, with classifier performance varying
> across the resulting groups. Adamson and Smith [27] anticipated the clinical
> consequence: a diagnostic aid trained predominantly on light skin risks
> widening, rather than narrowing, the existing disparity in dermatological
> outcomes.
>
> Three corpora were constructed specifically to address this. Fitzpatrick17k
> [23] annotates 16,577 clinical images with a Fitzpatrick skin type (I–VI) and a
> diagnosis at three granularities, making it the largest tone-annotated
> dermatology collection in general use — though its own distribution remains
> skewed towards lighter types. The Diverse Dermatology Images (DDI) set [24]
> contains 656 biopsy-proven clinical images deliberately balanced across three
> tone bins (light I–II, medium III–IV, dark V–VI) **(verify per-bin counts)**;
> its purpose is diagnostic rather than developmental, and the authors report
> that models performing strongly on conventional benchmarks degrade
> substantially on it, most sharply on the darkest bin. PASSION [28] and
> DermaCon-IN [29] extend coverage to Sub-Saharan African and South Asian
> populations respectively **(verify sizes and availability)**.
>
> Table «III» summarises the tone composition of the principal datasets.
> Distributions marked as measured were computed by the authors from the released
> metadata; the remainder are unavailable because the corpus carries no tone
> attribute.
>
> A methodological caveat applies throughout. The Fitzpatrick scale was devised
> to describe sun-burning response rather than to classify appearance in
> photographs, and expert annotators agree only moderately when applying it to
> images [30]; alternative scales such as the Monk Skin Tone scale have been
> proposed partly for this reason. Tone-stratified results should therefore be
> read as coarse and annotator-dependent — a reason to report them with
> uncertainty intervals, not a reason to omit them.

### Table III (new) — build this yourself

| Dataset | Images | Tone attribute | Light I–II | Medium III–IV | Dark V–VI | Source of distribution |
|---|---|---|---|---|---|---|
| HAM10000 / ISIC 2018 T3 | 10,015 | **none** | — | — | — | n/a |
| ISIC 2019 | 25,331 | **none** | — | — | — | n/a |
| PH2 | 200 | **none** | — | — | — | n/a |
| DermNet | subset-dependent | **none** | — | — | — | n/a |
| Fitzpatrick17k | 16,577 | FST I–VI (annotated) | «measured» | «measured» | «measured» | measured by authors |
| DDI | 656 | FST binned (12/34/56) | «verify» | «verify» | «verify» | released metadata |
| PASSION | «verify» | FST | «verify» | «verify» | «verify» | published description |
| DermaCon-IN | «verify» | FST | «verify» | «verify» | «verify» | published description |

**How to fill the measured rows — you already have the tooling:**

```bash
python -m skin_fairness.cli.prepare_data \
    configs/experiment/baseline_resnet50_three_class.yaml --external
# distributions land in outputs/dataset_reports/<dataset>/ as CSV/JSON/Markdown/PNG
```

Report counts *and* percentages, state the download date and dataset version
(your `fitzpatrick17k.yaml` already warns that URL rot makes two downloads
different corpora — say which one you measured), and count the unassignable
`-1` skin types separately rather than dropping them silently. The
per-dataset PNG the pipeline emits can go straight into the paper as a figure.

---

## F. New Section VI-E — How Fairness Is Measured

Insert after Section VI-D.

> ### E. Evaluating Performance Across Skin Tones
>
> Reporting a single overall accuracy conceals disparity by construction: a model
> that is 95% accurate overall may be 97% accurate on the majority group and 80%
> on a small minority group, and no aggregate metric will reveal it. The fairness
> literature supplies the necessary vocabulary. *Worst-group accuracy* reports the
> level of the least-served group and is the natural objective when the cost of
> failure is clinical. *Equal-opportunity difference* and *equalised-odds
> difference* [31] measure gaps in sensitivity, and in sensitivity and false
> positive rate jointly — the relevant quantities when the positive class is
> malignancy. *Demographic-parity difference* measures the gap in how often the
> positive class is predicted at all. The *absolute between-ROC-curve area*
> (ABROCA) [32] is a useful complement to a simple AUC gap, because two groups
> can share an identical AUC while their ROC curves cross, in which case the AUC
> gap is exactly zero and reports no disparity even though the model, deployed at
> a single operating threshold, behaves differently for the two groups.
>
> Two reporting practices matter as much as the choice of metric. First, group
> sizes are typically very unequal, so a disparity estimated on a few dozen
> darker-skinned images carries far more uncertainty than the same figure on
> several hundred; disparities should therefore be reported with confidence
> intervals. Second, calibration can differ across groups even when accuracy does
> not, which affects any system that presents a risk score to a clinician.
> Notably, **none of the primary studies reviewed here reports any of these
> quantities** «— confirm and state the exact count»; performance across skin
> tones is simply not part of the field's current reporting convention.

---

## G. New Section VI-F — Bias Mitigation

> ### F. Mitigating Skin-Tone Bias
>
> Methods for reducing group disparity fall into three families. *Data-level*
> methods rebalance the training distribution by re-weighting the loss of
> under-represented (class, group) cells or by group-balanced resampling; they
> are simple and architecture-agnostic, but repeat scarce samples and risk
> overfitting the smallest cells. *Training-level* methods change the objective:
> group distributionally robust optimisation [33] minimises the loss of the worst
> group rather than the average; Fair Mixup [34] interpolates between samples of
> different groups and penalises variation of the output along that path;
> domain-independent training [35] fits one classification head per group on a
> shared backbone; and adversarial debiasing removes group-predictive information
> from the shared representation through a gradient-reversal branch. FairPrune
> [36] shows that pruning can also serve as a fairness intervention in
> dermatological classification, and FairDisCo [37] approaches the same goal
> through disentangled contrastive representation learning. *Post-hoc* methods
> adjust thresholds or recalibrate per group after training, which is attractive
> when retraining is impractical but requires a group label at deployment time —
> rarely available in practice.
>
> Two cautions recur across this literature. Disparity can always be reduced by
> degrading the majority group, so mitigation must be reported as an
> accuracy–disparity trade-off curve rather than a single operating point.
> And pigmentation is genuinely diagnostic for some conditions, so complete
> group-invariance of the representation is not the correct objective.

---

## H. Section IX — revised gap list

Replace the "Second" and "Third" gaps and add a new one.

> Second, skin-tone bias is both pervasive and, in most of the field,
> *unmeasurable*. The benchmarks that dominate evaluation carry no tone
> attribute, so the majority of the reviewed studies could not have reported a
> tone-stratified result even had they wished to; and none does. Where tone has
> been measured, either photometrically [26] or through curated annotation
> [23], [24], the imbalance is large and the performance consequence is
> documented [24], [25]. The region-specific datasets of [2] and [6] partially
> mitigate this by construction, but neither reports a stratified analysis.
>
> Third, external validation is rare. Most models are evaluated on a held-out
> split of a single dataset, with [9] explicitly noting single-dataset testing as
> a limitation, so generalisation to new clinics, devices and populations is
> largely unverified. This is not a hypothetical concern: models with strong
> in-distribution benchmark performance have been shown to degrade markedly on an
> independent, tone-balanced clinical set [24].
>
> «new gap» A further, under-acknowledged issue is data leakage. Several public
> collections contain multiple images of the same lesion or patient — HAM10000
> notably so — and neither Fitzpatrick17k nor several other corpora release a
> patient or lesion identifier, which makes grouped splitting impossible and
> leaves image-level near-duplicate detection as the only defence. A random split
> over such a corpus places near-identical images in both training and test sets
> and inflates every reported figure. Few of the reviewed studies describe their
> splitting procedure in enough detail to establish whether this occurred.

---

## I. Section X — revised future directions (first paragraph)

> The highest-priority need is not merely larger datasets but *tone-annotated*
> ones. Diversity that is present in a corpus but undocumented cannot be used to
> audit a model, so future dataset releases should record skin tone — by a
> documented scale, with inter-annotator agreement reported — alongside
> diagnosis, and existing corpora would benefit greatly from retrospective
> annotation. Second, tone-stratified reporting should become a default rather
> than an exception: alongside overall accuracy, papers should report per-group
> sensitivity and specificity, worst-group performance, and a disparity measure
> with confidence intervals. Third, external validation on an independent,
> tone-diverse corpus should be expected of any paper claiming clinical
> relevance; datasets such as DDI [24], PASSION [28] and DermaCon-IN [29] make
> this feasible. Bias-mitigation methods [33]–[37] should then be evaluated as
> accuracy–disparity trade-off curves rather than single points. Techniques such
> as GAN-based augmentation [15] and federated learning across institutions can
> help where centralised collection is difficult, and multimodal models combining
> images with patient metadata, as in [6], offer a further route to clinical
> relevance.

---

## J. Novelty table — add to Section I or III

Reviewers ask "how is this different from existing surveys?" Answer it in a table.

| Survey | Period | Studies | Architectures | Deployment | Skin-tone representation | Fairness metrics | Bias mitigation |
|---|---|---|---|---|---|---|---|
| Naqvi et al. [14] | –2023 | «n» | ✓ | partial | mentioned | ✗ | ✗ |
| «Survey 2» | | | ✓ | ✗ | ✗ | ✗ | ✗ |
| «Survey 3» | | | ✓ | ✗ | ✗ | ✗ | ✗ |
| **This review** | 2019–2026 | «N» | ✓ | ✓ | **✓ quantified** | **✓** | **✓** |

Populate rows 2–3 with two or three recent dermatology-DL surveys you find in
step 1 of the plan — being able to name them is itself evidence your search was
thorough. Do not overstate the competitors' gaps; check each one before ticking
a box.

---

## K. Figure and table fixes (Finding F5)

- **Table I:** split the ISIC row into `ISIC 2018 Task 3 (= HAM10000), 10,015, 7`
  and `ISIC 2019, 25,331, 8`; add a footnote stating the identity explicitly, and
  a separate note that [7] used a 1,200-image subset. Add the [18] row (27,153
  images, 10 classes). Replace the DermNet size range with "subset sizes vary by
  study; see Table II."
- **Table II:** `[14]` best metric → "n/a (survey)". Reconcile `[19]`. Unify
  `[5]`'s year. **Add a new column: "Tone-stratified evaluation?"** — it will be
  "No" for every row, and that column is the most persuasive object in the paper.
- **Fig. 6:** hatch or grey the `[11]` bar and extend the caption: *"[1] was
  obtained on a very small test set; [11] is an average of per-class detection
  rates, not an overall accuracy. Bars are drawn from different datasets, class
  counts and splits and are not directly comparable."* That caveat sentence
  protects you from the most obvious reviewer criticism of the figure.
- **Fig. 2:** state in the caption that HAM10000 and ISIC 2018 Task 3 are counted
  as one dataset because they are the same images.
- **Figs. 1 and 4:** consider merging or dropping Fig. 4 for space (F10).

---

## L. Consistency pass — check before submission

Run these greps over your source document (Word/LaTeX):

| Check | Expect |
|---|---|
| every dataset size appears identically everywhere | one value per dataset |
| every `[n]` in text has a matching reference | no gaps, no orphans |
| every figure and table is cited in the text | yes, in order |
| accuracy values in text == Table II == Fig. 6 | identical |
| study count ("twenty-two") == Table II rows == abstract | identical |
| years in Table II == years in the reference list | identical |
| acronyms defined at first use (GLCM, LBP, ITA, ABROCA, FST, LRP) | yes |
| "twentytwo", "GANaugmented", "MobileNetv2" word-break artifacts | none |
