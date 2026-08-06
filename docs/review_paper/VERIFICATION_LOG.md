# Verification Log

Every non-obvious quantitative claim in `Skin_Disease_Review_IEEE_Revised.docx`,
with the primary source it was taken from. Verified 2026-08-06.

Keep this file. If a reviewer or your supervisor questions a number, this is the
answer; and when you write the journal paper (Objective 3) you will not have to
re-verify any of it.

---

## Skin-tone representation (Section IV-B, Table II, Fig. 3)

### Wen et al. [25] — *Lancet Digital Health* 4(1):e64–e74, 2022

| Claim in paper | Value | Source |
|---|---|---|
| Datasets and images audited | 21 open-access datasets, 106,950 images | Abstract |
| Fitzpatrick skin type documented | 2,236 images (2.1%) | Abstract + Results |
| Ethnicity documented | 1,415 images (1.3%) | Abstract + Results |
| Images of Fitzpatrick type V | 10 | Discussion |
| Images of Fitzpatrick type VI | 1 | Discussion |
| No African/Afro-Caribbean/South Asian images | across 1,585 images in 2 datasets | Discussion |

Verified at PubMed 34772649, Europe PMC, and the archived Lancet full text.

**Two traps this log exists to prevent.**

1. **The paper contains both 2,236 and 2,436, and they are different
   quantities.** 2,236 (2.1%) is the count of images with *image-level*
   Fitzpatrick metadata. 2,436 is the count across the three datasets where
   skin type was available *in any form*, including PH2's aggregate statement
   covering 200 images. The ten type-V and one type-VI images are out of
   **2,436**, not 2,236. The manuscript states it this way; do not "simplify"
   it back.
2. **The words "brown" and "dark brown or black" are not in the paper.** The
   paper says "Fitzpatrick skin type V" and "type VI". The colour descriptors
   come from the authors' own lay summary at datadiversity.org. The manuscript
   uses the Fitzpatrick wording. If you prefer the plain-language phrasing,
   attribute it to the lay summary, not to the paper.

### Groh et al. [23] — Fitzpatrick17k, CVPR Workshops 2021

| Claim | Value | Source |
|---|---|---|
| Total images | 16,577 | Abstract, Section 3 |
| Skin conditions | 114 | Abstract |
| Sources | DermaAmin 12,672 + Atlas Dermatologico 3,905 | Section 3 |
| Types I–II | 7,755 (46.8%) | Section 3 |
| Types III–IV | 6,089 (36.7%) | Section 3 |
| Types V–VI | 2,168 (13.1%) | Section 3 |
| Unassignable | 565 (3.4%) | Section 3 |
| Conditions with no type VI example | 25 of 114 | Section 3 |

Verified from the arXiv PDF (2104.09957v1). Counts sum exactly to 16,577.
Percentages are computed in the manuscript from these counts and the table note
says so.

**Do not cite per-type (I, II, III… separately) counts for Fitzpatrick17k.**
The paper publishes only the three two-type groupings above. Its Table 1 gives
per-type *percentages within each disease category* (non-neoplastic / benign /
malignant), which is a different quantity; an automated read of an HTML mirror
of this paper produced a fabricated per-type count table during verification,
and it was wrong. If you need whole-dataset per-type counts, compute them from
the released annotations and label them as your own derivation.

### Daneshjou et al. [24] — DDI, *Science Advances* 8(31):eabq6147, 2022

| Claim | Value | Source |
|---|---|---|
| Total images | 656 | Results |
| Unique patients | 570 | **Dataset website, not the paper** |
| FST I–II | 208 (159 benign, 49 malignant) | Results |
| FST III–IV | 241 (167 benign, 74 malignant) | Results |
| FST V–VI | 207 (159 benign, 48 malignant) | Results |

Verified at PMC9374341. Counts sum to 656.

### PASSION [28] and DermaCon-IN [29]

| Claim | Value | Source |
|---|---|---|
| PASSION images / patients | 4,901 / 1,653 | arXiv 2411.04584, MICCAI open-access page |
| PASSION countries | Madagascar, Guinea, Malawi, Tanzania | arXiv 2411.04584 |
| PASSION venue | MICCAI 2024, LNCS 15003, pp. 703–712 | Crossref + dblp |
| DermaCon-IN images | 5,450 | arXiv 2506.06099 |
| DermaCon-IN patients | ~3,000 | see caveat below |
| DermaCon-IN tone scales | Fitzpatrick **and** Monk | arXiv 2506.06099 |

**Neither publishes a numeric Fitzpatrick distribution.** PASSION describes its
composition qualitatively ("a majority of type VI on the FST scale in Guinea");
DermaCon-IN gives two mildly inconsistent qualitative statements. Table II
therefore records "not reported numerically" for both, and the manuscript turns
this into a finding rather than hiding it. **Do not fill those cells with
estimated numbers.**

**Caveats to know before you are asked.**
- The PASSION title is *"Bridging the diversity gap with pigmented skin images
  from Sub-Saharan Africa"* — an earlier working note in this project had it as
  "Bridging the diagnostic gap among skin colours", which is wrong.
- DermaCon-IN's patient count differs between versions: 3,002 in the arXiv
  preprint, 2,993 in the NeurIPS camera-ready. The manuscript says
  "approximately 3,000" for exactly this reason.
- The DermaCon-IN author list also differs slightly between arXiv and the
  NeurIPS listing. The reference follows arXiv, which is the fuller list.
  Check the camera-ready PDF before final submission.

## External-validation degradation (Section VII, Fig. 6)

All from Daneshjou et al. [24], verified at PMC9374341.

| Model | Original benchmark AUC | DDI, all | DDI FST I–II | DDI FST V–VI |
|---|---|---|---|---|
| ModelDerm | 0.93–0.94 | 0.65 | 0.64 | 0.55 |
| DeepDerm | 0.88 | 0.56 | 0.61 | 0.50 |
| HAM10000 model | 0.92 | 0.67 | 0.72 | 0.57 |

Fig. 6 plots 0.935 for ModelDerm's benchmark (the midpoint of the published
range) and the caption says so.

**Do not use the "27–36% drop" figure without care.** It appears in the arXiv
preprint abstract (2203.08807) but *not* in the published *Science Advances*
abstract. The manuscript avoids it and quotes the raw AUC pairs instead, which
are in the published paper. A circulating "29–40%" figure is untraceable to
either version — do not use it at all.

FST III–IV AUCs are in supplementary table S4 and were not retrieved; the
manuscript does not cite them.

## Reference [19] metric discrepancy — resolved

Halawani et al., *Scientific Reports* 15:34776, 2025. The earlier draft's two
conflicting notes ("97.1%; AUC 0.95" and "97.1% accuracy and 99.29%
specificity") turn out to be two partial extracts of a single abstract sentence.
The paper reports, verbatim: **accuracy 97.1%, sensitivity 90.8%, specificity
99.29%, AUC 95.17%** on ISIC 2018. The AUC is given as a percentage, so "0.95"
was a rounding, not a contradiction. Table III now carries accuracy,
specificity and AUC together.

The paper reports **no F1-score** — do not attribute one to it. Its precision
(93.97%) is a table value rather than a headline figure; the manuscript does not
cite it.

Verified at PMC12501021 (nature.com blocks automated fetch).

## Prior reviews (Table IV)

| Review | Verified characterisation | Source |
|---|---|---|
| Choy et al. [42], npj Digital Medicine 6:180, 2023 | 64 studies from 13,857 screened, 2000–2022; only 12/64 (18.8%) reported ethnicity or Fitzpatrick type; >85% of participants with reported type were II–IV; only 14% did external validation | PMC10533565 |
| Alipour et al. [43], Current Dermatology Reports 13(3):198–210, 2024 | 54 public lesion datasets; only 3 carry Fitzpatrick metadata; dedicated "Addressing Under-representation" section; **no** model-level fairness metrics | PMC11343783 |
| Debelee [44], Diagnostics 13(19):3147, 2023 | ~65 studies; zero full-text hits for "skin tone", "ethnicity", "fairness" | PMC10572538 |

**A warning about Choy et al.** Its heavy "bias" content is QUADAS-2
*methodological risk of bias* (92% of studies high risk), which is not
demographic bias. Do not cite it as if it addressed algorithmic fairness.

**A warning about Alipour et al. — read this one carefully.** This is the
closest existing work to your angle, and the reason the manuscript's
contribution claim was rewritten. It already reviews skin-type diversity across
54 datasets and already has a substantive bias-mitigation section. Claiming that
no prior review addresses skin-tone representation would be false and a reviewer
would catch it immediately. What Alipour et al. do *not* do is review the
detection-model literature or report any model-level disparity metric, and that
gap — joining the architecture literature to the fairness literature — is the
defensible contribution. Section I and Table IV now say exactly that.

---

## What is still yours to verify

1. **Author list and page numbers for [29] (DermaCon-IN)** against the NeurIPS
   camera-ready PDF.
2. **Precision figure for [19]** if you ever decide to cite it (visually check
   Table 5 of the paper).
3. **Everything in references [1]–[22]** — these came from the previous
   draft and were not independently re-verified in this pass. Spot-check the
   ones carrying load-bearing numbers, particularly [7], [8], [18] and [22].
4. **Optional but valuable:** run your own pipeline over Fitzpatrick17k and
   report the measured distribution alongside the published one. The published
   figures are from the 2021 release; URL rot means a 2026 download is a
   measurably different corpus, and the URLs that rot are not distributed evenly
   across skin tones. That discrepancy, if you find one, is itself a publishable
   observation.
