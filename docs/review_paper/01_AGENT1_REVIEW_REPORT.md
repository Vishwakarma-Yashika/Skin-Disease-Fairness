# Reviewer Report — "A Review of Deep Learning Approaches for Automated Skin Disease Detection and Classification"

**Reviewer:** Agent 1 (senior reviewer)
**Author:** Yashika Kumari Vishwakarma (Agent 2), supervised by Dr. Dharmendra Kumar
**Target:** IEEE-format conference paper (Objective 1 of 3, MTech)
**Date of review:** 2026-08-06
**Manuscript reviewed:** `Skin_Disease_Detection_Review_2.pdf` — 7 pages, 22 references, 7 figures, 2 tables

---

## 1. Decision

**Major revision — then submit.** The manuscript is scientifically honest, well
organised, and already better than the median student review because it reads
the literature *critically* rather than cataloguing it. It is not yet
conference-competitive, and the reason is specific and fixable:

> **The paper's central claim is fair-skin bias, but the paper does not cite a
> single work that measures fair-skin bias.**

Section IX names skin-tone bias as one of five research gaps and Section X names
diverse data as the "highest priority" future direction — yet the entire
evidence base for that claim is one sentence attributed to a general skin-cancer
survey ([14]) plus two studies that happen to have collected non-Western data
([2], [6]). There is a substantial, highly-cited literature that quantifies this
exact problem (Groh 2021, Daneshjou 2022, Wen 2022, Kinyanjui 2020, Adamson &
Smith 2018) and a parallel literature that mitigates it (Sagawa 2020, Chuang &
Mroueh 2021, Wang 2020, Wu 2022, Du 2022). None of it appears.

A reviewer working in this area will spot the omission in the first pass and
reject on grounds of incomplete coverage of the paper's own topic. This is the
one finding I regard as non-negotiable.

## 2. The finding that matters most for your degree

I read your repository before writing this report. `Skin_Disease_Fairness` is
not a plan — it is 75 source files and 713 passing tests implementing exactly
the study the review says the field needs:

| Your implementation already commits to | The review paper currently mentions |
|---|---|
| Fitzpatrick17k as the training corpus | — not cited |
| DDI, PASSION, DermaCon-IN as external validation | — not cited |
| Fitzpatrick skin type as the sensitive attribute (6-way and binned) | — no skin-tone annotation scheme discussed |
| ABROCA, worst-group accuracy, equalised-odds difference | — no fairness metric defined |
| Group DRO, Fair Mixup, domain-independent, adversarial, reweight, resample | — no mitigation method reviewed |
| Cross-dataset generalisation deltas with bootstrap intervals | — external validation named as a gap, no methodology reviewed |

**Objectives 1 and 2 are currently disconnected.** That is a thesis-level
problem, not just a paper-level one: at your viva the examiner will ask which
part of your literature review motivated your choice of Fitzpatrick17k and DDI,
and the honest answer today is "none of it did." Fixing the review fixes both —
every design decision already frozen in `configs/` becomes a decision the review
*derived*, and the journal paper (Objective 3) inherits a related-work section
that is already written.

Treat the revision not as patching a paper, but as making the review say what
your code already knows.

## 3. Scored assessment

| Criterion | Score | Comment |
|---|---|---|
| Topical relevance | 5/5 | Timely; 2024–2026 coverage is genuinely current |
| Critical depth | 4/5 | Excellent scepticism about [1] and [11]; extend it to the bias claim |
| Coverage / completeness | **2/5** | Architecture literature well covered; fairness, XAI-methods and mitigation literature absent |
| Methodological rigour of the review itself | **2/5** | No search protocol, no PRISMA, no inclusion/exclusion criteria |
| Novelty vs. existing surveys | **2/5** | Not differentiated from [14] or the many 2023–2025 CNN-dermatology surveys |
| Internal consistency | 3/5 | Several table/text conflicts (Finding F5) |
| Figures & tables | 4/5 | Well chosen; Fig. 6 needs a comparability caveat |
| Writing quality | 5/5 | Clear, economical, professional |
| Conference readiness (as submitted) | **2/5** | → 4.5/5 after the revisions below |

## 4. Findings, in priority order

Each finding states the problem, why a reviewer will care, and the fix.
Paste-ready replacement text for every one of these is in
`02_REVISION_PACKAGE.md`.

### F1 — Missing fairness literature *(blocking)*
**Problem.** The skin-tone bias claim has no dedicated citations.
**Why it matters.** It is the paper's own central gap and the motivation for
your entire thesis. A reviewer who knows Daneshjou 2022 will treat its absence
as evidence you did not search the area.
**Fix.** Add the references in `03_NEW_REFERENCES.md` ([23]–[41]) and the new Section
IV-C (skin-tone representation), Section VI-E (fairness auditing metrics) and
Section VI-F (bias mitigation) from the revision package.

### F2 — No novelty statement against prior surveys *(blocking for a conference)*
**Problem.** You cite [14] as a prior survey and then never say how your review
differs from it.
**Why it matters.** The single most common desk-reject reason for a review paper
is "another survey of the same 20 CNN papers." Every reviewer asks *what is new
here.*
**Fix.** Add the comparison table (Table I-new: this review vs. five prior
dermatology-DL surveys, by dimension covered) and a three-sentence contributions
paragraph in Section I. Your genuine differentiators are: (a) joint treatment of
accuracy *and* skin-tone equity, (b) a measured — not asserted — skin-tone
distribution of the benchmarks, (c) coverage through 2026.

### F3 — Review methodology is not a protocol *(blocking)*
**Problem.** "Studies were selected to represent the breadth of…" is a statement
of intent, not a reproducible method.
**Why it matters.** Without databases, search strings, date window, and
inclusion/exclusion rules, the review is unreproducible and reviewers cannot
judge selection bias.
**Fix.** Replace Section III wholesale with the protocol + PRISMA flow in the
revision package. **Reconstruct the counts honestly by re-running the searches —
do not invent PRISMA numbers.** A fabricated flow diagram is misconduct, and it
is trivially caught when a reviewer re-runs your search string.

### F4 — The bias claim is qualitative where it could be quantitative *(high)*
**Problem.** "Most public benchmarks are dominated by dermoscopic images of
light-skinned patients" — no number, no citation, no measurement.
**Why it matters.** It is an assertion in a paper whose thesis depends on it.
**Fix — and this is your best opportunity in the whole revision.** Two moves:
1. Cite Wen et al. (Lancet Digital Health 2022), who audited 21 open-access skin
   cancer datasets, 106,950 images, and found skin tone documented for ~2.1% of
   images, with only a handful labelled brown or dark-brown/black skin.
2. **Measure it yourself.** Your Milestone 2 pipeline already emits the
   skin-tone distribution of every prepared corpus to
   `outputs/dataset_reports/<dataset>/`. Run it on Fitzpatrick17k and DDI, and
   put the measured distribution in the review as a table you produced. Also
   state the harder fact: HAM10000, ISIC 2018/2019 and PH2 carry **no skin-tone
   annotation at all**, so fairness on the field's three most-used benchmarks
   cannot be audited even in principle.

   That converts your review from a secondary summary into a paper with a small
   primary contribution. Reviewers reward this disproportionately, and it costs
   you one `prepare_data` run you were going to do anyway.

### F5 — Internal inconsistencies *(high — cheap to fix, expensive if caught)*
Each of these is a concrete conflict a careful reviewer will find:

| # | Location | Conflict | Resolution |
|---|---|---|---|
| a | Table I vs Table II [19] | ISIC 2018 listed as 1,200 images; row [19] uses "ISIC 2018 10,015" | ISIC 2018 Task 3 **is** HAM10000 (10,015). Say so explicitly. The 1,200 figure is the subset used by [7] — label it as such |
| b | Table I / [4] / [9] | DermNet given as "~2,000–3,000", "500→3000", and "2,475" | Give the per-study subset size in Table II only; Table I should say "subset sizes vary by study" |
| c | §VI-D text vs Table II [19] | Text: "97.1% accuracy and 99.29% specificity"; Table: "97.1%; AUC 0.95" | Check the source; report one consistent pair |
| d | Table II [14] | "Best metric: surveys ≈99–100%" | A survey has no best metric. Replace with "n/a (survey)" |
| e | Fig. 6 vs Table II [11] | Plots a per-class average (92.9) beside overall accuracies | Keep, but hatch the bar and state in the caption that it is not an overall accuracy |
| f | Fig. 6 vs Table II [12] | "CNN+TTA" in the figure; "CNN + softmax / transfer" in the table | Unify the label |
| g | Table II [5] vs ref [5] | Year given as 2020 in the table, 2021 in the reference | Use the publication year consistently |
| h | Table I vs §IV text | Table I omits the 27,153-image / 10-class set used by [18]; the "Kaggle set ~40,000 (12)" row for [8] is separate | Add a row for [18] |
| i | Abstract | "twentytwo" (word-break artifact) | Check the source document |

### F6 — Deep-learning claims in Section VI-B need one caveat *(medium)*
You correctly report that classical ML matched or beat deep backbones in [7] and
[8]. Add one clause explaining *why* — small data, and in [8]'s case a
class-imbalanced 12-class problem — otherwise the observation reads as a claim
that feature engineering is generally competitive, which it is not.

### F7 — Explainability section reviews outputs, not methods *(medium)*
Grad-CAM, attention maps and LRP are named without citation or mechanism, and
their known failure modes (saliency maps that pass no sanity check) are not
mentioned. Add primary citations (Selvaraju 2017 for Grad-CAM, Bach 2015 for
LRP) and one sentence on evaluation of explanations. This matters because
explainability is a stated future direction and, per your README, not yet in
your own pipeline — the review should set up what you will need.

### F8 — Nothing on data leakage / duplication as a *methodological* problem *(medium)*
You flag duplication in [11] as an anecdote. It is a systemic issue: HAM10000
contains multiple images of the same lesion, and a random split leaks them
across train and test. Your own `configs/data/fitzpatrick17k.yaml` documents
precisely this hazard ("no patient or lesion identifier… the image-hash
de-duplication pass is not optional for this dataset"). Promote it from anecdote
to a named gap in Section IX — you are unusually well placed to write it.

### F9 — No limitations section for the review itself *(medium)*
Every credible review states its own limitations: 22 primary studies is a small
sample, English-only, no meta-analysis, reported metrics not independently
verified. State them. It reads as confidence, not weakness, and pre-empts the
reviewer's own list.

### F10 — Page budget will overrun *(logistical, but it will bite)*
Most IEEE conferences allow 6 pages (some 8, often +1 at a fee). You are at 7
including references and adding roughly 1.5 pages of new material. Cuts I
recommend, in order: Fig. 4 (a canonical CNN diagram teaches this audience
nothing), half of Section II (compress the six stages to one paragraph), and
Fig. 5 (the timeline duplicates what Section VII already says in prose). That
recovers close to a full page.

### F11 — Title and abstract do not signal the contribution *(medium)*
"A Review of Deep Learning Approaches for Automated Skin Disease Detection and
Classification" is indistinguishable from a dozen existing surveys. Retitle to
foreground the equity/trustworthiness angle. Options are in the revision package.

### F12 — Reference hygiene *(low, but reviewers notice)*
Reference [8] is a preprint (Preprints 2021090209) presented alongside
peer-reviewed work; either flag it in-text as non-peer-reviewed or drop it.
Reference [5] (IJERT conference proceedings) and [9] (a low-visibility journal)
are weak sources for load-bearing claims — keep them as evidence of trends, not
as evidence for numbers.

## 5. What I am explicitly *not* asking you to change

- The critical treatment of [1] and [11]. This is the paper's strongest feature.
- The six-stage pipeline framing. It is a clear organising device.
- The refusal to rank studies on a single number. Keep that paragraph verbatim.
- The decision-support (not autonomous-diagnosis) framing in Section VIII. It is
  the correct clinical posture and reviewers with medical backgrounds check for it.

## 6. Sequenced plan

| Step | Work | Effort |
|---|---|---|
| 1 | Re-run literature searches with the protocol in §III-new; record real PRISMA counts | 1 day |
| 2 | Read and integrate the new references (F1) | 2–3 days |
| 3 | Run `prepare_data` on Fitzpatrick17k + DDI; extract measured skin-tone distributions (F4) | 0.5 day (data download dominates) |
| 4 | Write new §III, §IV-C, §VI-E, §VI-F; revise §IX, §X (revision package) | 2 days |
| 5 | Fix all nine items in F5; unify figures | 0.5 day |
| 6 | Retitle, rewrite abstract, add contributions list (F2, F11) | 0.5 day |
| 7 | Cut to page limit (F10); add limitations (F9) | 0.5 day |
| 8 | Supervisor read, then submit | — |

Roughly **7–8 working days.** Do not skip step 1 or step 3; they are what turn
this from a summary into a paper.

## 7. Predicted outcome

As submitted today: reject or major-revision at any venue that sends it to
someone who works on dermatology AI.

After the revisions above: a solid accept at a reputable Scopus/IEEE-Xplore
indexed conference, and — more importantly — a literature review that actually
justifies the code you have already written.

---

*Companion documents:*
- `02_REVISION_PACKAGE.md` — paste-ready replacement text for every section
- `03_NEW_REFERENCES.md` — the 14 additions, IEEE-formatted, with verification status
- `04_CONFERENCE_CHECKLIST.md` — venue selection, page budget, submission hygiene
