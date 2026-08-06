# Conference Submission Checklist

## 1. Choosing the venue — the part students get wrong

You will receive emails inviting you to submit to conferences with impressive
names, fast review, and a registration fee. Most of them are worthless to your
degree and some will actively damage it: a paper in a predatory venue cannot be
withdrawn and republished properly, and some universities refuse to count it.

**Verify every candidate venue against all five checks before you submit.**

| # | Check | How |
|---|---|---|
| 1 | Is it actually IEEE/Springer/ACM sponsored? | Search the venue on the sponsor's **own** conference-search site. The organiser's website claiming "IEEE Xplore indexed" is not evidence — sponsorship is recorded by the sponsor |
| 2 | Have past editions actually appeared in Xplore / Scopus / SpringerLink? | Find last year's proceedings in the index yourself. No past proceedings = no evidence of future indexing |
| 3 | Is the technical programme committee real and named? | Look up three PC members. Real people, real affiliations, real publication records in this area |
| 4 | Is the review timeline plausible? | Genuine peer review takes 4–10 weeks. "Notification within 72 hours" means no review happened |
| 5 | Does it exist on Scopus's discontinued-sources list? | Check the current Scopus source list; conference series do get delisted |

**Red flags:** unsolicited email invitation; fee quoted before acceptance;
enormous topical scope ("Computing, Management, Agriculture and Humanities");
publication guaranteed; a hotel-and-tour package more prominent than the CFP.

**Where to look for good candidates:** IEEE conference search filtered to India
and to signal processing / biomedical / computing tracks; the ICMR, MICCAI and
ISBI workshop tracks if you want a genuinely specialist audience; and — ask your
supervisor first — Dr. Kumar will know which venues Sharda's department has
published in and which the university recognises. That single conversation is
worth more than a week of searching.

**Also ask your supervisor:** does your department require a specific indexing
level, and is there a conference-fee budget? Fees of ₹8,000–₹25,000 are typical
and are usually payable only on acceptance, but they are real.

### A note on ambition

A focused critical review with a measured dataset contribution is a legitimate
conference paper, but reviews are second-class citizens at top-tier venues.
Aim at a good Scopus/Xplore-indexed conference — that satisfies Objective 1
cleanly. Save the ambition for Objective 3, where you will have original
experimental results and a much stronger claim.

## 2. Page budget

Most IEEE conferences: **6 pages** including references, sometimes 8, often with
paid extra pages. Confirm the limit before you start cutting.

Current draft is 7 pages; the revision adds roughly 1.5. Plan for a 6-page
target:

| Action | Recovered |
|---|---|
| Drop Fig. 4 (canonical CNN diagram — this audience knows it) | ~0.4 page |
| Compress Section II from ~1 column to one paragraph | ~0.4 page |
| Drop Fig. 5 (timeline duplicates Section VII prose) | ~0.3 page |
| Tighten Section VI-A–VI-D by removing per-study restatement already in Table II | ~0.3 page |
| **Total** | **~1.4 pages** |

Do not cut: the new §IV-C, the new methodology, Table II, Fig. 6 with its
caveat. Those are the paper.

If the venue allows 8 pages, keep Fig. 5 and use the room for a larger Table III.

## 3. Formatting

- Use the **official IEEE conference template** (`\documentclass[conference]{IEEEtran}`,
  or the Word template) — not a template downloaded from the conference's own site
  unless it is the official one.
- US Letter, two columns, 10pt Times.
- Every figure legible at print size and **in greyscale** — check Fig. 6 and any
  coloured distribution plot survives desaturation.
- Figures at ≥300 dpi; vector where possible. The PNGs your `prepare_data`
  pipeline emits are described as publication-quality — confirm the DPI before
  dropping them in.
- Reference style: IEEE numeric, cited in order of first appearance. After
  inserting `[23]`–`[41]`, **re-check that first-appearance order still holds**;
  IEEE requires it and inserting a whole new section usually breaks it.
- Run IEEE PDF eXpress if the conference requires it — do this days before the
  deadline, not on the day.

## 4. Similarity and integrity

- Run a similarity check (Turnitin via the university, or iThenticate if
  available) **before** submission. Target under 15%, with no single source above
  ~3%.
- Review papers naturally attract matches on dataset names and method names.
  That is fine. What is not fine is copied sentences from the papers you review —
  including from their abstracts. Paraphrase everything or quote explicitly.
- **Do not reuse text from your own earlier drafts of the thesis without
  disclosure** if that text has been submitted elsewhere.
- If any figure is adapted from another paper, say "adapted from [n]" and check
  the licence.
- Both authors must approve the final version before submission. Do not submit
  without Dr. Kumar's explicit sign-off — his name is on it.

## 5. Pre-submission checklist

**Content**
- [ ] Title signals the equity/trustworthiness contribution (Finding F11)
- [ ] Abstract states the contribution and one concrete number
- [ ] Contributions paragraph and RQ1–RQ4 in Section I
- [ ] Search protocol, criteria and PRISMA counts in Section III — **real counts**
- [ ] Novelty table vs. prior surveys present
- [ ] §IV-C skin-tone representation, with Table III measured from your own pipeline
- [ ] §VI-E fairness metrics, §VI-F mitigation
- [ ] Data-leakage gap added to §IX
- [ ] Review's own limitations stated (§III-F)
- [ ] Esteva et al. cited in the Introduction

**Consistency (Finding F5)**
- [ ] All nine items in the F5 table resolved
- [ ] Study count identical in abstract, Section III, Table II
- [ ] Every accuracy identical in text, Table II and Fig. 6
- [ ] Fig. 6 caption carries the non-comparability caveat
- [ ] Every reference cited; every citation resolves; order of first appearance correct
- [ ] Every **(verify)** flag in the revision package resolved
- [ ] No `«placeholder»` left anywhere

**Mechanics**
- [ ] Official IEEE template, within page limit
- [ ] Figures legible in greyscale, ≥300 dpi
- [ ] Similarity report acceptable
- [ ] Author names, affiliations, emails correct; ORCID if required
- [ ] Supervisor approved
- [ ] PDF eXpress passed (if required)

## 6. If it comes back with reviews

Reviews are the cheapest expert feedback you will ever get. Handle them like a
professional:

- Write a point-by-point response table: reviewer comment | what you changed |
  where. Every comment gets a response, including ones you disagree with.
- Where you disagree, say so with a reason, politely, and offer a partial
  accommodation. "We respectfully retain X because Y; we have however added Z to
  address the underlying concern."
- Never argue with a reviewer's tone.
- If a reviewer says something is unclear, it is unclear. Rewrite it rather than
  explaining it in the response letter.
- A rejection with substantive reviews is more valuable than an acceptance
  without them. Fix and resubmit elsewhere.

## 7. How this feeds Objectives 2 and 3

Freeze the review at acceptance and treat it as the specification for the rest
of the degree:

| Review section | Becomes |
|---|---|
| §IV-C + Table III | The dataset-selection justification in your methods chapter — why Fitzpatrick17k trains and DDI/PASSION/DermaCon-IN validate |
| §VI-E | The metric set you report; you are now obliged to report every metric you said the field omits |
| §VI-F | The mitigation arms in `configs/fairness/` — each one now has a citation and a reason |
| §IX data-leakage gap | The justification for your image-hash de-duplication pass |
| §IX external-validation gap | The justification for the whole cross-dataset milestone |
| The whole paper | Related work for the journal paper, and Chapter 2 of the thesis |

**The constraint this creates, deliberately:** having published a review that
criticises the field for single-metric reporting, no external validation and no
tone-stratified results, you cannot publish an implementation paper that does
any of those things. Reviewers of Objective 3 will hold you to your own
standard. Your pipeline is already built to meet it — bootstrap intervals,
both tone granularities, cross-dataset deltas — so this costs you nothing and
buys you a coherent, defensible thesis.

That coherence is what an external examiner is actually looking for.
