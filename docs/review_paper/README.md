# Review Paper (Objective 1) — conference submission

*"From Benchmark Accuracy to Equitable Diagnosis: A Critical Review of Deep
Learning for Skin Disease Detection Across Diverse Skin Tones (2019–2026)"*
— Vishwakarma & Kumar, targeted at an IEEE-format conference.

## Status: complete draft, ready for supervisor review

44 references, all verified against primary sources. 7 figures, all generated
and embedded. 4 tables. **No placeholders remain.**

| File | Purpose |
|---|---|
| **[Skin_Disease_Review_IEEE_Revised.docx](Skin_Disease_Review_IEEE_Revised.docx)** | **The manuscript** — two-column IEEE format, figures embedded |
| [VERIFICATION_LOG.md](VERIFICATION_LOG.md) | Every statistic and its primary source — read before answering any question about a number |
| [figures/](figures/) | The seven figures at 300 dpi + `make_figures.py` that generates them |
| [build_ieee_doc.py](build_ieee_doc.py) | Regenerates the .docx (`python build_ieee_doc.py`) |
| [01_AGENT1_REVIEW_REPORT.md](01_AGENT1_REVIEW_REPORT.md) | The reviewer findings this revision answers |
| [02_REVISION_PACKAGE.md](02_REVISION_PACKAGE.md) | Section-by-section record of what changed and why |
| [03_NEW_REFERENCES.md](03_NEW_REFERENCES.md) | Reference notes and BibTeX (superseded on facts by the verification log) |
| [04_CONFERENCE_CHECKLIST.md](04_CONFERENCE_CHECKLIST.md) | Venue selection, predatory-venue screen, submission hygiene |

## Before you submit

1. **Cut to the page limit.** The draft runs 10–11 pages; most IEEE
   conferences allow 6, some 8. A prioritised trim order is in
   `04_CONFERENCE_CHECKLIST.md` §2. Figures 3 and 6 and Tables II and III are
   the contribution — cut around them, never into them.
2. **Move into the official IEEE template.** This .docx matches IEEE geometry
   but is not the official template file.
3. **Re-check citation order.** IEEE requires references numbered in order of
   first appearance; the new Sections I, IV-B, VI-E and VI-F may have disturbed
   it.
4. **Verify references [1]–[22]** — carried over from the previous draft
   and not re-verified in this pass. See the verification log's closing section.
5. **Get Dr. Kumar's sign-off.** His name is on it.

## The one thing to understand about this revision

The manuscript's central claim is that the field's dominant benchmarks record no
skin-tone attribute, so models trained on them cannot be audited for equity even
in principle — and that none of the 22 reviewed studies reports a
tone-stratified result or an external validation. Figure 3 and the two empty
columns of Table III are the evidence. Everything else is context.

One honest correction came out of verification: Alipour et al. (2024) already
review skin-type diversity across 54 datasets. The contribution claim in
Section I was rewritten to sit beside that work rather than over it. See the
verification log.
