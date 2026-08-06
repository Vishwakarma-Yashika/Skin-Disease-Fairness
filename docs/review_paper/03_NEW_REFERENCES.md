# New References to Add

Numbered `[23]`–`[41]` continuing the manuscript's existing list. IEEE
conference format.

## Verification discipline — read this first

The **Status** column is my confidence that the bibliographic record is correct
as written:

- **Confirmed** — standard, heavily cited record; I am confident in venue, year
  and identifiers. Still check page numbers against the publisher page.
- **Verify** — I am confident the work exists and is correctly attributed, but
  one or more fields (page range, article number, full author list) needs
  checking.
- **Verify fully** — recent or less-standard record. Confirm authors, venue and
  year from the publisher before citing.

**Do not cite anything from this list you have not opened and read.** A review
paper whose citations do not support the sentences attached to them is worse
than one with fewer citations, and reviewers in this area know these papers well
enough to notice. Every entry below is here because it does real work in a
specific sentence of the revision — read it, then keep it or drop it.

---

## Core: skin-tone representation and its consequences

| # | Reference | Status | Used in |
|---|---|---|---|
| [23] | M. Groh, C. Harris, L. Soenksen, F. Lau, R. Han, A. Kim, A. Koochek, and O. Badri, "Evaluating deep neural networks trained on clinical images in dermatology with the Fitzpatrick 17k dataset," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2021, pp. 1820–1828. | Confirmed | §IV-C, Table III |
| [24] | R. Daneshjou, K. Vodrahalli, R. A. Novoa, M. Jenkins, W. Liang, V. Rotemberg, J. Ko, S. M. Swetter, E. E. Bailey, O. Gevaert, *et al.*, "Disparities in dermatology AI performance on a diverse, curated clinical image set," *Science Advances*, vol. 8, no. 31, eabq6147, 2022. | Confirmed | §IV-C, §IX, §X |
| [25] | D. Wen, S. M. Khan, A. Ji Xu, H. Ibrahim, L. Smith, J. Caballero, L. Zepeda, C. de Blas Perez, A. K. Denniston, X. Liu, and R. N. Matin, "Characteristics of publicly available skin cancer image datasets: a systematic review," *The Lancet Digital Health*, vol. 4, no. 1, pp. e64–e74, 2022. | Confirmed | §IV-C — **the source of your headline bias statistic** |
| [26] | N. M. Kinyanjui, T. Odonga, C. Cintas, N. C. F. Codella, R. Panda, P. Sattigeri, and K. R. Varshney, "Fairness of classifiers across skin tones in dermatology," in *Proc. Medical Image Computing and Computer Assisted Intervention (MICCAI)*, LNCS vol. 12266, 2020, pp. 320–329. | Verify (pages) | §IV-C, §IX |
| [27] | A. S. Adamson and A. Smith, "Machine learning and health care disparities in dermatology," *JAMA Dermatology*, vol. 154, no. 11, pp. 1247–1248, 2018. | Confirmed | §I motivation, §IV-C |
| [28] | PASSION dataset — MICCAI 2024. | **Verify fully** | §IV-C, §X |
| [29] | DermaCon-IN dataset. | **Verify fully** | §IV-C, §X |
| [30] | M. Groh, C. Harris, R. Daneshjou, O. Badri, and A. Koochek, "Towards transparency in dermatology image datasets with skin tone annotations by experts, crowds, and an algorithm," *Proc. ACM on Human-Computer Interaction*, vol. 6, no. CSCW2, 2022. | Verify (article no.) | §IV-C annotation caveat |

**On [28] and [29]:** these are the two entries you must confirm yourself,
because they are also two of your four experimental corpora. Your own configs
mark their metadata schemas "(verify)" — the same download that resolves those
YAML keys gives you the citation. Get the official paper or data descriptor for
each, and if a peer-reviewed record does not exist for DermaCon-IN, cite the
data release directly and say so rather than implying a paper that isn't there.

**On [25] — your headline statistic.** Wen et al. audited 21 open-access skin
cancer datasets totalling 106,950 images and found skin tone documented for only
a small percentage of images, with a very small absolute number recorded as
brown or dark-brown/black skin. **Open the paper and quote the exact figures.**
This one sentence carries more argumentative weight than any other in your
revision; it must be exactly right.

## Fairness measurement

| # | Reference | Status | Used in |
|---|---|---|---|
| [31] | M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2016, pp. 3315–3323. | Confirmed | §VI-E |
| [32] | J. Gardner, C. Brooks, and R. Baker, "Evaluating the fairness of predictive student models through slicing analysis," in *Proc. 9th Int. Conf. Learning Analytics & Knowledge (LAK)*, 2019, pp. 225–234. | Confirmed | §VI-E (ABROCA) |

ABROCA originates in learning analytics, not medical imaging. Say so in one
clause — it shows you know where your tools come from, and it is the honest
framing for a metric your own pipeline treats as first-class.

## Bias mitigation

| # | Reference | Status | Used in |
|---|---|---|---|
| [33] | S. Sagawa, P. W. Koh, T. B. Hashimoto, and P. Liang, "Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2020. | Confirmed | §VI-F — matches `configs/fairness/group_dro.yaml` |
| [34] | C.-Y. Chuang and Y. Mroueh, "Fair mixup: Fairness via interpolation," in *Proc. ICLR*, 2021. | Confirmed | §VI-F — matches `fair_mixup.yaml` |
| [35] | Z. Wang, K. Qinami, I. C. Karakozis, K. Genova, P. Nair, K. Hata, and O. Russakovsky, "Towards fairness in visual recognition: Effective strategies for bias mitigation," in *Proc. IEEE/CVF CVPR*, 2020, pp. 8919–8928. | Confirmed | §VI-F — matches `domain_independent.yaml` |
| [36] | Y. Wu, D. Zeng, X. Xu, Y. Shi, and J. Hu, "FairPrune: Achieving fairness through pruning for dermatological disease diagnosis," in *Proc. MICCAI*, LNCS vol. 13431, 2022, pp. 743–753. | Verify (pages) | §VI-F |
| [37] | S. Du, B. Hers, N. Bayasi, G. Hamarneh, and R. Garbi, "FairDisCo: Fairer AI in dermatology via disentanglement contrastive learning," in *Proc. European Conf. Computer Vision Workshops (ECCVW)*, 2022. | Verify (pages) | §VI-F |

Your `configs/fairness/adversarial.yaml` credits Ganin & Lempitsky and Zhang
et al. If adversarial debiasing keeps its own sentence in §VI-F, add:

> Y. Ganin and V. Lempitsky, "Unsupervised domain adaptation by
> backpropagation," in *Proc. ICML*, 2015, pp. 1180–1189.
>
> B. H. Zhang, B. Lemoine, and M. Mitchell, "Mitigating unwanted biases with
> adversarial learning," in *Proc. AAAI/ACM Conf. AI, Ethics, and Society
> (AIES)*, 2018, pp. 335–340.

Both **Confirmed**. If the page budget is tight, cite [35] plus one of these
rather than all three.

## Explainability (Finding F7)

| # | Reference | Status | Used in |
|---|---|---|---|
| [38] | R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2017, pp. 618–626. | Confirmed | §VI-D, §IX |
| [39] | S. Bach, A. Binder, G. Montavon, F. Klauschen, K.-R. Müller, and W. Samek, "On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance propagation," *PLOS ONE*, vol. 10, no. 7, e0130140, 2015. | Confirmed | §VI-D ([20] uses LRP) |
| [40] | J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, "Sanity checks for saliency maps," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2018. | Confirmed | §IX — supports "explanations must themselves be evaluated" |

[40] is optional but valuable: it lets you make a sharper claim than "few papers
use XAI" — namely that saliency methods can produce plausible-looking maps that
are independent of the model's learned parameters, so an unvalidated overlay is
not evidence of trustworthiness. That is a more sophisticated point than the
current draft makes, and it costs one sentence.

## A notable omission in the current draft

| # | Reference | Status | Why |
|---|---|---|---|
| [41] | A. Esteva, B. Kuprel, R. A. Novoa, J. Ko, S. M. Swetter, H. M. Blau, and S. Thrun, "Dermatologist-level classification of skin cancer with deep neural networks," *Nature*, vol. 542, no. 7639, pp. 115–118, 2017. | Confirmed | The paper that started this field |

It falls outside your 2019–2026 window, which is a legitimate reason not to
*review* it — but the Introduction claims deep learning "in several studies
approaches that of expert dermatologists" without citing the study that
established the claim. Cite it as background in Section I. Its absence from a
dermatology deep-learning review is conspicuous.

---

## BibTeX

```bibtex
@inproceedings{groh2021fitzpatrick17k,
  author    = {Groh, Matthew and Harris, Caleb and Soenksen, Luis and Lau, Felix and
               Han, Rachel and Kim, Aerin and Koochek, Arash and Badri, Omar},
  title     = {Evaluating Deep Neural Networks Trained on Clinical Images in
               Dermatology with the {Fitzpatrick} 17k Dataset},
  booktitle = {Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {1820--1828},
  year      = {2021}
}

@article{daneshjou2022ddi,
  author  = {Daneshjou, Roxana and Vodrahalli, Kailas and Novoa, Roberto A. and
             Jenkins, Melissa and Liang, Weixin and Rotemberg, Veronica and Ko, Justin and
             Swetter, Susan M. and Bailey, Elizabeth E. and Gevaert, Olivier and others},
  title   = {Disparities in Dermatology {AI} Performance on a Diverse, Curated Clinical Image Set},
  journal = {Science Advances},
  volume  = {8},
  number  = {31},
  pages   = {eabq6147},
  year    = {2022}
}

@article{wen2022datasets,
  author  = {Wen, David and Khan, Saad M. and Ji Xu, Antonia and Ibrahim, Hussein and
             Smith, Luke and Caballero, Jose and Zepeda, Luis and de Blas Perez, Carlos and
             Denniston, Alastair K. and Liu, Xiaoxuan and Matin, Rubeta N.},
  title   = {Characteristics of Publicly Available Skin Cancer Image Datasets: A Systematic Review},
  journal = {The Lancet Digital Health},
  volume  = {4},
  number  = {1},
  pages   = {e64--e74},
  year    = {2022}
}

@inproceedings{kinyanjui2020fairness,
  author    = {Kinyanjui, Newton M. and Odonga, Timothy and Cintas, Celia and
               Codella, Noel C. F. and Panda, Rameswar and Sattigeri, Prasanna and
               Varshney, Kush R.},
  title     = {Fairness of Classifiers Across Skin Tones in Dermatology},
  booktitle = {Proc. MICCAI},
  series    = {LNCS},
  volume    = {12266},
  pages     = {320--329},
  year      = {2020}
}

@article{adamson2018disparities,
  author  = {Adamson, Adewole S. and Smith, Avery},
  title   = {Machine Learning and Health Care Disparities in Dermatology},
  journal = {JAMA Dermatology},
  volume  = {154},
  number  = {11},
  pages   = {1247--1248},
  year    = {2018}
}

@article{groh2022transparency,
  author  = {Groh, Matthew and Harris, Caleb and Daneshjou, Roxana and
             Badri, Omar and Koochek, Arash},
  title   = {Towards Transparency in Dermatology Image Datasets with Skin Tone
             Annotations by Experts, Crowds, and an Algorithm},
  journal = {Proc. ACM on Human-Computer Interaction},
  volume  = {6},
  number  = {CSCW2},
  year    = {2022}
}

@inproceedings{hardt2016equality,
  author    = {Hardt, Moritz and Price, Eric and Srebro, Nathan},
  title     = {Equality of Opportunity in Supervised Learning},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  pages     = {3315--3323},
  year      = {2016}
}

@inproceedings{gardner2019abroca,
  author    = {Gardner, Josh and Brooks, Christopher and Baker, Ryan},
  title     = {Evaluating the Fairness of Predictive Student Models Through Slicing Analysis},
  booktitle = {Proc. 9th Int. Conf. Learning Analytics \& Knowledge (LAK)},
  pages     = {225--234},
  year      = {2019}
}

@inproceedings{sagawa2020groupdro,
  author    = {Sagawa, Shiori and Koh, Pang Wei and Hashimoto, Tatsunori B. and Liang, Percy},
  title     = {Distributionally Robust Neural Networks for Group Shifts: On the
               Importance of Regularization for Worst-Case Generalization},
  booktitle = {Proc. Int. Conf. Learning Representations (ICLR)},
  year      = {2020}
}

@inproceedings{chuang2021fairmixup,
  author    = {Chuang, Ching-Yao and Mroueh, Youssef},
  title     = {Fair Mixup: Fairness via Interpolation},
  booktitle = {Proc. Int. Conf. Learning Representations (ICLR)},
  year      = {2021}
}

@inproceedings{wang2020fairness,
  author    = {Wang, Zeyu and Qinami, Klint and Karakozis, Ioannis Christos and
               Genova, Kyle and Nair, Prem and Hata, Kenji and Russakovsky, Olga},
  title     = {Towards Fairness in Visual Recognition: Effective Strategies for Bias Mitigation},
  booktitle = {Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)},
  pages     = {8919--8928},
  year      = {2020}
}

@inproceedings{wu2022fairprune,
  author    = {Wu, Yawen and Zeng, Dewen and Xu, Xiaowei and Shi, Yiyu and Hu, Jingtong},
  title     = {{FairPrune}: Achieving Fairness Through Pruning for Dermatological Disease Diagnosis},
  booktitle = {Proc. MICCAI},
  series    = {LNCS},
  volume    = {13431},
  pages     = {743--753},
  year      = {2022}
}

@inproceedings{du2022fairdisco,
  author    = {Du, Siyi and Hers, Ben and Bayasi, Nourhan and Hamarneh, Ghassan and Garbi, Rafeef},
  title     = {{FairDisCo}: Fairer {AI} in Dermatology via Disentanglement Contrastive Learning},
  booktitle = {Proc. European Conf. Computer Vision Workshops (ECCVW)},
  year      = {2022}
}

@inproceedings{selvaraju2017gradcam,
  author    = {Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and
               Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  title     = {{Grad-CAM}: Visual Explanations from Deep Networks via Gradient-Based Localization},
  booktitle = {Proc. IEEE Int. Conf. Computer Vision (ICCV)},
  pages     = {618--626},
  year      = {2017}
}

@article{bach2015lrp,
  author  = {Bach, Sebastian and Binder, Alexander and Montavon, Gr{\'e}goire and
             Klauschen, Frederick and M{\"u}ller, Klaus-Robert and Samek, Wojciech},
  title   = {On Pixel-Wise Explanations for Non-Linear Classifier Decisions by
             Layer-Wise Relevance Propagation},
  journal = {PLOS ONE},
  volume  = {10},
  number  = {7},
  pages   = {e0130140},
  year    = {2015}
}

@inproceedings{adebayo2018sanity,
  author    = {Adebayo, Julius and Gilmer, Justin and Muelly, Michael and
               Goodfellow, Ian and Hardt, Moritz and Kim, Been},
  title     = {Sanity Checks for Saliency Maps},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2018}
}

@article{esteva2017dermatologist,
  author  = {Esteva, Andre and Kuprel, Brett and Novoa, Roberto A. and Ko, Justin and
             Swetter, Susan M. and Blau, Helen M. and Thrun, Sebastian},
  title   = {Dermatologist-Level Classification of Skin Cancer with Deep Neural Networks},
  journal = {Nature},
  volume  = {542},
  number  = {7639},
  pages   = {115--118},
  year    = {2017}
}
```

## Reuse

These entries are also the backbone of the related-work section of your journal
paper (Objective 3). Keep this `.bib` under version control in the repository so
the review paper and the implementation paper cite from one source of truth and
cannot drift apart.
