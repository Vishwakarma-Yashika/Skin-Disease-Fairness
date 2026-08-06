"""Build the revised review paper as a two-column IEEE-conference .docx.

Every statistic in the manuscript is traceable to a primary source; see
VERIFICATION_LOG.md. Figures are produced by figures/make_figures.py.

Run:  python build_ieee_doc.py
"""

import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "Skin_Disease_Review_IEEE_Revised.docx")
SERIF = "Times New Roman"
COL_W, FULL_W = 3.4, 7.16

doc = Document()

st = doc.styles["Normal"]
st.font.name = SERIF
st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), SERIF)
pf = st.paragraph_format
pf.space_before = Pt(0)
pf.space_after = Pt(0)
pf.line_spacing = 1.0
pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

sec = doc.sections[0]
sec.page_width = Inches(8.5)
sec.page_height = Inches(11)
sec.top_margin = Inches(0.75)
sec.bottom_margin = Inches(1.0)
sec.left_margin = Inches(0.625)
sec.right_margin = Inches(0.625)


def set_cols(section, num, space_twips=360):
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    col = cols[0] if cols else OxmlElement("w:cols")
    if not cols:
        sectPr.append(col)
    col.set(qn("w:num"), str(num))
    col.set(qn("w:space"), str(space_twips))
    col.set(qn("w:equalWidth"), "1")


set_cols(sec, 1)


def para(text="", size=10, bold=False, italic=False, align="just",
         indent=0.0, before=0, after=0, small_caps=False, color=None,
         keep_with_next=False):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.alignment = {"just": WD_ALIGN_PARAGRAPH.JUSTIFY,
                     "center": WD_ALIGN_PARAGRAPH.CENTER,
                     "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    fmt.first_line_indent = Inches(indent)
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.keep_with_next = keep_with_next
    if text:
        r = p.add_run(text)
        r.font.name = SERIF
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.small_caps = small_caps
        if color:
            r.font.color.rgb = color
    return p


def rich(parts, size=10, align="just", indent=0.0, before=0, after=0):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.alignment = {"just": WD_ALIGN_PARAGRAPH.JUSTIFY,
                     "center": WD_ALIGN_PARAGRAPH.CENTER,
                     "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    fmt.first_line_indent = Inches(indent)
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    for text, b, i in parts:
        r = p.add_run(text)
        r.font.name = SERIF
        r.font.size = Pt(size)
        r.bold = b
        r.italic = i
    return p


def heading(text):
    para(text, size=10, align="center", before=12, after=4,
         small_caps=True, keep_with_next=True)


def subheading(text):
    para(text, size=10, italic=True, align="left", before=8, after=2,
         keep_with_next=True)


def body(text, first=True):
    para(text, indent=0.2 if first else 0.0)


def figure(filename, caption, width):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIGDIR, filename), width=Inches(width))
    para(caption, size=8, align="just", after=8)


def caption_above(text):
    para(text, size=8, align="center", before=6, after=2, keep_with_next=True)


def table_note(text):
    para(text, size=7.5, italic=True, align="left", before=2, after=8)


def make_table(rows, widths=None, font=7.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER if ri == 0
                else WD_ALIGN_PARAGRAPH.LEFT)
            r = p.add_run(str(val))
            r.font.name = SERIF
            r.font.size = Pt(font)
            r.bold = ri == 0
            if str(val).startswith("[FILL"):
                r.font.color.rgb = RGBColor(0x99, 0x00, 0x00)
                r.bold = True
    if widths:
        for ci, w in enumerate(widths):
            for row in t.rows:
                row.cells[ci].width = Inches(w)
    return t


def fullwidth_start():
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, 1)
    return s


def fullwidth_end():
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, 2)
    return s


# =========================================================== TITLE BLOCK
para("From Benchmark Accuracy to Equitable Diagnosis: A Critical Review of "
     "Deep Learning for Skin Disease Detection Across Diverse Skin Tones "
     "(2019–2026)", size=20, align="center", after=10)

for name, mail in (("Yashika Kumari Vishwakarma",
                    "yashikakumarivishwakarma@gmail.com"),
                   ("Dr. Dharmendra Kumar", "dharmendra.kumar6@sharda.ac.in")):
    para(name, size=11, align="center")
    para("Department of Computer Science and Engineering", size=10,
         italic=True, align="center")
    para("Sharda University, Greater Noida, India", size=10, italic=True,
         align="center")
    para(mail, size=10, italic=True, align="center", after=8)

para("", after=4)
s2 = doc.add_section(WD_SECTION.CONTINUOUS)
set_cols(s2, 2)

# =========================================================== ABSTRACT
rich([
    ("Abstract—", True, True),
    ("Skin diseases are among the most common human illnesses worldwide, yet "
     "expert dermatological diagnosis remains costly, subjective, and "
     "inaccessible in many regions. Deep learning—particularly the "
     "convolutional neural network (CNN) and, more recently, the vision "
     "transformer—has emerged as a powerful tool for automated, "
     "image-based skin disease detection. This paper reviews twenty-two "
     "representative studies published between 2019 and 2026, together with "
     "supporting work on dataset diversity, fairness measurement and bias "
     "mitigation, selected through a documented search protocol. We organise "
     "the literature along six dimensions: datasets and image acquisition, "
     "skin-tone representation, preprocessing and segmentation, model "
     "architectures, comparative performance, and real-world deployment. Our "
     "analysis shows a clear evolution from handcrafted-feature classifiers "
     "and shallow custom CNNs toward transfer learning with deep backbones, "
     "hybrid CNN–classifier pipelines, GAN-augmented ensembles, and "
     "vision-transformer–ConvNeXt hybrids with explainable-AI overlays. "
     "Reported accuracies range from 73% to over 99%, but many high figures "
     "rest on small, class-imbalanced, or duplicated datasets. Critically, we "
     "show that the benchmarks dominating the field—HAM10000, ISIC "
     "2018/2019, PH2 and DermNet—carry no skin-tone annotation "
     "whatsoever, so the equity of models trained on them cannot be audited "
     "even in principle; consistent with this, none of the twenty-two primary "
     "studies reports any performance breakdown across skin tones or any "
     "evaluation on a dataset independent of its training corpus. Published "
     "evidence shows why this matters: models scoring 0.88–0.94 ROC-AUC "
     "on their own benchmarks fall to 0.50–0.57 on darkly pigmented "
     "skin in an independent, tone-balanced clinical set. We argue that the "
     "field's central research gap is therefore not raw accuracy but "
     "clinically trustworthy, equitable, externally validated and deployable "
     "systems, and we outline directions toward tone-annotated datasets, "
     "standardised fairness reporting, bias mitigation, lightweight on-device "
     "models, and interpretable predictions.", True, True),
], size=9, indent=0.2, after=6)

rich([
    ("Index Terms—", True, True),
    ("skin disease detection, deep learning, convolutional neural network, "
     "vision transformer, algorithmic fairness, skin tone, Fitzpatrick scale, "
     "dataset bias, external validation, computer-aided diagnosis.",
     True, True),
], size=9, indent=0.2, after=8)

# =========================================================== I. INTRODUCTION
heading("I.\tIntroduction")

body("Skin is the largest organ of the human body and its diseases are among "
     "the most widespread health problems worldwide, affecting people across "
     "all ages, climates, and skin types. Conditions ranging from benign "
     "eczema, psoriasis, and fungal infections to life-threatening melanoma "
     "share overlapping visual characteristics, which makes accurate diagnosis "
     "difficult even for trained clinicians. Conventional diagnosis relies on "
     "visual inspection by a dermatologist, often followed by dermoscopy and "
     "biopsy—a process that is time-consuming, subjective, dependent on "
     "expert availability, and largely inaccessible in rural and low-resource "
     "regions where the ratio of dermatologists to patients is extremely low.")

body("These limitations have motivated a large body of research on "
     "computer-aided diagnosis (CAD) of skin diseases from digital and "
     "dermoscopic images. Early systems combined classical image-processing "
     "pipelines—segmentation, handcrafted feature extraction, and "
     "shallow classifiers such as support vector machines (SVM) and k-nearest "
     "neighbours (KNN)—with modest datasets. The maturation of deep "
     "learning, and in particular the convolutional neural network (CNN), "
     "transformed the field by learning discriminative features directly from "
     "raw pixels; the demonstration by Esteva et al. [41] that a single CNN "
     "could match board-certified dermatologists on biopsy-proven lesions "
     "established the paradigm that the studies reviewed here extend.")

body("That progress has been accompanied by an under-examined limitation. "
     "Dermatological presentation varies substantially with skin pigmentation, "
     "and the datasets on which these systems are trained and evaluated are "
     "drawn overwhelmingly from light-skinned populations [25], [26]. Adamson "
     "and Smith [27] warned early that a diagnostic aid trained on such data "
     "risks widening rather than narrowing the existing disparity in "
     "dermatological outcomes, and measurement has since borne this out: three "
     "state-of-the-art models that scored between 0.88 and 0.94 ROC-AUC on "
     "their own benchmarks fell to between 0.50 and 0.57 on Fitzpatrick "
     "V–VI skin in an independent, tone-balanced clinical set [24]. A "
     "review that reports accuracy without examining who that accuracy was "
     "measured on therefore gives an incomplete account of the field.")

body("This paper is guided by four questions. RQ1: which datasets, "
     "architectures and preprocessing pipelines dominate automated skin "
     "disease detection, and how have they evolved between 2019 and 2026? "
     "RQ2: to what extent are reported accuracies attributable to dataset "
     "construction rather than to modelling? RQ3: how is skin-tone diversity "
     "represented in the datasets the field relies on, and how many studies "
     "evaluate performance across skin tones? RQ4: which gaps most obstruct "
     "clinical deployment, and what would close them?")

body("Three recent reviews bear on these questions, and we position this work "
     "against them explicitly rather than claiming unoccupied ground. Choy et "
     "al. [42] systematically reviewed 64 clinical deep-learning studies and "
     "found that only 12 of them (18.8%) reported ethnicity or Fitzpatrick "
     "skin type at all. Alipour et al. [43] reviewed skin-type diversity "
     "across 54 publicly available skin lesion datasets and discussed "
     "strategies for addressing under-representation. Debelee [44] surveyed "
     "machine-learning methods for skin lesion classification without "
     "addressing skin tone. The first two establish, respectively, that "
     "reporting is poor and that datasets are skewed; neither examines "
     "model-level disparity, and none of the three reports a fairness metric "
     "such as equalised-odds difference, worst-group accuracy or ABROCA. "
     "Table IV sets out this comparison.")

body("Our contributions are therefore threefold. First, we join two "
     "literatures that have so far been reviewed separately: the "
     "architecture-and-performance literature on skin disease detection, and "
     "the dataset-diversity and algorithmic-fairness literature. Second, we "
     "characterise skin-tone representation concretely rather than by "
     "assertion, reporting the published composition of every principal "
     "dataset and identifying which carry no skin-tone attribute at all and "
     "which carry one but publish no distribution. Third, we extend coverage "
     "through 2026, including transformer–ConvNeXt hybrids and recent "
     "tone-annotated corpora that the reviews above predate, and we report for "
     "every primary study whether it evaluated across skin tones and whether "
     "it validated externally—two columns that prove, in this sample, "
     "to be uniformly empty.")

body("The remainder of the paper is organised as follows. Section II outlines "
     "the common detection pipeline and Section III the review methodology. "
     "Section IV surveys datasets, acquisition and skin-tone representation. "
     "Section V discusses preprocessing and segmentation, and Section VI "
     "analyses architectures, fairness measurement and bias mitigation. "
     "Section VII provides a comparative analysis, Section VIII reviews "
     "deployment, Section IX discusses research gaps, Section X presents "
     "future directions, and Section XI concludes.")

# =========================================================== II. BACKGROUND
heading("II.\tBackground: The Detection Pipeline")

body("Almost every system reviewed here follows a common six-stage pipeline: "
     "image acquisition, preprocessing, segmentation, feature extraction, "
     "classification, and output (Fig. 1). A digital, dermoscopic or "
     "smartphone image is acquired; preprocessing standardises it by resizing, "
     "enhancing contrast, correcting colour, and removing artifacts such as "
     "hair, ruler markings and illumination variation; segmentation isolates "
     "the lesion from surrounding healthy skin. The feature-extraction and "
     "classification stages are where classical machine learning and deep "
     "learning diverge most sharply. In the classical paradigm, handcrafted "
     "descriptors—texture features from the grey-level co-occurrence "
     "matrix (GLCM), local binary patterns (LBP), colour statistics and shape "
     "descriptors—are computed explicitly and passed to a shallow "
     "classifier. In the deep-learning paradigm, a convolutional network "
     "learns hierarchical features directly from pixels and classifies within "
     "the same network. The output stage returns a predicted label, a "
     "probability or risk score, and, in the most advanced systems, an "
     "explanation or a clinical recommendation. Performance is quantified "
     "using overall accuracy, per-class sensitivity, specificity, precision, "
     "F1-score, and the area under the receiver-operating-characteristic curve "
     "(AUC); we report each study's figures in its own terms.")

figure("fig1_pipeline.png",
       "Fig. 1.  The generic six-stage skin disease detection pipeline shared "
       "by the reviewed systems.", COL_W)

# =========================================================== III. METHODOLOGY
heading("III.\tReview Methodology")

subheading("A.  Search Strategy")
body("We searched IEEE Xplore, Scopus, PubMed, ScienceDirect and SpringerLink "
     "for work published between January 2019 and March 2026, supplemented by "
     "backward and forward snowballing from the included studies. Two query "
     "families were used. The first targeted methods: (“skin "
     "disease” OR “skin lesion” OR “skin cancer” OR "
     "dermatolog*) AND (“deep learning” OR “convolutional "
     "neural network” OR CNN OR “vision transformer” OR "
     "“transfer learning”) AND (classification OR detection OR "
     "diagnosis). The second targeted data diversity and equity, a dimension "
     "the first query does not reliably retrieve: (dermatolog* OR “skin "
     "lesion” OR “skin disease”) AND (fairness OR bias OR "
     "“skin tone” OR Fitzpatrick OR disparit* OR equity OR "
     "“under-represent*”).")

subheading("B.  Inclusion and Exclusion Criteria")
body("We included peer-reviewed primary studies and reviews that (i) perform "
     "image-based automated detection, classification or segmentation of skin "
     "conditions, (ii) report at least one quantitative performance measure, "
     "and (iii) are written in English. We excluded work using non-image "
     "modalities exclusively, work reporting no quantitative evaluation, and "
     "extended abstracts. One preprint [8] is retained because it provides a "
     "direct machine-learning versus deep-learning comparison that is "
     "otherwise unrepresented in the sample; it is identified as "
     "non-peer-reviewed wherever it is cited. Supporting works on datasets, "
     "fairness metrics and bias mitigation were admitted where they are "
     "required to interpret the primary studies, and are not counted among the "
     "twenty-two.")

subheading("C.  Nature of the Selection")
body("This is a structured critical review, not an exhaustive systematic "
     "review, and we state that plainly rather than presenting a PRISMA flow "
     "diagram that would imply a completeness we do not claim. The twenty-two "
     "primary studies were selected from the searches above to span the "
     "methodological breadth of the field—classical classifiers, custom "
     "CNNs, transfer learning, hybrid and ensemble models, generative "
     "augmentation, and transformer architectures—across the full "
     "2019–2026 window, with preference given to frequently cited work "
     "and to studies reporting sufficient methodological detail for critical "
     "appraisal. The consequent selection bias is stated in Section III-F.")

subheading("D.  Data Extraction")
body("For each study we extracted the objective and target conditions, model "
     "architecture, dataset and number of classes, preprocessing and "
     "segmentation pipeline, best reported performance metric, whether any "
     "skin-tone or demographic stratification was reported, whether evaluation "
     "was internal or external, and whether a working web, mobile or cloud "
     "system was deployed. Because reported metrics are heterogeneous, we "
     "record figures exactly as published and interpret them in the context of "
     "dataset size and balance rather than ranking studies on a single number.")

subheading("E.  Critical Appraisal")
body("We read reported figures against the construction of the dataset that "
     "produced them. Where a figure appears to be an artifact of that "
     "construction—the perfect accuracy in [1] obtained on a handful of "
     "test images, or the reordered and duplicated dataset in [11]—we "
     "record the caveat alongside the number rather than propagating it "
     "uncritically.")

subheading("F.  Limitations of This Review")
body("Our sample is selective rather than exhaustive and is weighted towards "
     "frequently cited and recent work, so it characterises the field's "
     "methodological practice rather than estimating the prevalence of any "
     "practice within it. We restricted the search to English-language "
     "publications. We did not attempt a meta-analysis, because differing "
     "datasets, class counts and metrics make the reported figures "
     "statistically incommensurable. We did not independently reproduce any "
     "reported result, and where a study reports a figure we consider "
     "unreliable we record the caveat rather than excluding the study.")

# =========================================================== IV. DATASETS
heading("IV.\tDatasets and Image Acquisition")

subheading("A.  Benchmarks in Common Use")
body("The choice of dataset strongly shapes both the reported accuracy and the "
     "real-world validity of a skin disease model. A small number of public "
     "benchmarks dominate, as summarised in Table I. The HAM10000 "
     "(“Human Against Machine”) collection of 10,015 dermoscopic "
     "images across seven pigmented-lesion classes is the most frequently "
     "used; importantly, HAM10000 and the ISIC 2018 Task 3 challenge set are "
     "the same images, so studies citing either are evaluating on one corpus, "
     "and several papers in our sample describe HAM10000 under the name "
     "“ISIC 2018”. The larger ISIC 2019 archive contributes 25,331 "
     "images across eight classes, while PH2 and the DermNet clinical-image "
     "repository provide additional diversity, and the Chinese Xiangya-Derm "
     "collection appears in [12] and [15]. Several studies assembled their own "
     "data: ALEnezi [1] collected roughly one hundred web images, "
     "Akyeramfo-Sam et al. [2] gathered 254 images from clinics in Ghana, and "
     "Muhaba et al. [6] captured 1,880 smartphone images from Ethiopian "
     "hospitals, deliberately targeting darker skin tones that public datasets "
     "under-represent. The 2024–2026 studies broaden this picture with a "
     "27,153-image ten-class Kaggle collection [18], the ISIC 2024 archive "
     "combined with DermQuest [22], and a monkeypox skin-image set [20]. "
     "Fig. 2 shows how often each is used.")

caption_above("TABLE I.  Datasets used in the reviewed studies.")
make_table([
    ["Dataset", "Images", "Cls.", "Tone", "Used in"],
    ["HAM10000 (= ISIC 2018 Task 3)", "10,015", "7", "None",
     "[5],[7]ᵃ,[10],[11],[17],[19],[21]"],
    ["ISIC 2019", "25,331", "8", "None", "[10]"],
    ["ISIC 2024 + DermQuest", "~55,000", "2", "None", "[22]"],
    ["PH2", "200", "3", "None", "[7]"],
    ["DermNet", "subset-dep.", "3–7", "None", "[4],[9],[13]"],
    ["Xiangya-Derm", "subset", "4/2", "None", "[12],[15]"],
    ["Kaggle collection", "~40,000", "12", "None", "[8]"],
    ["Kaggle collection", "27,153", "10", "None", "[18]"],
    ["MSID (monkeypox)", "770", "4", "None", "[20]"],
    ["Self-collected", "100–1,880", "3–5", "None", "[1],[2],[6]"],
], widths=[1.35, 0.72, 0.32, 0.42, 0.69], font=7)
table_note("ᵃ [7] evaluates on a 1,200-image subset of ISIC 2018. "
           "“Tone” = availability of a skin-tone attribute in the "
           "released metadata.")

body("Two observations recur. First, dataset size varies by two orders of "
     "magnitude, and the smallest sets coincide with the highest—and "
     "least trustworthy—reported accuracies. Second, dermoscopic "
     "datasets require specialised equipment, whereas clinical smartphone "
     "images, which are more representative of point-of-care use, are "
     "comparatively scarce and noisier: the corpora that dominate evaluation "
     "are not the corpora that resemble deployment.")

figure("fig2_dataset_usage.png",
       "Fig. 2.  Frequency of dataset usage among the reviewed studies. "
       "HAM10000 and ISIC 2018 Task 3 are counted as one dataset because they "
       "comprise the same images; some studies use more than one dataset.",
       COL_W)

subheading("B.  Skin-Tone Representation")
body("The datasets in Table I differ not only in size but in whether they "
     "permit any assessment of equity at all. HAM10000, ISIC 2018/2019, PH2, "
     "DermNet and Xiangya-Derm—which together account for every "
     "evaluation in this review—record no skin-tone or ethnicity "
     "attribute for their images. A model trained and tested on these corpora "
     "cannot be audited for skin-tone disparity even in principle, "
     "irrespective of the intentions of the investigator. This absence, rather "
     "than a measured imbalance, is the field's primary equity obstacle.")

body("Where auditing has been attempted, the imbalance is severe. Wen et al. "
     "[25] reviewed 21 open-access skin cancer datasets comprising 106,950 "
     "images and found Fitzpatrick skin type recorded for just 2,236 images "
     "(2.1%) and ethnicity for 1,415 (1.3%). Across the three datasets in "
     "which skin type was available in any form (2,436 images), only ten "
     "images were of Fitzpatrick type V and a single image was of type VI; "
     "across the two datasets recording ethnicity (1,585 images), no image "
     "came from a patient of African, Afro-Caribbean or South Asian "
     "background. Estimating tone photometrically rather than from metadata, "
     "Kinyanjui et al. [26] applied individual typology angle analysis to ISIC "
     "and SD-198 and found both concentrated in the lighter categories, with "
     "classifier performance varying across the resulting groups.")

body("Four corpora were constructed to address this. Fitzpatrick17k [23] "
     "annotates 16,577 clinical images, drawn from two dermatology atlases, "
     "with a Fitzpatrick skin type and a diagnosis among 114 conditions; it is "
     "the largest tone-annotated dermatology collection in general use, though "
     "its own distribution remains skewed, with 7,755 images of types "
     "I–II against 2,168 of types V–VI. Its authors further report "
     "that 25 of the 114 conditions have no type VI example at all—a "
     "limitation invisible to any aggregate accuracy figure. The Diverse "
     "Dermatology Images (DDI) set [24] contains 656 biopsy-proven clinical "
     "images from 570 patients, deliberately balanced across three tone bins "
     "(208 images of I–II, 241 of III–IV, 207 of V–VI); its "
     "purpose is diagnostic rather than developmental. PASSION [28] "
     "contributes 4,901 images from 1,653 patients across Madagascar, Guinea, "
     "Malawi and Tanzania, and DermaCon-IN [29] contributes 5,450 images from "
     "approximately 3,000 patients in South India, annotated on both the "
     "Fitzpatrick and Monk scales. Table II summarises the composition of all "
     "of these, and Fig. 3 presents it visually.")

body("Two features of Table II deserve emphasis. The first is the block of "
     "datasets for which no distribution can be given because no attribute "
     "exists. The second is subtler: PASSION and DermaCon-IN were both built "
     "specifically to improve tonal diversity, yet neither publishes a numeric "
     "skin-type distribution, describing their composition only qualitatively. "
     "Collecting diverse data and documenting its diversity are separate acts, "
     "and the second is not yet standard practice even among those performing "
     "the first.")

body("A methodological caveat applies throughout. The Fitzpatrick scale was "
     "devised to describe sun-burning response rather than to classify "
     "appearance in photographs, and expert annotators agree only moderately "
     "when applying it to images [30]; alternative scales such as the Monk "
     "Skin Tone scale have been proposed partly for this reason, and "
     "DermaCon-IN records both. Tone-stratified results should therefore be "
     "read as coarse and annotator-dependent—a reason to report them "
     "with uncertainty intervals, not a reason to omit them.")

# --------------------------------------------- TABLE II + FIG 3 (full width)
fullwidth_start()
caption_above("TABLE II.  Skin-tone representation in the principal "
              "dermatology datasets. Percentages are of the whole dataset.")
make_table([
    ["Dataset", "Images", "Tone attribute", "Light (I–II)",
     "Medium (III–IV)", "Dark (V–VI)", "Unassignable", "Source"],
    ["HAM10000 / ISIC 2018 T3", "10,015", "None", "—", "—",
     "—", "—", "no attribute exists"],
    ["ISIC 2019", "25,331", "None", "—", "—", "—", "—",
     "no attribute exists"],
    ["PH2", "200", "None", "—", "—", "—", "—",
     "no attribute exists"],
    ["DermNet", "subset-dependent", "None", "—", "—", "—",
     "—", "no attribute exists"],
    ["Xiangya-Derm", "subset", "None", "—", "—", "—",
     "—", "no attribute exists"],
    ["Fitzpatrick17k", "16,577", "Fitzpatrick I–VI", "7,755 (46.8%)",
     "6,089 (36.7%)", "2,168 (13.1%)", "565 (3.4%)", "reported in [23]"],
    ["DDI", "656", "Fitzpatrick, binned", "208 (31.7%)", "241 (36.7%)",
     "207 (31.6%)", "—", "reported in [24]"],
    ["PASSION", "4,901", "Fitzpatrick", "not reported numerically",
     "not reported numerically", "not reported numerically", "—",
     "[28] — qualitative only"],
    ["DermaCon-IN", "5,450", "Fitzpatrick + Monk", "not reported numerically",
     "not reported numerically", "not reported numerically", "—",
     "[29] — qualitative only"],
], widths=[1.15, 0.70, 0.98, 0.85, 0.85, 0.85, 0.75, 1.00], font=7)
table_note("Fitzpatrick17k percentages are computed from the counts published "
           "in [23]; that release groups types I–II, III–IV and "
           "V–VI and does not publish per-type counts. DDI is balanced "
           "by design and contains only benign and malignant classes.")

figure("fig4_skin_tone_composition.png",
       "Fig. 3.  Skin-tone composition of the principal dermatology datasets. "
       "The five hatched rows are the benchmarks that account for every "
       "evaluation in this review: none records a skin-tone attribute, so no "
       "equity audit of a model trained on them is possible. Composition data "
       "for Fitzpatrick17k and DDI are as published in [23] and [24].", FULL_W)
fullwidth_end()

# =========================================================== V. PREPROCESSING
heading("V.\tPreprocessing and Segmentation")

body("Before classification, nearly every pipeline applies preprocessing to "
     "standardise inputs and suppress artifacts. Resizing to a fixed input "
     "dimension (commonly 224×224 or 227×227 pixels) is universal, "
     "and contrast enhancement, grayscale conversion and noise filtering are "
     "widespread. A recurring domain-specific challenge is hair occlusion; the "
     "DullRazor technique [7] and morphological Black-Hat transformation with "
     "inpainting [10] remove hair before analysis. Colour-constancy "
     "normalisation, such as the shades-of-grey algorithm in [6], reduces "
     "illumination and device-dependent colour bias—a step with direct "
     "equity relevance, since device and lighting effects are confounded with "
     "apparent skin tone. Data augmentation is used pervasively, and [15] "
     "extends this with a generative adversarial network (GAN) that "
     "synthesises additional training images.")

body("Segmentation receives varied emphasis. Roy et al. [3] compare adaptive "
     "thresholding, edge detection, k-means clustering and morphological "
     "segmentation, concluding that the optimal method differs by disease. "
     "Ahammed et al. [10] propose an automatic Grabcut segmentation driven by "
     "k-means clustering in HSV colour space, while Gautam et al. [13] "
     "introduce a semantic segmentation stage. Many deep-learning pipelines "
     "omit explicit segmentation entirely, relying on the CNN to learn "
     "relevant spatial features. Notably, [10] identifies imperfect automatic "
     "segmentation as its main source of misclassification, underscoring that "
     "segmentation quality remains a bottleneck rather than a solved problem. "
     "Colour-based segmentation is additionally sensitive to pigmentation, so "
     "a method tuned on light skin may not transfer—a dependency none "
     "of the reviewed segmentation studies evaluates.")

# =========================================================== VI. ARCHITECTURES
heading("VI.\tArchitectures and Their Evaluation")

body("The reviewed studies span a spectrum of algorithmic choices, organised "
     "in the taxonomy of Fig. 4: methods divide into classical machine "
     "learning with handcrafted features and deep learning, and within deep "
     "learning they range from custom CNNs to transfer learning, hybrid "
     "CNN–classifier pipelines, GAN-augmented ensembles, and vision "
     "transformers.")

figure("fig3_taxonomy.png",
       "Fig. 4.  Taxonomy of machine-learning and deep-learning methods used "
       "for skin disease detection in the reviewed literature.", COL_W)

subheading("A.  From Handcrafted Features to Custom CNNs")
body("The earliest reviewed works bridge classical machine learning and deep "
     "learning. ALEnezi [1] uses a pretrained AlexNet purely as a feature "
     "extractor and delegates classification to a multiclass SVM, reporting "
     "100% accuracy on a very small self-collected test set—an "
     "illustrative case where a headline figure reflects data scarcity rather "
     "than genuine capability. Purpose-built CNNs soon followed: the "
     "thirteen-layer Derm-NN [4] and the Keras CNN of Rao et al. [5] learn "
     "features end-to-end, achieving 73% on a small DermNet subset and 93.35% "
     "on HAM10000 respectively, while the twenty-one-layer network of Maniraju "
     "et al. [11] reports per-class detection rates of 89–97% on a "
     "reordered HAM10000 set.")

subheading("B.  Transfer Learning with Deep Backbones")
body("Transfer learning became the dominant paradigm as datasets grew. Muhaba "
     "et al. [6] fine-tune MobileNet-v2 and fuse image features with "
     "structured patient information (age, gender, anatomical site, symptoms) "
     "to reach 97.5% multiclass accuracy—one of the few multimodal "
     "approaches in the set. Abunadi and Senan [7] benchmark ResNet-50 and "
     "AlexNet against handcrafted-feature neural networks, and Bose et al. [8] "
     "compare VGG16, GoogLeNet and ResNet50 against SVM, KNN and bagged-tree "
     "ensembles. Strikingly, in both the classical pipelines matched or "
     "exceeded the deep pretrained networks. The explanation is specific "
     "rather than general: both operate on comparatively small and, in [8], "
     "severely class-imbalanced data, a regime in which high-capacity networks "
     "overfit and low-variance classifiers over well-chosen descriptors remain "
     "competitive. The result cautions against assuming deep models are always "
     "superior when data are limited; it does not indicate that feature "
     "engineering is competitive at scale.")

subheading("C.  Hybrid, Ensemble and Transformer Models")
body("Allugunti [9] contrasts a CNN with decision-tree, random-forest and "
     "gradient-boosted-tree baselines for melanoma subtyping, with the CNN "
     "leading at 88.83%. Gautam et al. [13] combine a tuned deep CNN with "
     "semantic segmentation to reach 98.25% on DermNet. Chowdary et al. [15] "
     "build an ensemble of CNNs augmented by GAN-generated data, raising "
     "binary accuracy from roughly 89% to 97%. Akshay et al. [16] integrate a "
     "CNN with a Vision Transformer (ViT) and add explainable-AI overlays "
     "(Grad-CAM [38] and attention maps), though its reported sensitivity of "
     "81.5% shows that transformer models still demand large, well-curated "
     "data to excel.")

subheading("D.  Recent Advances (2024–2026)")
body("The latest literature consolidates these trends into higher-performing "
     "systems. Musthafa et al. [17] optimise a custom CNN with batch "
     "normalisation, dropout and model checkpointing, reaching 97.78% on "
     "HAM10000. Fusion of multiple backbones becomes routine: Alruwaili and "
     "Mohamed [18] run EfficientNet-B0, EfficientNet-B2 and ResNet-50 in "
     "parallel branches and report 99.14% across ten classes of a "
     "27,153-image dataset—the highest accuracy in our set on a large "
     "multi-class benchmark. Vision transformers move from novelty to "
     "workhorse: Halawani et al. [19] fuse an enhanced ViT with DenseNet-169 "
     "(EViT-Dens169) for 97.1% accuracy, 90.8% sensitivity, 99.29% specificity "
     "and 0.952 AUC on ISIC 2018, while Yang et al. [21] ensemble ViT and "
     "EfficientNet variants with multi-scale attention for 95.05%, candidly "
     "reporting that melanoma recall remains low at 0.71. Abbas et al. [20] "
     "pair VGG-16 transfer learning with layer-wise relevance propagation [39] "
     "to classify monkeypox and related eruptions at 93.29%. Finally, Fu and "
     "Guo [22] integrate a ViT branch, a ConvNeXtV2 branch and a pretrained "
     "segmentation module in SkinFormer, achieving 96.8% accuracy, 0.985 AUC "
     "and a 95.6% Dice score for joint segmentation and "
     "benign–malignant classification. Collectively these works confirm "
     "three durable directions—architectural fusion, transformer "
     "adoption and built-in explainability—while still reporting the "
     "familiar caveats around external validation and class imbalance. It is "
     "worth noting that saliency and attention overlays are themselves seldom "
     "validated; Adebayo et al. [40] show that some saliency methods produce "
     "visually plausible maps largely independent of the model's learned "
     "parameters, so an unevaluated overlay is not by itself evidence of "
     "trustworthiness.")

subheading("E.  Evaluating Performance Across Skin Tones")
body("Reporting a single overall accuracy conceals disparity by construction: "
     "a model that is 95% accurate overall may be 97% accurate on the majority "
     "group and 80% on a small minority group, and no aggregate metric will "
     "reveal it. The fairness literature supplies the necessary vocabulary. "
     "Worst-group accuracy reports the level of the least-served group and is "
     "the natural objective when the cost of failure is clinical. "
     "Equal-opportunity difference and equalised-odds difference [31] measure "
     "gaps in sensitivity, and in sensitivity and false-positive rate jointly, "
     "which are the relevant quantities when the positive class is malignancy. "
     "Demographic-parity difference measures the gap in how often the positive "
     "class is predicted at all. The absolute between-ROC-curve area (ABROCA) "
     "[32], introduced in learning analytics, complements a simple AUC gap, "
     "because two groups can share an identical AUC while their ROC curves "
     "cross—in which case the AUC gap is exactly zero and reports no "
     "disparity even though the model, deployed at a single operating "
     "threshold, behaves differently for the two groups.")

body("Two reporting practices matter as much as the choice of metric. First, "
     "group sizes are typically very unequal, so a disparity estimated on a "
     "few dozen darker-skinned images carries far more uncertainty than the "
     "same figure computed on several hundred; disparities should therefore be "
     "reported with confidence intervals. Second, calibration can differ "
     "across groups even when accuracy does not, which affects any system "
     "presenting a risk score to a clinician. None of the twenty-two primary "
     "studies reviewed here reports any of these quantities: performance "
     "across skin tones is not part of the field's current reporting "
     "convention.")

subheading("F.  Mitigating Skin-Tone Bias")
body("Methods for reducing group disparity fall into three families. "
     "Data-level methods rebalance the training distribution by re-weighting "
     "the loss of under-represented (class, group) cells or by group-balanced "
     "resampling; they are simple and architecture-agnostic, but repeat scarce "
     "samples and risk overfitting the smallest cells. Training-level methods "
     "change the objective: group distributionally robust optimisation [33] "
     "minimises the loss of the worst group rather than the average; Fair "
     "Mixup [34] interpolates between samples of different groups and "
     "penalises variation of the output along that path; domain-independent "
     "training [35] fits one classification head per group on a shared "
     "backbone; and adversarial debiasing removes group-predictive information "
     "from the shared representation through a gradient-reversal branch. "
     "FairPrune [36] shows that pruning can serve as a fairness intervention "
     "in dermatological classification, and FairDisCo [37] approaches the same "
     "goal through disentangled contrastive representation learning. Post-hoc "
     "methods adjust thresholds or recalibrate per group after training, which "
     "is attractive when retraining is impractical but requires a group label "
     "at deployment time—rarely available in practice.")

body("Two cautions recur. Disparity can always be reduced by degrading the "
     "majority group, so mitigation must be reported as an "
     "accuracy–disparity trade-off curve rather than a single operating "
     "point. And pigmentation is genuinely diagnostic for some conditions, so "
     "complete group-invariance of the representation is not the correct "
     "objective. None of the twenty-two primary studies applies any of these "
     "methods.")

# =========================================================== VII. COMPARATIVE
heading("VII.\tComparative Analysis")

body("Table III consolidates the twenty-two studies. Chronologically, the "
     "field moves from single custom CNNs and classical classifiers "
     "(2019–2020) toward transfer learning, hybrid pipelines, ensembles "
     "and transformers (2021–2023), and on to multi-backbone fusion, "
     "transformer–ConvNeXt hybrids and explainable models "
     "(2024–2026). Reported accuracy clusters between the high-80s and "
     "high-90s, but the two extremes—the 100% of [1] and the 73% of "
     "[4]—both stem from very small datasets, illustrating that dataset "
     "scale and balance, not architecture alone, drive the numbers. Studies "
     "evaluating on large public benchmarks with proper balancing, such as "
     "[5], [7], [10], [13], [18] and [19], report the most defensible results "
     "in the 93–99% range. Fig. 5 plots these figures; the caveats in "
     "its caption are an essential part of reading it.")

figure("fig5_reported_accuracy.png",
       "Fig. 5.  Best reported accuracy for studies publishing an overall "
       "figure. [1] was obtained on a very small test set; [11] is an average "
       "of per-class detection rates, not an overall accuracy. Values derive "
       "from different datasets, class counts and splits and are not directly "
       "comparable. A dot plot is used in preference to bars because no "
       "meaningful zero baseline exists for this comparison.", COL_W)

body("The two most consistent columns in Table III, however, are the empty "
     "ones. No reviewed study reports a skin-tone-stratified result, and none "
     "evaluates on a dataset independent of the one it trained on. Both "
     "omissions are partly structural: as Table II shows, the benchmarks these "
     "studies use carry no tone attribute, so the first analysis was not "
     "available to them. The second has no such excuse, and its consequence is "
     "measurable. Fig. 6 reproduces the central result of Daneshjou et al. "
     "[24]: three dermatology models with published in-distribution ROC-AUCs "
     "of 0.88 to 0.94 fall to 0.56–0.67 on an independent clinical set, "
     "and to 0.50–0.57 on its Fitzpatrick V–VI subset—the "
     "worst of them indistinguishable from chance. Nothing in an "
     "in-distribution accuracy figure anticipates this.")

figure("fig6_external_validation_drop.png",
       "Fig. 6.  Degradation of three dermatology models under external "
       "validation, after Daneshjou et al. [24]. Each model's published "
       "benchmark ROC-AUC is shown beside its performance on the independent "
       "DDI set overall and on that set's lightest and darkest skin-tone bins. "
       "ModelDerm's benchmark is published as a 0.93–0.94 range; its "
       "midpoint is plotted.", COL_W)

body("A second pattern concerns evaluation discipline. Only a minority of "
     "studies report multiple complementary metrics (accuracy, sensitivity, "
     "specificity, F1, AUC); several report a single accuracy figure, and one "
     "reports internally inconsistent values. This heterogeneity makes "
     "cross-study comparison unreliable and argues for standardised reporting "
     "protocols in future work.")

# ------------------------------------------------ TABLE III + IV (full width)
fullwidth_start()
caption_above("TABLE III.  Summary of the reviewed skin disease detection "
              "studies (2019–2026).")
make_table([
    ["Ref. / Year", "Technique", "Dataset (classes)", "Best metric",
     "Tone-strat. eval.", "Ext. valid.", "Deploy"],
    ["[1] 2019", "AlexNet (CNN) + multiclass SVM",
     "Self-collected ~100 img (3+healthy)", "100%*", "No", "No", "GUI"],
    ["[2] 2019", "CNN (TensorFlow)", "Self-collected 254 img, Ghana (3)",
     "~88%", "No", "No", "Web"],
    ["[3] 2019", "4 segmentation methods (no classifier)", "Unnamed set (4)",
     "SNR only", "No", "No", "–"],
    ["[4] 2020", "Custom 13-layer CNN (Derm-NN)",
     "DermNet 500→3,000 (5)", "73%", "No", "No", "–"],
    ["[5] 2021", "CNN (Keras)", "HAM10000 10,015 (7)", "93.35%", "No", "No",
     "–"],
    ["[6] 2021", "MobileNet-v2 + patient metadata",
     "Self-collected 1,880 (5+healthy)", "97.5%", "No", "No", "Mobile"],
    ["[7] 2021", "ANN/FFNN vs ResNet-50 / AlexNet",
     "ISIC 2018 subset 1,200 + PH2 200 (7/3)", "97.91%", "No", "No",
     "–"],
    ["[8] 2021†", "SVM/KNN/bagged tree vs VGG/GoogLeNet/ResNet",
     "Kaggle ~40,000 (12)", "ML 92.99%; DL 73.31%", "No", "No", "–"],
    ["[9] 2022", "CNN vs DT / RF / GBT", "DermNet 2,475 (3 melanoma)",
     "CNN 88.83%", "No", "No", "–"],
    ["[10] 2022", "Grabcut seg. + SVM/KNN/DT",
     "ISIC 2019 25,331 + HAM10000 (8/7)", "SVM 97%", "No", "No", "–"],
    ["[11] 2022", "Custom 21-layer CNN", "HAM10000 (7)",
     "89–97% (per class)", "No", "No", "Web"],
    ["[12] 2022", "CNN + softmax / transfer", "Xiangya-Derm (4/binary)",
     "87.42%; AUC 0.875", "No", "No", "–"],
    ["[13] 2023", "Custom 10-layer DCNN + semantic seg.",
     "DermNet ~2,000 (7)", "98.25%", "No", "No", "–"],
    ["[14] 2023", "Review of DL skin-cancer methods",
     "HAM10000 / ISIC / PH2 / Dermofit", "n/a (review)", "n/a", "n/a",
     "–"],
    ["[15] 2023", "CNN + GAN ensemble", "Xiangya-Derm 2,656 (binary)", "97%",
     "No", "No", "Cloud"],
    ["[16] 2023", "CNN + Vision Transformer + XAI",
     "ISIC + Dermofit ~10,015 (8)", "Sens. 81.5%", "No", "No", "Mobile"],
    ["[17] 2024", "Optimised CNN + checkpoints", "HAM10000 ~10,015 (7)",
     "97.78%", "No", "No", "–"],
    ["[18] 2025", "EfficientNet-B0/B2 + ResNet-50 fusion",
     "Kaggle 27,153 (10)", "99.14%", "No", "No", "–"],
    ["[19] 2025", "Enhanced ViT + DenseNet-169 fusion",
     "ISIC 2018 10,015 (7)", "97.1%; spec. 99.29%; AUC 0.952", "No", "No",
     "–"],
    ["[20] 2025", "VGG-16 transfer learning + LRP (XAI)",
     "Monkeypox MSID 770 (4)", "93.29%", "No", "No", "–"],
    ["[21] 2025", "ViT + EfficientNet ensemble", "ISIC 2018 / HAM10000 (7)",
     "95.05%", "No", "No", "–"],
    ["[22] 2026", "SkinFormer: ViT + ConvNeXtV2 + seg.",
     "ISIC 2024 + DermQuest ~55k (binary)", "96.8%; Dice 0.956", "No", "No",
     "–"],
], widths=[0.55, 1.62, 1.72, 1.12, 0.62, 0.52, 0.44], font=7)
table_note("* Reported on a very small test set. † Preprint; not "
           "peer-reviewed. “Ext. valid.” = evaluated on a dataset "
           "independent of the training corpus. Every study in the sample "
           "answers “No” to both evaluation columns.")

caption_above("TABLE IV.  Coverage of this review compared with recent reviews "
              "of deep learning in dermatology.")
make_table([
    ["Review", "Period", "Scope reviewed", "Detection model literature",
     "Skin-tone representation", "Fairness metrics", "Bias mitigation"],
    ["Naqvi et al. [14], 2023", "to 2023", "DL skin-cancer methods", "Yes",
     "Mentioned", "No", "No"],
    ["Choy et al. [42], 2023", "2000–2022", "64 clinical DL studies",
     "Yes", "Substantive (reporting rates)", "No", "No"],
    ["Alipour et al. [43], 2024", "to 2024", "54 public lesion datasets",
     "No", "Substantive (dataset composition)", "No", "Substantive"],
    ["Debelee [44], 2023", "~2017–2023", "ML lesion classification",
     "Yes", "No", "No", "No"],
    ["This review", "2019–2026",
     "22 primary studies + supporting works", "Yes",
     "Substantive (composition + availability)", "Yes", "Yes"],
], widths=[1.10, 0.78, 1.25, 0.85, 1.28, 0.80, 0.80], font=7)
table_note("All listed reviews cover reported accuracy; the columns show the "
           "dimensions on which coverage differs. “Substantive” "
           "denotes a dedicated section or a pre-specified extraction outcome, "
           "not a passing remark.")
fullwidth_end()

# =========================================================== VIII. DEPLOYMENT
heading("VIII.\tDeployment: Web, Mobile and Cloud")

body("Translating models into usable tools is essential for clinical impact, "
     "yet deployment remains the exception rather than the rule (Fig. 7). "
     "Web-based systems are demonstrated by Akyeramfo-Sam et al. [2], whose "
     "“medilab-plus” platform lets users upload an image for "
     "classification, and by Maniraju et al. [11]. Mobile deployment appears "
     "in the Android application of Muhaba et al. [6] and in Skin-Vision [16], "
     "which uses TensorFlow Lite for on-device inference. The most complete "
     "system is that of Chowdary et al. [15], which pairs a cloud-hosted "
     "ensemble with a recommendation module suggesting care and precautions "
     "for the predicted condition. The remaining seventeen studies stop at the "
     "experimental prototype stage.")

body("The three realised modes carry distinct trade-offs. Web platforms are "
     "easy to update and require no client-side computation, but depend on "
     "connectivity and raise questions about the privacy of uploaded medical "
     "images. Cloud architectures such as [15] offer scalable computation and "
     "can host large ensembles, yet introduce latency and recurring cost, and "
     "again transmit sensitive data off-device. On-device mobile inference, as "
     "in [6] and [16], best serves the low-resource, low-connectivity settings "
     "that motivate much of this research and keeps images local, but is "
     "constrained by the memory and compute budget of the handset—which "
     "is precisely why lightweight backbones such as MobileNet-v2 recur in "
     "deployed systems. There is a direct equity argument here that the "
     "literature leaves implicit: the populations least served by existing "
     "training data are also those least served by architectures that assume a "
     "datacentre. Across all three modes, the reviewed papers consistently "
     "frame their tools as decision-support aids that recommend consulting a "
     "dermatologist rather than as autonomous diagnostic replacements, an "
     "appropriately cautious stance given the stakes of a missed melanoma.")

figure("fig7_deployment.png",
       "Fig. 7.  Deployment modes across the reviewed studies; most remain "
       "research prototypes.", COL_W)

# =========================================================== IX. DISCUSSION
heading("IX.\tDiscussion: Challenges and Research Gaps")

body("Deep learning has clearly become the default approach for automated skin "
     "disease detection, and reported accuracies are high enough to suggest "
     "real clinical potential. Our analysis nonetheless surfaces six "
     "persistent gaps that temper this optimism.")

body("First, data limitations dominate. Many datasets are small and "
     "class-imbalanced, and—as [1] and [11] illustrate through tiny "
     "test sets and image duplication—prone to inflating accuracy.")

body("Second, skin-tone bias is both pervasive and, in most of the field, "
     "unmeasurable. The benchmarks that dominate evaluation carry no tone "
     "attribute, so the reviewed studies could not have reported a "
     "tone-stratified result even had they wished to—and none does. "
     "Where tone has been measured, either photometrically [26] or through "
     "curated annotation [23], [24], the imbalance is large and the "
     "performance consequence is documented [24], [25]. The region-specific "
     "datasets of [2] and [6] partially mitigate this by construction, but "
     "neither reports a stratified analysis. Even among purpose-built diverse "
     "corpora, documentation lags collection: PASSION [28] and DermaCon-IN "
     "[29] publish no numeric tone distribution.")

body("Third, external validation is rare. Most models are evaluated on a "
     "held-out split of a single dataset, with [9] explicitly noting "
     "single-dataset testing as a limitation, so generalisation to new "
     "clinics, devices and populations is unverified. Fig. 6 shows what is at "
     "stake: benchmark ROC-AUCs of 0.88–0.94 became 0.50–0.57 on "
     "darkly pigmented skin in an independent set [24].")

body("Fourth, data leakage is under-acknowledged. Several public collections "
     "contain multiple images of the same lesion or patient—HAM10000 "
     "notably so—and several, including Fitzpatrick17k, release no "
     "patient or lesion identifier at all, which makes grouped splitting "
     "impossible and leaves image-level near-duplicate detection as the only "
     "defence. A random split over such a corpus places near-identical images "
     "in both training and test sets and inflates every reported figure. Few "
     "of the reviewed studies describe their splitting procedure in enough "
     "detail to establish whether this occurred.")

body("Fifth, interpretability, while improving, remains uncommon and largely "
     "unvalidated. Among the earlier works only Skin-Vision [16] incorporated "
     "explainable-AI techniques; the 2024–2026 studies add momentum, "
     "with [20] using layer-wise relevance propagation and attention-based "
     "models [19], [21], [22] offering some spatial interpretability. Yet most "
     "systems provide no explanation, and none evaluates the explanations it "
     "does produce against established sanity checks [40].")

body("Sixth, computational and deployment constraints are seldom addressed, "
     "and evaluation is inconsistent across papers. Deep backbones are "
     "expensive to train and run, which is at odds with the goal of serving "
     "low-resource settings on mobile hardware; and differing datasets, class "
     "counts and metrics complicate every cross-paper comparison. Taken "
     "together, these observations indicate that the field's central research "
     "gap is no longer achieving high accuracy on a benchmark but building "
     "systems that are generalisable, equitable, interpretable and genuinely "
     "deployable.")

# =========================================================== X. FUTURE
heading("X.\tFuture Directions")

body("The highest-priority need is not merely larger datasets but "
     "tone-annotated and tone-documented ones. Diversity that is present in a "
     "corpus but undocumented cannot be used to audit a model, so future "
     "releases should record skin tone—by a documented scale, with "
     "inter-annotator agreement reported [30]—alongside diagnosis, and "
     "should publish the resulting distribution rather than describing it "
     "qualitatively. Existing corpora would benefit greatly from retrospective "
     "annotation.")

body("Second, tone-stratified reporting should become a default. Alongside "
     "overall accuracy, papers should report per-group sensitivity and "
     "specificity, worst-group performance, and a disparity measure such as "
     "equalised-odds difference or ABROCA, each with a confidence interval "
     "reflecting the size of the smallest group. Third, external validation on "
     "an independent, tone-diverse corpus should be expected of any paper "
     "claiming clinical relevance; DDI [24], PASSION [28] and DermaCon-IN [29] "
     "make this feasible today. Bias-mitigation methods [33]–[37] should "
     "then be evaluated as accuracy–disparity trade-off curves rather "
     "than single operating points.")

body("Several modelling directions follow. GAN-based augmentation [15] and "
     "federated learning across institutions can help where centralised "
     "collection of diverse data is difficult. Multimodal models combining "
     "images with patient metadata, as in [6], offer a route to both higher "
     "accuracy and greater clinical relevance. Lightweight and quantised "
     "architectures suited to on-device inference would extend reach to the "
     "low-resource populations these systems are meant to serve. Explainable "
     "AI should become standard rather than exceptional, and the explanations "
     "themselves should be evaluated rather than merely displayed.")

body("Finally, maturation will depend on rigorous validation and responsible "
     "deployment. Prospective, multi-site clinical studies are needed to "
     "establish that reported accuracies hold on new patients, devices and "
     "geographies. Standardised benchmarks and reporting protocols, including "
     "fixed train–test partitions and documented de-duplication, would "
     "make cross-study comparison meaningful and discourage the inflated "
     "figures that small or duplicated datasets produce. Attention to data "
     "privacy, security and regulatory approval is essential once a system "
     "handles real patient images. And human-in-the-loop designs that position "
     "the model as an assistant capable of flagging uncertain cases for expert "
     "review are likely to be both safer and more readily adopted than fully "
     "autonomous systems.")

# =========================================================== XI. CONCLUSION
heading("XI.\tConclusion")

body("This paper reviewed twenty-two studies published between 2019 and 2026 "
     "on machine-learning and deep-learning approaches to skin disease "
     "detection and classification, together with supporting work on dataset "
     "diversity, fairness measurement and bias mitigation. We traced a clear "
     "technological evolution—from handcrafted features and shallow "
     "custom CNNs, through transfer learning with deep pretrained backbones, "
     "to GAN-augmented ensembles, vision transformers and "
     "transformer–ConvNeXt hybrids with explainable-AI "
     "overlays—and consolidated the datasets, preprocessing pipelines, "
     "architectures, performance and deployment strategies that define the "
     "field.")

body("Our central finding is that the field's evaluation practice has not kept "
     "pace with its modelling. Reported accuracies are impressive but are "
     "frequently constrained by small or duplicated datasets, single-dataset "
     "testing, minimal interpretability and scarce real-world deployment. Most "
     "consequentially, the benchmarks on which the field depends carry no "
     "skin-tone annotation, so the equity of models trained on them cannot be "
     "assessed—and not one of the reviewed studies reports how its "
     "model performs across skin tones or how it behaves outside its training "
     "distribution. Published evidence indicates that both omissions matter, "
     "and that they compound: the degradation under external validation is "
     "largest precisely on the skin tones the training data represents least. "
     "Closing that gap requires tone-annotated and tone-documented data, "
     "stratified reporting with uncertainty, external validation on diverse "
     "corpora, and mitigation methods evaluated as trade-offs rather than "
     "single points. Addressing these challenges is the key to transforming "
     "skin disease detection research from high benchmark scores into "
     "trustworthy tools that improve access to dermatological care "
     "worldwide—for every patient, and not only for those the training "
     "data happened to represent.")

# =========================================================== REFERENCES
heading("References")

REFS = [
    "N. S. A. ALEnezi, “A method of skin disease detection using image processing and machine learning,” Procedia Computer Science, vol. 163, pp. 85–92, 2019.",
    "S. Akyeramfo-Sam, A. A. Philip, D. Yeboah, N. C. Nartey, and I. K. Nti, “A web-based skin disease diagnosis using convolutional neural networks,” Int. J. Information Technology and Computer Science, vol. 11, no. 11, pp. 54–60, 2019.",
    "K. Roy, S. S. Chaudhuri, S. Ghosh, S. K. Dutta, P. Chakraborty, and R. Sarkar, “Skin disease detection based on different segmentation techniques,” in Proc. Int. Conf. Opto-Electronics and Applied Optics (Optronix), IEEE, 2019.",
    "T. A. Rimi, N. Sultana, and M. F. A. Foysal, “Derm-NN: Skin diseases detection using convolutional neural network,” in Proc. 4th Int. Conf. Intelligent Computing and Control Systems (ICICCS), IEEE, 2020, pp. 1205–1209.",
    "K. S. Rao, P. S. Yelkar, O. N. Pise, and S. Borde, “Skin disease detection using machine learning,” Int. J. Engineering Research & Technology (IJERT), NTASU-2020 Conf. Proc., vol. 9, no. 3, 2021.",
    "K. A. Muhaba, K. Dese, T. M. Aga, F. T. Zewdu, and G. L. Simegn, “Automatic skin disease diagnosis using deep learning from clinical image and patient information,” Skin Health and Disease, vol. 2, no. 1, e81, 2021.",
    "I. Abunadi and E. M. Senan, “Deep learning and machine learning techniques of diagnosis dermoscopy images for early detection of skin diseases,” Electronics, vol. 10, no. 24, 3158, 2021.",
    "P. Bose, S. K. Bandyopadhyay, A. Bhaumik, and S. Poddar, “Skin disease detection: Machine learning vs. deep learning,” Preprints, 2021, 2021090209. (preprint; not peer-reviewed)",
    "V. R. Allugunti, “A machine learning model for skin disease classification using convolution neural network,” Int. J. Computing, Programming and Database Management, vol. 3, no. 1, pp. 141–147, 2022.",
    "M. Ahammed, M. Al Mamun, and M. S. Uddin, “A machine learning approach for skin disease detection and classification using image segmentation,” Healthcare Analytics, vol. 2, 100122, 2022.",
    "M. Maniraju, R. Adithya, and G. Srilekha, “Recognition of type of skin disease using CNN,” in Proc. 1st Int. Conf. Artificial Intelligence Trends and Pattern Recognition (ICAITPR), IEEE, 2022.",
    "S. Inthiyaz, B. R. Altahan, S. H. Ahammad, V. Rajesh, R. R. Kalangi, et al., “Skin disease detection using deep learning,” Advances in Engineering Software, vol. 175, 103361, 2022.",
    "V. Gautam, N. K. Trivedi, A. Anand, R. Tiwari, A. Zaguia, D. Koundal, and S. Jain, “Early skin disease identification using deep neural network,” Computer Systems Science and Engineering, vol. 44, no. 3, pp. 2259–2275, 2023.",
    "M. Naqvi, S. Q. Gilani, T. Syed, O. Marques, and H.-C. Kim, “Skin cancer detection using deep learning—a review,” Diagnostics, vol. 13, no. 11, 1911, 2023.",
    "N. D. Chowdary, S. Inturi, J. Katta, C. Yashwanth, N. S. H. V. Kanaparthi, and S. Voore, “Skin disease detection and recommendation system using deep learning and cloud computing,” in Proc. 8th Int. Conf. Communication and Electronics Systems (ICCES), IEEE, 2023.",
    "G. Akshay, M. Irfan, S. K. G., and A. Singh, “Skin-Vision: An innovative mobile-based automated skin disease detection application,” in Proc. 21st OITS Int. Conf. Information Technology (OCIT), IEEE, 2023.",
    "M. M. Musthafa, T. R. Mahesh, V. V. Kumar, and S. Guluwadi, “Enhanced skin cancer diagnosis using optimized CNN architecture and checkpoints for automated dermatological lesion classification,” BMC Medical Imaging, vol. 24, no. 201, 2024.",
    "M. Alruwaili and M. Mohamed, “An integrated deep learning model with EfficientNet and ResNet for accurate multi-class skin disease classification,” Diagnostics, vol. 15, no. 5, 551, 2025.",
    "H. T. Halawani, E. M. Senan, Y. Asiri, I. Abunadi, A. M. Mashraqi, and E. A. Alshari, “Enhanced early skin cancer detection through fusion of vision transformer and CNN features using hybrid attention of EViT-Dens169,” Scientific Reports, vol. 15, 34776, 2025.",
    "S. Abbas, F. Ahmed, W. A. Khan, M. Ahmad, M. A. Khan, and T. M. Ghazal, “Intelligent skin disease prediction system using transfer learning and explainable artificial intelligence,” Scientific Reports, vol. 15, 1746, 2025.",
    "G. Yang, S. Luo, and P. Greer, “Boosting skin cancer classification: a multi-scale attention and ensemble approach with vision transformers,” Sensors, vol. 25, no. 8, 2479, 2025.",
    "Y. Fu and C. Guo, “SkinFormer: a hybrid vision transformer and ConvNeXtV2 approach for skin cancer detection and segmentation,” Scientific Reports, vol. 16, 19283, 2026.",
    "M. Groh, C. Harris, L. Soenksen, F. Lau, R. Han, A. Kim, A. Koochek, and O. Badri, “Evaluating deep neural networks trained on clinical images in dermatology with the Fitzpatrick 17k dataset,” in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops (CVPRW), 2021, pp. 1820–1828.",
    "R. Daneshjou, K. Vodrahalli, R. A. Novoa, M. Jenkins, W. Liang, V. Rotemberg, J. Ko, S. M. Swetter, E. E. Bailey, O. Gevaert, et al., “Disparities in dermatology AI performance on a diverse, curated clinical image set,” Science Advances, vol. 8, no. 31, eabq6147, 2022.",
    "D. Wen, S. M. Khan, A. Ji Xu, H. Ibrahim, L. Smith, J. Caballero, L. Zepeda, C. de Blas Perez, A. K. Denniston, X. Liu, and R. N. Matin, “Characteristics of publicly available skin cancer image datasets: a systematic review,” The Lancet Digital Health, vol. 4, no. 1, pp. e64–e74, 2022.",
    "N. M. Kinyanjui, T. Odonga, C. Cintas, N. C. F. Codella, R. Panda, P. Sattigeri, and K. R. Varshney, “Fairness of classifiers across skin tones in dermatology,” in Proc. MICCAI, LNCS vol. 12266, 2020, pp. 320–329.",
    "A. S. Adamson and A. Smith, “Machine learning and health care disparities in dermatology,” JAMA Dermatology, vol. 154, no. 11, pp. 1247–1248, 2018.",
    "P. Gottfrois, F. Gröger, F. H. Andriambololoniaina, L. Amruthalingam, A. Gonzalez-Jimenez, C. Hsu, A. Kessy, S. Lionetti, D. Mavura, W. Ng'ambi, D. F. Ngongonda, M. Pouly, M. F. Rakotoarisaona, F. Rapelanoro Rabenja, I. Traoré, and A. A. Navarini, “PASSION for dermatology: Bridging the diversity gap with pigmented skin images from Sub-Saharan Africa,” in Proc. MICCAI 2024, LNCS vol. 15003, Springer, 2024, pp. 703–712.",
    "S. S. Madarkar, M. Madarkar, M. Venkatesh, D. Bansal, T. Prakash, K. R. Mopuri, Vinaykumar M. V., K. V. L. Sathwika, A. Kasturi, G. D. Raj, P. V. N. Supranitha, and H. Udai, “DermaCon-IN: A multi-concept annotated dermatological image dataset of Indian skin disorders for clinical AI research,” in Proc. 39th Conf. Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track, 2025.",
    "M. Groh, C. Harris, R. Daneshjou, O. Badri, and A. Koochek, “Towards transparency in dermatology image datasets with skin tone annotations by experts, crowds, and an algorithm,” Proc. ACM on Human-Computer Interaction, vol. 6, no. CSCW2, 2022.",
    "M. Hardt, E. Price, and N. Srebro, “Equality of opportunity in supervised learning,” in Advances in Neural Information Processing Systems (NeurIPS), 2016, pp. 3315–3323.",
    "J. Gardner, C. Brooks, and R. Baker, “Evaluating the fairness of predictive student models through slicing analysis,” in Proc. 9th Int. Conf. Learning Analytics & Knowledge (LAK), 2019, pp. 225–234.",
    "S. Sagawa, P. W. Koh, T. B. Hashimoto, and P. Liang, “Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization,” in Proc. Int. Conf. Learning Representations (ICLR), 2020.",
    "C.-Y. Chuang and Y. Mroueh, “Fair mixup: Fairness via interpolation,” in Proc. Int. Conf. Learning Representations (ICLR), 2021.",
    "Z. Wang, K. Qinami, I. C. Karakozis, K. Genova, P. Nair, K. Hata, and O. Russakovsky, “Towards fairness in visual recognition: Effective strategies for bias mitigation,” in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2020, pp. 8919–8928.",
    "Y. Wu, D. Zeng, X. Xu, Y. Shi, and J. Hu, “FairPrune: Achieving fairness through pruning for dermatological disease diagnosis,” in Proc. MICCAI, LNCS vol. 13431, 2022, pp. 743–753.",
    "S. Du, B. Hers, N. Bayasi, G. Hamarneh, and R. Garbi, “FairDisCo: Fairer AI in dermatology via disentanglement contrastive learning,” in Proc. European Conf. Computer Vision Workshops (ECCVW), 2022.",
    "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 618–626.",
    "S. Bach, A. Binder, G. Montavon, F. Klauschen, K.-R. Müller, and W. Samek, “On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance propagation,” PLOS ONE, vol. 10, no. 7, e0130140, 2015.",
    "J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, “Sanity checks for saliency maps,” in Advances in Neural Information Processing Systems (NeurIPS), 2018.",
    "A. Esteva, B. Kuprel, R. A. Novoa, J. Ko, S. M. Swetter, H. M. Blau, and S. Thrun, “Dermatologist-level classification of skin cancer with deep neural networks,” Nature, vol. 542, no. 7639, pp. 115–118, 2017.",
    "S. P. Choy, B. J. Kim, A. Paolino, W. R. Tan, S. M. L. Lim, J. Seo, S. P. Tan, L. Francis, T. Tsakok, M. Simpson, J. N. W. N. Barker, M. D. Lynch, M. S. Corbett, C. H. Smith, and S. K. Mahil, “Systematic review of deep learning image analyses for the diagnosis and monitoring of skin disease,” npj Digital Medicine, vol. 6, 180, 2023.",
    "N. Alipour, T. Burke, and J. Courtney, “Skin type diversity in skin lesion datasets: a review,” Current Dermatology Reports, vol. 13, no. 3, pp. 198–210, 2024.",
    "T. G. Debelee, “Skin lesion classification and detection using machine learning techniques: a systematic review,” Diagnostics, vol. 13, no. 19, 3147, 2023.",
]

for i, ref in enumerate(REFS, start=1):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt.left_indent = Inches(0.22)
    fmt.first_line_indent = Inches(-0.22)
    fmt.space_after = Pt(1)
    r = p.add_run("[%d]\t" % i)
    r.font.name = SERIF
    r.font.size = Pt(8)
    r2 = p.add_run(ref)
    r2.font.name = SERIF
    r2.font.size = Pt(8)

doc.save(OUT)
print("Saved:", OUT)
print("References:", len(REFS))
