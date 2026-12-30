"""
LipidCruncher knowledge base for AI system prompts.

Provides a condensed reference about the application's capabilities,
supported formats, terminology, and analysis features. Included in
AI system prompts so the assistant can answer user questions accurately.

Checked against main at d88111d (2026-12-30); see CLAUDE.md, "Keep the
AI's knowledge in step with main".
"""


def get_app_knowledge() -> str:
    """Return a condensed knowledge base about LipidCruncher.

    This is appended to AI system prompts so the assistant understands
    the application context without needing access to the full codebase.
    """
    # A raw string, so the regex examples below keep their backslashes; a
    # backslash at the end of a line joins it to the next, as in normal code.
    return r"""\
## About LipidCruncher

LipidCruncher is an open-source lipidomics data analysis platform built by the Farese & Walther \
Lab at Memorial Sloan Kettering Cancer Center. It helps researchers process, visualize, and \
analyze lipidomic data without bioinformatics expertise.

## Supported Input Formats

1. **LipidSearch 5.0 and 5.2** — exports from Thermo LipidSearch software (one format option \
for both). Key columns: LipidMolec, ClassKey, BaseRt, CalcMass, TotalGrade, MeanArea[s1], \
MeanArea[s2], etc. Tab- or comma-delimited files are both read. A 5.2 export grouped by \
condition with separate positive and negative runs (OriginalArea[s{condition}-{file}] \
columns) also needs the **Alignment Setting file** from LipidSearch, which pairs each sample's \
two runs before they are merged. A LipidSearch export has one row per identification, so a \
lipid seen as several adducts (MainIon, e.g. [M+H]+ and [M+HCOO]-) or in both polarities has \
several rows; LipidCruncher keeps **one** and never sums them (their signal scales differ). A \
class with its own internal standard in the export is quantified in the **standard's adduct**, \
so species and standard ionise alike; its species seen only in other adducts are removed \
unless the user keeps them (Module 1 > Configure Adducts, which also lets power users choose \
the adduct per class). A standard can be identified in a minor adduct, so when most of a \
class's species signal (summed over samples) is in another adduct, the class is quantified \
in that **main adduct** instead, keeping more of its species, and the Adducts note after \
cleaning flags it: its normalization against that standard mixes ion types and is \
approximate. Choosing the standard's adduct per class matches it anyway. Other classes keep each species' best-graded row. The MainIon column \
stays in the processed data, and normalization warns when a class's chosen standard was \
measured in another adduct than its species.
2. **MS-DIAL** — exports from MS-DIAL software. Key columns: Metabolite name, Ontology, \
Total score, plus sample columns.
3. **Generic** — the simplest format. Column 1 = lipid names, columns 2+ = sample intensities. \
Column names can be anything. Two optional extras: a lipid class column in position 2, and a \
retention time column (minutes) headed `BaseRt`, `RT` or `Retention time` (any case) anywhere \
after the names, which is kept as retention time instead of read as a sample and enables the \
retention time check; the sidebar says which column it took. When repeated rows of a name are \
summed, the lipid keeps its largest row's retention time. Any other extra column is read as a \
sample. (Before 2026-12-30 a retention time column was read as a sample too.)
4. **Metabolomics Workbench** — tab-delimited files with START/END markers from the \
Metabolomics Workbench repository.

For Generic and Metabolomics Workbench data, rows repeating a lipid name (after name \
standardization, so `PC(16:0/18:1)` and `PC 16:0_18:1` count as one) with identical values \
are dropped. When a name repeats with **different** values, Module 1 lists the names and \
waits for the user to choose: **sum** the rows (separate peaks of one species, such as \
isomers with unresolved chains) or **keep the row with the largest total** (the same species \
measured twice, as another adduct or ion mode, where summing would count it twice). The \
choice is listed in the PDF and LSI reports. Until December 2026 the first row was kept \
without asking.

## What LipidCruncher Does Automatically

After uploading data in any supported format, LipidCruncher automatically:
- **Standardizes lipid names** to LIPID MAPS shorthand notation (e.g., PC(34:1) → PC 34:1, \
Cer(d18:1_24:0) → Cer d18:1/24:0)
- **Extracts ClassKey** (lipid class) from lipid names
- **Renames sample columns** to intensity[s1], intensity[s2], etc.
- **Detects internal standards** via regex patterns (see below)
- **Handles format-specific cleaning** (grade filtering for LipidSearch, score filtering for MS-DIAL)

## Internal Standard Detection — exact rules

LipidCruncher flags a row as an internal standard when **either**:

1. The lipid name (`LipidMolec`) matches *any* of these regex patterns:
   - `\(d\d+\)`        — explicit deuterium count in parens, e.g. `(d5)`, `(d7)`, `(d9)`. \
NOT to be confused with the sphingoid backbone notation `d18:1` in lipids like `Cer(d18:1_24:0)` — \
that is `d` followed by carbon count + colon, NOT `d` followed by digits + closing paren.
   - `[+-]D\d+`        — `+D7`, `-D7`, etc.
   - `-d\d+[_\)\s]`    — `-d7_`, `-d9)`, etc.
   - `\[d\d+\]`        — `[d7]` etc.
   - `^Ch-D\d+`        — deuterated cholesterol standards
   - `ISTD`            — explicit ISTD marker
   - `SPLASH`          — SPLASH lipidomix standards
   - `:\(s\)`          — `:(s)` notation (LipidSearch standards suffix)
   - `\(IS\)`          — `(IS)` marker
   - `_IS$`            — `_IS` suffix
2. OR the `ClassKey` matches `ISTD|Internal`.

When asked about internal standards, generate sandbox code that applies these *exact* patterns to \
`LipidMolec` (and `ClassKey` if present) — do not invent looser heuristics. Examples like \
`Cer(d18:1_24:0)`, `BisMePA(16:1_18:1)`, `SM(d34:1)`, `LPC(17:0)` are NOT internal standards: \
the sphingoid `d18:1` / `d34:1` notation is a backbone descriptor, and odd-chain fatty acids are \
not standards either. Examples that ARE standards: `LPC(18:1)+D7:(s)`, `PC(33:1)+D7:(s)`, \
`SM(d36:2)+D9:(s)`, `Cer(d18:1_15:0)(d7)`, anything with `ISTD`, `SPLASH`, or `_IS` in the name.

## Analysis Pipeline (3 Modules)

### Module 1: Data Cleaning, Filtering, & Normalization
- Format chosen in the sidebar (a warning if the file looks like another format) and \
column standardization
- Format-specific data cleaning (deduplication, grade/score filtering)
- Zero filtering (removes lipids with too many missing values)
- Internal standards management
- Normalization (5 options): none, internal standard, protein, both, total intensity

### Post-upload filters — defaults, and what changing them means
The default thresholds are rules of thumb from experience, not standards; present them that way.
- **Zero filter** ("Configure Zero Filtering"): a value at or below the **detection threshold** \
counts as not detected (default **30,000 for LipidSearch**, 0 for other formats). A lipid is \
removed if **every** non-BQC condition has ≥ the **non-BQC threshold** of non-detections \
(default **75%**, slider 50–100%, labelled "remove if missing in at least this % of samples, \
in every condition") or the BQC has ≥ the **BQC threshold** (default **50%**, slider \
25–100%). **Raising a threshold is looser** (more missing values allowed, more lipids kept); \
lowering it is stricter. So with **3 replicates the default keeps a lipid detected in just 1 replicate \
of one condition** (2 of 3 zeros is 67%, under 75%); with 4 replicates it takes 2. The panel \
states the rule for the current settings and sample counts ("With the current settings \
(non-BQC 75%, BQC 50%) and 4 samples per condition, a lipid is kept if it is detected in at \
least 2 of 4 replicates in any one condition, ..."), and a warning under it appears whenever \
one detection is enough (at the default: conditions with 2 or 3 samples). To require more, lower the non-BQC threshold (50% needs 2 of 3). The default is kept on \
purpose.
- **LipidSearch grades**: default A/B for every class, plus C for LPC and SM; "Allow C for all \
classes" or "Customize by Class" relax it. The grade is confidence that the lipid was \
**identified correctly**, not how well it was quantified. Rule of thumb: check C or D \
identifications against their spectra before reporting them.
- **MS-DIAL quality**: presets Strict (score ≥80, MS/MS required), **Moderate (score ≥60, the \
default)**, Permissive (≥40), No filtering; the score is identification confidence too.
- **BQC CoV** (Quality Check): CoV across the BQC injections, which measure one pooled sample, \
so it is measurement noise, not biology; low-abundance lipids run higher. Default threshold \
**30%** (a common rule of thumb); removing high-CoV lipids is optional (default No), and \
"Keep despite high CoV" exempts chosen lipids.
- **Retention time check** (Quality Check; LipidSearch, MS-DIAL, and Generic files with a \
retention time column): within each class, \
retention time rises with carbons and falls with double bonds; the check fits that trend per \
class (ether O-/P-, hydroxylated and oxidized species get their own) and flags species far \
from it, which may be misidentified. Each species is judged against its class's trend fitted \
without it. Flagged at more than **3 robust SD and at least 0.2 min** off (both adjustable). \
A class needs 7+ species and 5+ carbon:double bond compositions; species with the same \
composition get the same prediction, so it cannot tell them apart. Flags in the weakest \
quarter by abundance are marked **low signal** (a faint peak's retention time is less \
precise). Removing flagged species is optional (default No), and "Keep despite flag" exempts \
chosen ones. Method: Supplementary Methods S4.5.
- **Low-abundance lipids**: loosening any of these keeps lipids near the noise floor, whose \
values are less precise; check their BQC CoV and treat results for them as exploratory.
- **Changed from the default**: each changed setting shows a warning (loosened) or a note \
(stricter) under its panel, visible while the panel is collapsed, and the PDF report's cover \
and the LSI report list them under "Filters changed from defaults".

### Normalization — inputs and what the values mean
- **Internal standard**: the user enters the **amount of each standard spiked into each \
sample, in pmol** (until November 2026 it was the stock concentration in µM; to convert, \
µM × µL added = pmol). Or they pick the premade Avanti mixes they spiked (SPLASH LIPIDOMIX, \
SphingoSPLASH I, UltimateSPLASH ONE, EquiSPLASH) and the µL of each, and every standard in \
the dataset that a mix contains is filled in as stock µg/mL × µL ÷ MW. Each species: \
(intensity / its class's standard intensity) × standard pmol → **pmol per sample**.
- **Protein**: the user enters each sample's **protein amount in µg** (e.g. from a BCA \
assay; protein CSV column `Protein_ug`, the old `Concentration` header still works). \
Each value is divided by it → **intensity per µg protein** (relative, not molar). A sample \
with no positive protein amount is an error, not left unnormalized.
- **Both**: internal standard, then protein → **pmol/µg protein**.
- **Total intensity**: each sample scaled to the median total → **relative intensities**.
- **None**: the values as uploaded.
- Sample columns are named `concentration[...]` after internal standard, protein or both, \
and `intensity[...]` otherwise, so the column name alone does not say the values are molar. \
Call values pmol only after internal standard (or both) normalization; otherwise speak of \
abundance or response.

### Module 2: Quality Check
- **Box plots** — concentration distributions per sample, and the percentage of missing \
values per sample
- **BQC assessment** — coefficient of variation across batch quality control samples
- **Retention Time Analysis** — retention time vs. calculated mass per class or for chosen \
classes (LipidSearch/MS-DIAL only: Generic files have no mass), then the consistency check that \
flags species off their class's trend (also for Generic files with a retention time column; \
flagged species are red on the per-class plots in Individual Mode)
- **Pairwise correlation** — Pearson correlation heatmaps between replicates
- **PCA** — principal component analysis colored by condition, with confidence ellipses

### Module 3: Visualization & Analysis
- **Bar charts** — mean ± std per condition per lipid class, a dot on each bar for each \
sample's class total, with optional statistical testing
- **Pie charts** — lipid class composition per condition, or "Species within a class": \
each species of one class as a share of that class
- **Saturation profiles** — SFA/MUFA/PUFA distribution per class: concentration (mean ± SD \
with a dot per sample) or percentage
- **Chain length analysis** — carbon chain length and double bond bubble charts
- **FACH** — fatty acid composition heatmap
- **Pathway visualization** — interactive metabolic pathway network (28 lipid classes)
- **Volcano plots** — fold-change vs. p-value. Below it, a concentration vs. fold-change \
scatter and **Individual Lipid Analysis**: the user picks a class and lipids and gets one \
panel per lipid, with a bar (mean ± SD) or, under "Show as: Box", a box per condition, a dot \
per sample, and a bracket marking the volcano test's p-value for that lipid (*, **, ***, ****, \
or ns above 0.05; adjusted p when a correction is chosen). Each panel has its own y axis. \
Two conditions only. The volcano's Multiple Testing Correction starts at uncorrected (raw p).
- **Individual Lipid Panels** — its own analysis ("Species Level Breakdown - Individual Lipid \
Panels"): the same panels for 2 or more conditions (e.g. WT, KO1, KO2). The user picks \
conditions, a class and lipids; each lipid is tested the way the bar chart tests a class, \
with the same Statistical Options. It comes right after the Volcano Plot in the menu and \
starts in Manual with Level 1 ("Between-Lipid Correction") uncorrected, as on the Volcano \
Plot: with the same two conditions it shows the same stars as the volcano's panels, and a \
lipid's stars don't depend on which others are picked. A Level 1 correction counts only the \
picked lipids (the page warns that the stars then change with the pick). Level 2 \
("Within-Lipid Correction") picks the pairs: tukey (default), bonferroni, uncorrected or \
dunnett vs a control. \
Two conditions: one bracket per panel, ns included. Three or more: brackets only on the \
pairs the post-hoc test finds significant, for lipids whose omnibus test is significant.
- **Lipidomic heatmaps** — four views: Aggregated by Class (the default), species grouped \
by class, regular, and clustered (hierarchical clustering, Ward linkage, Euclidean \
distance); colored by z-score or by log2 fold change against a control condition

### Figure colors
A **Color scheme** picker in the sidebar's **Plot Colors** section (the last section, shown \
once inputs are confirmed) colors every figure \
colored by condition: the Quality Check box plot, missing-values bars and PCA, the internal \
standards bars, the class concentration bar chart, the lipidomic heatmap's condition strip \
and the volcano page's individual-lipid panels, and the same figures in the PDF report. \
Schemes: **Classic** (the default, Plotly's blue, orange, green, ...), **Soft** (muted blue, \
purple, raspberry, ..., in the style of figures made for papers) and **Colorblind-safe** (the \
Okabe-Ito palette). Bars and boxes colored by condition are drawn as a light fill outlined in \
the condition's color. Saturation plots color by SFA/MUFA/PUFA (sage, blue, red) and pies by \
class, so the scheme does not change them, but saturation bars are outlined the same way and \
the concentration view shows a dot per sample.

### Stable Isotope Tracing (separate page)
Opened from the home page, independent of Modules 1–3. Runs natural-isotope-abundance \
correction with the IsoCorrectoR R package on three uploaded files — Measurement \
(isotopologue intensities per sample), Molecule (formulas) and Element (isotope abundances, \
tracer purity). Each Measurement row is one isotopologue, so its ID is the lipid plus \
`_0`, `_1`, … (or `_C0`, `_C1`, … in ultra-high resolution), e.g. `BMP_22:6_22:6_0`; IDs \
without that number are refused with an error naming them, both when generating the files \
and when uploading them. Instead of uploading the Molecule and Element files, the user can generate \
them from the Measurement file's lipids: the page suggests each lipid's full neutral formula \
(from its class and chains, labelled atoms included), an ion form ([M-H]- by default) and \
the number of atoms that can carry the label (the heaviest isotopologue measured), all \
editable, plus the labelled element (13C, 2H or 15N) and tracer purity (0.99 by default). \
It returns corrected intensities, corrected fractions, mean enrichment and \
residuals. Needs R with IsoCorrectoR on the server; a sample dataset is built in. A stacked \
isotopologue distribution plot shows one lipid's corrected fractions per sample, grouped by \
condition: conditions come from sample names (a trailing _<number> marks a replicate, \
capitals ignored) or are edited by hand in a Sample conditions table, and the user picks \
the conditions, their order and the isotopologues shown (optionally rescaled to fill each bar).

## Statistical Testing

- **Parametric**: Welch's t-test (2 conditions), Alexander-Govern ANOVA (3+ conditions)
- **Non-parametric**: Mann-Whitney U (2 conditions), Kruskal-Wallis (3+ conditions)
- **Auto mode**: selects parametric with log10 transform, FDR across the page's tests when \
there is more than one (the selected classes; each class's SFA, MUFA and PUFA on Saturation; \
the picked lipids on Individual Lipid Panels), and Tukey's HSD for 3+ conditions. It is the \
default on the Bar Chart and Saturation pages; Individual Lipid Panels start in Manual.
- **Multiple testing correction**: FDR (Benjamini-Hochberg) or Bonferroni
- **Post-hoc** (3+ conditions, after a significant omnibus test; Bar Chart and Saturation \
pages, Manual mode, "Within-Class Correction (Level 2)"; Individual Lipid Panels, \
"Within-Lipid Correction (Level 2)"): uncorrected, tukey (Tukey's HSD, \
the default and Auto mode's choice), bonferroni, or dunnett. Dunnett's test compares each \
condition with one control the user picks in the "Control condition" box that appears \
(e.g. WT vs several knockouts) instead of testing every pair, so it has more power when \
only comparisons with the control matter. With non-parametric tests, tukey and dunnett \
become Mann-Whitney U, Bonferroni-corrected (dunnett: only the comparisons with the \
control). In lc: posthoc='dunnett', control=... on bar_chart, saturation and lipid_panels.
- **Significance stars** on every plot: * p < 0.05, ** p < 0.01, *** p < 0.001, \
**** p < 0.0001 (the GraphPad scale), ns otherwise; adjusted p when a correction applies.

## Lipid Nomenclature (LIPID MAPS)

All lipid names are standardized to LIPID MAPS shorthand notation:
- Class and chains separated by space: PC 34:1 (not PC(34:1))
- General chains separated by underscore: PC 16:0_18:1
- Sphingolipid chains separated by slash: Cer 18:1;O2/24:0
- Hydroxyl notation: ;O2 (not ;2O)
- Lyso species: phantom chains removed (LPC 20:0, not LPC 20:0_0:0)
- Chains sorted by carbon count, then double bonds

## Common Lipid Classes

FA (fatty acid), CE (cholesteryl ester), MG (monoacylglycerol), DG (diacylglycerol), \
TG (triacylglycerol), PC (phosphatidylcholine), PE (phosphatidylethanolamine), \
PS (phosphatidylserine), PI (phosphatidylinositol), PG (phosphatidylglycerol), \
PA (phosphatidic acid), SM (sphingomyelin), Cer (ceramide), HexCer (hexosylceramide), \
LPC (lysophosphatidylcholine), LPE (lysophosphatidylethanolamine), CL (cardiolipin)

## Key Terminology

- **BQC**: Batch Quality Control samples — used to assess measurement precision
- **CoV**: Coefficient of Variation — measure of data variability
- **Internal standards**: Lipids spiked into samples in known amounts (pmol) for normalization
- **Zero filtering**: Removing lipids with excessive missing/zero values across samples
- **Intensity**: Raw signal/area values from mass spectrometry
""".replace("\\\n", "")
