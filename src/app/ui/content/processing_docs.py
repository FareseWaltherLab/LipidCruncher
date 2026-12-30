"""Data processing pipeline documentation for each format."""

from app.constants import (
    FORMAT_LIPIDSEARCH, FORMAT_MSDIAL, FORMAT_METABOLOMICS_WORKBENCH, FORMAT_GENERIC,
)

PROCESSING_DOCS = {
    FORMAT_LIPIDSEARCH: """
Covers both **LipidSearch 5.0** and **5.2** exports. The delimiter (tab or
comma) is detected automatically — 5.2 exports are tab-delimited despite the
`.csv` extension.

### Reading Intensities

Two export layouts are recognized, and they reach the same place:

| Layout | Intensity columns | What happens |
|--------|-------------------|--------------|
| Flat (5.0, and sample-grouped 5.2) | `MeanArea[s1]`, `MeanArea[s2]`, … | Renamed directly to `intensity[s1]`, `intensity[s2]`, … |
| Condition-grouped **dual-polarity** (5.2) | `OriginalArea[s{condition}-{file}]` | Requires the **Alignment Setting file** (see below) |

#### Dual-polarity exports and the Alignment Setting file

In the condition-grouped 5.2 layout each biological sample was run twice — once
in positive and once in negative mode — and appears as two separate per-file
columns. Nothing in the data file itself says which two files belong to the
same sample, so the **Alignment Setting file is required** and is requested at
upload.

It is used to pair each sample's positive and negative runs; the paired columns
are then summed into a single `intensity[s1..sN]` per sample. Each row of the
export is one identification (one ion, in one polarity), so the sum just fills
that row from the run it was measured in. Samples are renumbered flat in alignment order, and
the conditions and sample counts read from the alignment pre-populate the
experiment setup in the sidebar, with each sample named after its raw file
(e.g. `ID_01.raw` -> `ID_01`).

---

### Data Cleaning Pipeline

| Step | Action |
|------|--------|
| 1. Missing FA Keys | Remove rows without FAKey (except Ch class and `Ch-D*` deuterated standards) |
| 2. Data Type Conversion | Convert intensity columns to numeric (non-numeric → 0) |
| 3. Grade Filtering | Filter by quality grade (**configurable below**) |
| 4. Lipid Name Standardization | Standardize to LIPID MAPS shorthand (`Class chains`) |
| 5. Adduct Matching | A class with its own internal standard is quantified in the standard's adduct (`MainIon`), or in its species' main adduct if most of their signal is in another; its species seen only in other adducts are removed (**configurable below**) |
| 6. Best Peak Selection | One entry per lipid: best grade first, then highest TotalSmpIDRate(%) |
| 7. Column Projection | Keep LipidMolec, ClassKey, CalcMass, BaseRt, TotalGrade, MainIon, FAKey and the intensity columns; drop extended-export extras (`OrgMeanArea[*]`, `MeanHeight[*]`, `MeanConc[*]`, `LipidMolecGroup`, …) |
| 8. Zero Filtering | Remove species failing zero threshold (**configurable below**) |

#### Lipids identified in more than one adduct or mode

A lipid can be identified as several adducts, in one or both polarities (e.g.
PC as `[M+H]+` and as `[M+HCOO]-`), giving rows with the same name. One row is
kept for every sample; the rows' values are **never added**, since the same
lipid's signal differs by an order of magnitude or more between adducts, so a
sum would mean nothing.

**Which row.** Converting a species' signal to a concentration with an internal
standard assumes the two ionise alike, so a class with its own standard in the
export (detected automatically, e.g. `PC 15:0_18:1+D7`) is quantified in the
standard's adduct: for PC with an `[M+H]+` standard, a species' `[M+H]+` row is
used even when another adduct graded better. A species of that class seen
**only** in other adducts is removed by default; **Configure Adducts** can keep
it, on a scale that differs from the standard's.

**When the standard and its species disagree.** A standard's adduct reflects how
the spiked standard was identified, which is not always how its class ionises
(e.g. a PI standard identified only as `[M-H]-` while most PI signal is
`[M+NH4]+`). Matching it would remove most of the class, so when most of a
class's species signal is in another adduct than its standard, the class is
quantified in that **main adduct** instead. The note after cleaning flags these
classes: normalizing them against their standard mixes ion types, so their
concentrations are approximate. To match the standard anyway, choose its adduct
under **Choose the adduct per class**, or normalize the class with another
standard. Classes without a standard of
their own keep each species' best row (best grade, then TotalSmpIDRate(%)). The
standard's adduct is taken from the standards in the export; standards uploaded
as a separate table carry no adduct, so they cannot set one. **Choose the adduct
per class** (under Configure Adducts) overrides this for any class measured in
more than one adduct: a specific adduct, or *Any adduct* for each species' best
row.

What this means for your results: comparing a lipid **across conditions** is
unaffected, since every sample uses the same row. But where a class's species
come from different adducts, species-to-species comparisons inside that class
(composition, proportions, saturation profiles) mix signal scales. After
cleaning, the app lists each class's adduct, the species removed for not
matching their standard, and the classes that still mix adducts; the
`MainIon` column of the final data shows each species' adduct.

---

#### Grade Filtering (Configurable)

LipidSearch assigns quality grades to each identification:

| Grade | Confidence | Default Action |
|-------|------------|----------------|
| A | Highest | Keep |
| B | Good | Keep |
| C | Lower | Keep for LPC/SM only |
| D | Lowest | Remove |

Grades also break ties in step 5: when a lipid has several eligible entries, the
better grade wins, and TotalSmpIDRate(%) only decides between entries of the
same grade.

**Configure in "Configure Grade Filtering" section below.**
""",

    FORMAT_MSDIAL: """
### Data Cleaning Pipeline

| Step | Action |
|------|--------|
| 1. Header Detection | Auto-detect data start row (skip metadata rows) |
| 2. Column Mapping | `Metabolite name` → LipidMolec, `Average Rt(min)` → BaseRt, `Average Mz` → CalcMass |
| 3. ClassKey Inference | Extract class from lipid name (e.g., `Cer 18:1;O2/24:0` → `Cer`) |
| 4. Lipid Name Standardization | Standardize to LIPID MAPS shorthand, normalize hydroxyl (`;2O` → `;O2`) |
| 5. Quality Filtering | Filter by Total Score and/or MS/MS validation (**configurable below**) |
| 6. Data Type Selection | Choose raw or pre-normalized (if both available) |
| 7. Data Type Conversion | Convert intensity to numeric (non-numeric → 0) |
| 8. Smart Deduplication | Keep entry with highest Total Score per lipid |
| 9. Internal Standards | Auto-detect: `(d5)`, `(d7)`, `(d9)`, `ISTD`, `SPLASH` patterns |
| 10. Duplicate Removal | Remove remaining duplicates by LipidMolec |
| 11. Zero Filtering | Remove species failing zero threshold (**configurable below**) |

---

#### Quality Filtering (Configurable)

MS-DIAL provides quality metrics for filtering:

| Preset | Total Score | MS/MS Required | Use Case |
|--------|-------------|----------------|----------|
| Strict | ≥80 | Yes | Publication-ready |
| Moderate | ≥60 | No | Exploratory analysis |
| Permissive | ≥40 | No | Discovery |

**Configure in "Configure Quality Filtering" section below.**
""",

    FORMAT_METABOLOMICS_WORKBENCH: """
### Data Cleaning Pipeline

| Step | Action |
|------|--------|
| 1. Section Extraction | Extract data between `MS_METABOLITE_DATA_START` and `MS_METABOLITE_DATA_END` |
| 2. Header Processing | Row 1 → sample names, Row 2 → conditions |
| 3. Column Standardization | First column → LipidMolec, remaining → `intensity[s1]`, `intensity[s2]`, ... |
| 4. Lipid Name Standardization | Standardize to LIPID MAPS shorthand (`Class chains`) |
| 5. ClassKey Extraction | Extract class from lipid name |
| 6. Data Type Conversion | Convert intensity to numeric (non-numeric → 0) |
| 7. Conditions Storage | Store conditions for experiment setup suggestions |
| 8. Repeated Names | Drop rows repeating a name with identical values; for a name on several rows with different values, sum them or keep the largest, as you choose (**asked below**) |
| 9. Zero Filtering | Remove species failing zero threshold (**configurable below**) |
""",

    FORMAT_GENERIC: """
### Data Cleaning Pipeline

| Step | Action |
|------|--------|
| 1. Column Standardization | First column → LipidMolec, remaining → `intensity[s1]`, `intensity[s2]`, ... |
| 2. Lipid Name Standardization | Standardize to LIPID MAPS shorthand (`Class chains`), normalize hydroxyl |
| 3. ClassKey Extraction | Extract class from lipid name (e.g., `PC 16:0_18:1` → `PC`) |
| 4. Data Type Conversion | Convert intensity to numeric (non-numeric → 0) |
| 5. Invalid Lipid Removal | Remove empty names, single special characters |
| 6. Repeated Names | Drop rows repeating a name with identical values; for a name on several rows with different values, sum them or keep the largest, as you choose (**asked below**) |
| 7. Zero Filtering | Remove species failing zero threshold (**configurable below**) |
"""
}

ZERO_FILTERING_DOCS = """
#### Zero Filtering (Configurable)

Removes lipid species with too many zero/below-detection values:

| Condition Type | Default Threshold | Action |
|----------------|-------------------|--------|
| BQC (if present) | ≥50% zeros | Remove species |
| All non-BQC conditions | ≥75% zeros each | Remove species |

*Thresholds are adjustable in "Configure Zero Filtering" section below.*
"""


def get_processing_docs(data_format: str) -> str:
    """Get processing documentation for a specific format."""
    return PROCESSING_DOCS.get(data_format, PROCESSING_DOCS[FORMAT_GENERIC])
