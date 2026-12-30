"""
Format Requirements UI Components for LipidCruncher.

This module contains the format-specific documentation displayed
to users when they select a data format.
"""

import streamlit as st

from app.constants import (
    FORMAT_METABOLOMICS_WORKBENCH, FORMAT_LIPIDSEARCH, FORMAT_MSDIAL, FORMAT_GENERIC,
)


# =============================================================================
# Format Requirement Strings
# =============================================================================

METABOLOMICS_WORKBENCH_REQUIREMENTS = """
### 🔬 Metabolomics Workbench Format

**Required Structure:**

| Component | Description |
|-----------|-------------|
| `MS_METABOLITE_DATA_START` | Section start marker |
| Row 1 | Sample names |
| Row 2 | Condition labels (one per sample) |
| Row 3+ | Lipid data (name in first column) |
| `MS_METABOLITE_DATA_END` | Section end marker |

**Example:**
```
MS_METABOLITE_DATA_START
Samples,Sample1,Sample2,Sample3,Sample4
Factors,WT,WT,KO,KO
LPC 16:0,234.5,256.7,189.3,201.4
PE 18:0_20:4,456.7,478.2,390.1,405.6
MS_METABOLITE_DATA_END
```

**✨ Auto-features:**
- Lipid names standardized to LIPID MAPS shorthand: `Class chains` (space-separated, no parentheses)
- Sphingolipid chains separated by `/`, others by `_`
- Hydroxyl notation normalized (`;2O` → `;O2`)
- Phantom chains removed from lyso-species
- Intensity columns created, conditions extracted from `Factors` row
"""

LIPIDSEARCH_REQUIREMENTS = """
### 🔬 LipidSearch Format

Supports both LipidSearch **5.0** and **5.2** exports. The layout is
auto-detected from the columns — you don't pick a version. The delimiter is
detected too, so 5.2's tab-delimited exports upload as-is despite the `.csv`
extension; no conversion needed.

**Required Columns (both layouts):**

| Column | Description |
|--------|-------------|
| `LipidMolec` | Lipid molecule identifier |
| `ClassKey` | Lipid class (e.g., PC, PE, TG) |
| `CalcMass` | Calculated mass |
| `BaseRt` | Retention time |
| `TotalGrade` | Quality grade (A/B/C/D) |
| `TotalSmpIDRate(%)` | Sample identification rate |
| `FAKey` | Fatty acid key |

**Layout A — flat (one column per sample):**
```
LipidMolec | ClassKey | ... | MeanArea[s1] | MeanArea[s2] | ...
```
Each `MeanArea[s*]` is one sample. This is the classic export (files grouped by
biological sample). Nothing extra is needed.

**Layout B — 5.2 dual-polarity (grouped by condition):**
```
LipidMolec | ClassKey | ... | OriginalArea[s1-1] | OriginalArea[s1-2] | ...
```
Here each `OriginalArea[s{condition}-{file}]` is a single raw file, and every
sample was acquired in **both** positive and negative ion mode. LipidCruncher
merges each sample's positive/negative pair into one intensity column.

**📎 Layout B requires the Alignment Setting file.** Export it from LipidSearch
(it lists every raw filename with its sample and condition). When you upload a
dual-polarity dataset, a second uploader appears — the file is **required** so
the correct positive/negative files are paired per sample, and the conditions
and sample names (from the raw filenames) are read from it automatically to
pre-fill your experiment.

**💡 Tip:** Export directly from LipidSearch — column names should match
automatically. For a 5.2 condition-grouped export, also grab the Alignment
Setting file.

---

**Lipid Name Standardization Examples:**

| LipidSearch Output | → Standardized (LIPID MAPS) | Rule Applied |
|--------------------|-----------------------------| -------------|
| `PC(16:0_18:1)` | `PC 16:0_18:1` | Parentheses removed |
| `Cer(d18:1_24:0)` | `Cer d18:1/24:0` | Sphingolipid `/` separator |
| `Cer(d18:1;2O_24:0)` | `Cer d18:1;O2/24:0` | Hydroxyl `;2O` → `;O2` |
| `LPC(20:0_0:0)` | `LPC 20:0` | Phantom chain removed |
| `PC(20:4_16:0)` | `PC 16:0_20:4` | Chains sorted by carbon count |

---

**✨ Auto-features:**
- Lipid names standardized to LIPID MAPS shorthand: `Class chains` (space-separated, no parentheses)
- Sphingolipid chains separated by `/`, others by `_`
- Hydroxyl notation normalized (`;2O` → `;O2`)
- Phantom chains removed from lyso-species (`LPC(20:0_0:0)` → `LPC 20:0`)
- Chains sorted by carbon count, then double bond count (sphingolipids keep positional order)
- `MeanArea[s*]` columns renamed to `intensity[s*]` (flat layout); dual-polarity
  `OriginalArea[s*-*]` pairs merged into one `intensity[s*]` per sample
- Grade-based quality filtering (A/B/C/D per class)
- Internal standards detected: `(d5)`, `(d7)`, `(d9)`, `ISTD`, `SPLASH`
"""

MSDIAL_REQUIREMENTS = """
### 🔬 MS-DIAL Format

**How to Export:** File → Export → Alignment Result → CSV

**Required Columns:**

| Column | Description |
|--------|-------------|
| `Metabolite name` | Lipid identifiers. `Metabolite`, `Name`, `Lipid` and `LipidMolec` are also accepted, but the MS-DIAL default needs no renaming |
| Sample columns | Intensity values — **uniquely named** (duplicates break parsing) |

**Optional Columns** (enable extra features):

| Column | Feature Enabled |
|--------|-----------------|
| `Total score` | Quality filtering (0-100) |
| `MS/MS matched` | MS/MS validation filter |
| `Average Rt(min)` | Retention time plots |
| `Average Mz` | Retention time plots |

---

**📁 File Structure Options:**

**Option A — Raw data only:**
```
[metadata cols...] [sample1] [sample2] ... [sampleN]
```

**Option B — Raw + Pre-normalized:**
```
[metadata cols...] [raw1]...[rawN] [Lipid IS] [norm1]...[normN]
```
The `Lipid IS` column separates raw from normalized data. You'll choose which to use after upload.

---

**⚠️ Important:**
- All sample column names must be **unique** — duplicate names will cause parsing errors
- Sample columns are found by content, not position: **any numeric column that
  MS-DIAL doesn't publish as a standard metadata column is read as a sample**,
  wherever it sits. A custom numeric annotation you added yourself will show up
  as a phantom sample, so remove those before upload. (The `Lipid IS` marker is
  the one positional rule — it separates raw from normalized data.)

---

**Lipid Name Standardization Examples:**

| MS-DIAL Output | → Standardized (LIPID MAPS) | Rule Applied |
|----------------|-----------------------------| -------------|
| `Cer 18:1;2O/24:0` | `Cer 18:1;O2/24:0` | Hydroxyl `;2O` → `;O2` |
| `LPC 20:0_0:0` | `LPC 20:0` | Phantom chain removed |
| `PE 20:4_16:0` | `PE 16:0_20:4` | Chains sorted by carbon count |
| `Cer 24:0_d18:1` | `Cer 24:0/d18:1` | Sphingolipid `_` → `/` |

---

**✨ Auto-features:**
- Lipid names standardized to LIPID MAPS shorthand: `Class chains` (space-separated, no parentheses)
- Sphingolipid chains separated by `/`, others by `_`
- Hydroxyl notation normalized (`;2O` → `;O2`)
- Phantom chains removed from lyso-species
- Chains sorted by carbon count, then double bond count (sphingolipids keep positional order)
- ClassKey inferred from lipid names
- Internal standards detected: `(d5)`, `(d7)`, `(d9)`, `ISTD`, `SPLASH`
- Column mappings reviewable after upload
"""

GENERIC_REQUIREMENTS = """
### 🔬 Generic Format

**Simple structure:**

| Position | Content |
|----------|---------|
| Column 1 | Lipid names |
| Column 2 | *(optional)* Lipid class — see below |
| Any column after the names | *(optional)* Retention time — see below |
| Remaining columns | Sample intensities (one column per sample) |

**Optional class column.** If the second column holds lipid classes rather than
numbers, it is used directly as `ClassKey`. It is recognized either by the
header `ClassKey` or by its content (short, mostly letters, not numeric). Keep
it if you have it — otherwise the class is inferred from the lipid name.

**Optional retention time column.** A column headed `BaseRt`, `RT` or
`Retention time` (any capitalization), in minutes, is kept as each lipid's
retention time instead of being read as a sample. Quality Check then offers the
retention time consistency check, which flags species far from their class's
retention time trend. (The retention time vs. mass plots need a mass column, so
they are shown for LipidSearch and MS-DIAL data only.) A file uploaded before
this rule with a column so named had it read as a sample; it is now read as
retention time, which changes that file's results.

**⚠️ Important:** apart from those optional class and retention time columns,
**every remaining column is read as a sample**, whatever it contains. A stray
metadata column becomes a phantom sample, so remove metadata before upload.

---

**Lipid Name Standardization Examples:**

| Your Format | → Standardized | Rule Applied |
|-------------|----------------|--------------|
| `PC(16:0_18:1)` | `PC 16:0_18:1` | Parentheses removed |
| `Cer(d18:1_24:0)` | `Cer d18:1/24:0` | Sphingolipid `/` separator |
| `Cer d18:1;2O/24:0` | `Cer d18:1;O2/24:0` | Hydroxyl `;2O` → `;O2` |
| `LPC(20:0_0:0)` | `LPC 20:0` | Phantom chain removed |
| `PC(20:4_16:0)` | `PC 16:0_20:4` | Chains sorted by carbon count |

---

**✨ Auto-features:**
- Lipid names standardized to LIPID MAPS shorthand: `Class chains` (space-separated, no parentheses)
- Sphingolipid chains separated by `/`, others by `_`
- Hydroxyl notation normalized (`;2O` → `;O2`)
- ClassKey extracted from lipid names
- Intensity columns renamed to `intensity[s1]`, `intensity[s2]`, ...
- A retention time column renamed to `BaseRt`
"""


# =============================================================================
# Display Functions
# =============================================================================

def display_format_requirements(data_format: str):
    """
    Display format-specific requirements in a collapsible section.

    Args:
        data_format: The selected data format string
    """
    requirements_map = {
        FORMAT_METABOLOMICS_WORKBENCH: METABOLOMICS_WORKBENCH_REQUIREMENTS,
        FORMAT_LIPIDSEARCH: LIPIDSEARCH_REQUIREMENTS,
        FORMAT_MSDIAL: MSDIAL_REQUIREMENTS,
        FORMAT_GENERIC: GENERIC_REQUIREMENTS,
    }

    requirements_text = requirements_map.get(data_format, GENERIC_REQUIREMENTS)

    with st.expander("📋 Data Format Requirements", expanded=False):
        st.markdown(requirements_text)
