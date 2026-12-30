"""
Few-shot examples library for AI chat system prompts.

Each function returns a string of structured input/output examples
for a specific tab. Examples are kept here (not inline in prompts)
for maintainability. Each tab gets ~8-12 examples (~1500 tokens).

All functions return plain strings — no Streamlit, no side effects.
"""


def get_transform_examples() -> str:
    """Few-shot examples for the Transform to Generic tab."""
    return """\
## Few-Shot Examples

### Example 1: Data with extra metadata columns
User: "My data has columns: lipid_name, lipid_class, mass, rt, sample_1, sample_2, sample_3. Transform it."
```python
def transform(df):
    # Keep lipid names (col 1), sample intensities, and the retention
    # time as `RT` (read as retention time, not a sample).
    # Drop other metadata (mass, lipid_class).
    result = pd.DataFrame()
    result['lipid_name'] = df['lipid_name']
    for col in ['sample_1', 'sample_2', 'sample_3']:
        result[col] = pd.to_numeric(df[col], errors='coerce')
    result['RT'] = pd.to_numeric(df['rt'], errors='coerce')
    return result

result_df = transform(df)
```

### Example 2: Data with non-standard layout
User: "Columns: Name (like 'PC(34:1)'), Score, Area_S1, Area_S2. Transform please."
```python
def transform(df):
    result = pd.DataFrame()
    result['Name'] = df['Name']
    sample_cols = [c for c in df.columns if c.startswith('Area_')]
    for col in sample_cols:
        result[col] = pd.to_numeric(df[col], errors='coerce')
    return result

result_df = transform(df)
```

### Example 3: Pivot from long format
User: "My data is in long format with columns: lipid, sample_id, value"
```python
def transform(df):
    # pivot, not pivot_table: a lipid with two rows in one sample (another
    # adduct) raises here instead of being averaged or dropped unseen.
    pivoted = df.pivot(
        index='lipid', columns='sample_id', values='value'
    ).reset_index()
    pivoted.columns.name = None
    return pivoted

result_df = transform(df)
```

### Example 4: Filter by score before transforming
User: "Remove rows where TotalScore < 20, then transform. Lipid names in 'Compound', samples are Intensity_1 through Intensity_6."
```python
def transform(df):
    # Filter by score first
    filtered = df[df['TotalScore'] >= 20].copy()
    # Build Generic format
    result = pd.DataFrame()
    result['Compound'] = filtered['Compound']
    intensity_cols = [c for c in filtered.columns if c.startswith('Intensity_')]
    for col in intensity_cols:
        result[col] = pd.to_numeric(filtered[col], errors='coerce')
    return result

result_df = transform(df)
```

### Example 5: Column 1 is not lipid names
User: "My first column is a numeric ID. Lipid names are in column 'Lipid_Species'. Samples are 'KO_1', 'KO_2', 'WT_1', 'WT_2'."
```python
def transform(df):
    result = pd.DataFrame()
    result['Lipid_Species'] = df['Lipid_Species']
    for col in ['KO_1', 'KO_2', 'WT_1', 'WT_2']:
        result[col] = pd.to_numeric(df[col], errors='coerce')
    return result

result_df = transform(df)
```

### Example 6: Auto-detect sample columns by pattern
User: "Transform my data. Lipid names are in the first column. Sample columns all start with 'Sample_'."
```python
def transform(df):
    result = pd.DataFrame()
    result[df.columns[0]] = df.iloc[:, 0]
    sample_cols = [c for c in df.columns if c.startswith('Sample_')]
    for col in sample_cols:
        result[col] = pd.to_numeric(df[col], errors='coerce')
    return result

result_df = transform(df)
```

### Example 7: Remove duplicates and transform
User: "Some lipid names appear multiple times. Keep the row with the highest mean intensity, then transform."
```python
def transform(df):
    lipid_col = df.columns[0]
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    # Compute mean intensity per row
    df['_mean'] = df[numeric_cols].mean(axis=1)
    # Keep row with highest mean per lipid
    df = df.sort_values('_mean', ascending=False).drop_duplicates(subset=lipid_col, keep='first')
    # Build Generic format
    result = pd.DataFrame()
    result[lipid_col] = df[lipid_col]
    for col in numeric_cols:
        result[col] = pd.to_numeric(df[col], errors='coerce')
    return result.reset_index(drop=True)

result_df = transform(df)
```

### Example 8: Data with condition prefixes in column names
User: "Columns: Lipid, Control_rep1, Control_rep2, Control_rep3, KO_rep1, KO_rep2, KO_rep3, Mass, RT. Transform it."
```python
def transform(df):
    result = pd.DataFrame()
    result['Lipid'] = df['Lipid']
    sample_cols = [c for c in df.columns if '_rep' in c]
    for col in sample_cols:
        result[col] = pd.to_numeric(df[col], errors='coerce')
    result['RT'] = pd.to_numeric(df['RT'], errors='coerce')
    return result

result_df = transform(df)
```
"""


def get_data_questions_examples() -> str:
    """Few-shot examples for the Ask Your Data tab."""
    return """\
## Few-Shot Examples

### Example 1: Simple schema question
User: "How many columns does my data have?"
(No code needed — answer from schema: "Your dataset has 15 columns: ...")

### Example 2: Species count per class
User: "How many lipid species are in each class?"
```python
# lc.class_summary() needs a ClassKey column; an upload may name its class
# column differently (take the name from the schema), or have none.
if 'ClassKey' in df.columns:
    result_df = lc.class_summary()[['ClassKey', 'n_species']]
else:
    result_df = df.groupby('Class').size().reset_index(name='n_species')
result_df.columns = ['Lipid Class', 'Species Count']
```

### Example 3: Missing value analysis
User: "Are there any missing values?"
```python
missing = df.isnull().sum()
missing = missing[missing > 0]
if len(missing) == 0:
    print("No missing values found in your dataset.")
else:
    result_df = missing.reset_index()
    result_df.columns = ['Column', 'Missing Count']
```

### Example 4: Summary statistics
User: "Give me summary statistics for the sample columns"
```python
numeric_cols = df.select_dtypes(include='number').columns.tolist()
result_df = df[numeric_cols].describe().T.reset_index()
result_df.columns = ['Column'] + list(df[numeric_cols].describe().index)
```

### Example 5: Top N most abundant lipids
User: "What are the top 10 most abundant lipids across all samples?"
```python
lipid_col = df.columns[0]
numeric_cols = df.select_dtypes(include='number').columns.tolist()
df['_total'] = df[numeric_cols].sum(axis=1)
top10 = df.nlargest(10, '_total')[[lipid_col, '_total']].copy()
top10.columns = ['Lipid', 'Total Intensity']
result_df = top10.reset_index(drop=True)
```

### Example 6: Sample intensity totals
User: "What is the total intensity per sample?"
```python
numeric_cols = df.select_dtypes(include='number').columns.tolist()
totals = df[numeric_cols].sum()
result_df = totals.reset_index()
result_df.columns = ['Sample', 'Total Intensity']
```

### Example 7: Zero/missing value percentage per sample
User: "What percentage of values are zero or missing in each sample?"
```python
numeric_cols = df.select_dtypes(include='number').columns.tolist()
rows = []
for col in numeric_cols:
    n_total = len(df[col])
    n_zero = (df[col] == 0).sum()
    n_missing = df[col].isnull().sum()
    pct = round((n_zero + n_missing) / n_total * 100, 1)
    rows.append({'Sample': col, 'Zero': n_zero, 'Missing': n_missing, 'Pct': pct})
result_df = pd.DataFrame(rows)
```

### Example 8: Unique lipid classes
User: "What lipid classes are in my data?"
(No code needed if ClassKey is in schema — answer directly: "Your dataset contains X classes: PC, PE, SM, ...")
If no ClassKey column:
```python
lipid_col = df.columns[0]
classes = df[lipid_col].str.extract(r'^([A-Za-z]+)')[0].dropna().unique()
print(f"Found {len(classes)} lipid classes: {', '.join(sorted(classes))}")
```

### Example 9: Pooling conditions, leaving one out
Experiment: Blank, WT, KO-A, KO-B.
User: "Treat KO-A and KO-B as one knockout group, ignore the blank, and tell me which lipids \
differ from WT."
```python
pooled = lc.regroup({'WT': ['WT'], 'KO': ['KO-A', 'KO-B']})  # Blank is in no group: left out
result_df = pooled.compare_species('WT', 'KO')
```
"""


def get_figure_examples() -> str:
    """Few-shot figure examples for the Ask Your Data tab.

    NOTE: LipidCruncher Module 3 already provides bar charts (class-level
    mean ± std), pie charts (class composition), saturation profiles,
    chain length analysis, FACH, pathway diagrams, volcano plots, and
    clustered heatmaps. Examples here focus on custom analyses that
    the built-in pipeline does NOT offer.
    """
    return """\
## Figure Examples

### Example 1: Species count per class
User: "Plot the total number of species in each lipid class"
```python
species_counts = df.groupby('ClassKey').size().reset_index(name='Count')
species_counts = species_counts.sort_values('Count', ascending=False)
fig = px.bar(species_counts, x='ClassKey', y='Count',
             title='Number of Lipid Species per Class',
             color_discrete_sequence=['#1f77b4'])
fig.update_layout(xaxis_title='Lipid Class', yaxis_title='Species Count')
# Pin axis order — DataFrame sort is not enough for categorical bars.
fig.update_xaxes(categoryorder='array',
                 categoryarray=species_counts['ClassKey'].tolist())
```

### Example 2: Top N most abundant individual lipids
User: "Bar chart of the top 15 most abundant lipids by mean concentration"
```python
conc_cols = [c for c in df.columns if c.startswith('concentration[') or c.startswith('intensity[')]
df_plot = df.copy()
df_plot['_mean'] = df_plot[conc_cols].mean(axis=1)
top15 = df_plot.nlargest(15, '_mean')
fig = px.bar(top15, x='LipidMolec', y='_mean',
             title='Top 15 Most Abundant Lipids',
             color_discrete_sequence=['#1f77b4'])
fig.update_layout(xaxis_title='Lipid', yaxis_title='Mean Abundance',
                  xaxis_tickangle=-45)
# Pin axis order — DataFrame sort is not enough for categorical bars.
fig.update_xaxes(categoryorder='array',
                 categoryarray=top15['LipidMolec'].tolist())
```

### Example 3: Scatter plot comparing two samples
User: "Scatter plot of intensity[s1] vs intensity[s2] with a trend line"
```python
fig = px.scatter(df, x='intensity[s1]', y='intensity[s2]',
                 hover_name='LipidMolec', trendline='ols',
                 title='Sample s1 vs s2 Intensities',
                 color_discrete_sequence=['#1f77b4'])
fig.update_layout(xaxis_title='Intensity (s1)', yaxis_title='Intensity (s2)')
```

### Example 4: Distribution of intensities per class (violin)
User: "Violin plot showing the distribution of intensities for each lipid class"
```python
conc_cols = [c for c in df.columns if c.startswith('concentration[') or c.startswith('intensity[')]
df_plot = df.copy()
df_plot['_mean'] = df_plot[conc_cols].mean(axis=1)
fig = px.violin(df_plot, x='ClassKey', y='_mean', box=True, points='outliers',
                title='Intensity Distribution per Lipid Class',
                color_discrete_sequence=['#1f77b4'])
fig.update_layout(xaxis_title='Lipid Class', yaxis_title='Mean Intensity')
```

### Example 5: Bars colored by class — lc.colored_bars
User: "Top 15 most abundant lipids, colored by their lipid class"
```python
# Compute mean intensity and pick top 15
conc_cols = [c for c in df.columns if c.startswith('concentration[') or c.startswith('intensity[')]
df_plot = df.copy()
df_plot['_mean'] = df_plot[conc_cols].mean(axis=1)
top15 = df_plot.nlargest(15, '_mean')

# One evenly spaced bar per row, colored from the row's own ClassKey, in
# the table's order (NOT px.bar(..., color='ClassKey'), whose one trace
# per class spaces the bars unevenly).
fig = lc.colored_bars(top15, x='LipidMolec', y='_mean', color_by='ClassKey').figure
fig.update_layout(title='Top 15 Most Abundant Lipids',
                  xaxis_title='Lipid', yaxis_title='Mean Intensity',
                  xaxis_tickangle=-45, bargap=0.15)
```

### Example 6: Ratio plot between two conditions
User: "Plot the log2 ratio of Control/Treatment mean intensity for each lipid class"
```python
# Use the experiment's actual condition names and sample mappings — do
# NOT hardcode 'KO'/'WT' or sample-number ranges. The condition->samples
# mapping is provided in the Experiment Structure context. If the user
# asks for "log2 ratio between two conditions" without naming them, ask
# which two conditions to compare; otherwise use the names they gave.
condition_a = 'Control'      # numerator of the ratio
condition_b = 'Treatment'    # denominator
samples_a = ['s1', 's2', 's3']  # comes from experiment.individual_samples_list
samples_b = ['s4', 's5', 's6']

cols_a = [f'intensity[{s}]' for s in samples_a]
cols_b = [f'intensity[{s}]' for s in samples_b]
df_plot = df.copy()
df_plot['_a_mean'] = df_plot[cols_a].mean(axis=1)
df_plot['_b_mean'] = df_plot[cols_b].mean(axis=1)
class_ratio = df_plot.groupby('ClassKey')[['_a_mean', '_b_mean']].mean()
class_ratio['log2_ratio'] = np.log2(class_ratio['_a_mean'] / class_ratio['_b_mean'])
class_ratio = class_ratio.reset_index().sort_values('log2_ratio')
fig = px.bar(class_ratio, x='ClassKey', y='log2_ratio',
             title=f'Log2 Fold Change ({condition_a}/{condition_b}) per Lipid Class',
             color='log2_ratio', color_continuous_scale='RdBu_r',
             color_continuous_midpoint=0)
fig.update_layout(xaxis_title='Lipid Class',
                  yaxis_title=f'Log2({condition_a}/{condition_b})')
# Pin axis order — DataFrame sort is not enough for categorical bars.
fig.update_xaxes(categoryorder='array',
                 categoryarray=class_ratio['ClassKey'].tolist())
```

### Example 7: Coefficient of variation across samples
User: "Plot the CV for each lipid across all samples"
```python
conc_cols = [c for c in df.columns if c.startswith('concentration[') or c.startswith('intensity[')]
df_plot = df.copy()
df_plot['CV'] = df_plot[conc_cols].std(axis=1) / df_plot[conc_cols].mean(axis=1) * 100
df_plot = df_plot.sort_values('CV', ascending=False)
fig = px.histogram(df_plot, x='CV', nbins=50,
                   title='Distribution of Coefficient of Variation Across Lipids',
                   color_discrete_sequence=['#1f77b4'])
fig.update_layout(xaxis_title='CV (%)', yaxis_title='Number of Lipids')
```

### Example 8: Class-level intensity comparison (dot plot)
User: "Dot plot comparing mean intensity of each class between two conditions"
```python
# Samples per condition come from the experiment block — never guess
# them from sample numbers.
samples = {'WT': ['s1', 's2', 's3'], 'KO': ['s4', 's5', 's6']}
df_plot = df.copy()
for condition, names in samples.items():
    df_plot[condition] = df_plot[[f'intensity[{s}]' for s in names]].mean(axis=1)
class_means = df_plot.groupby('ClassKey')[list(samples)].mean().reset_index()
melted = class_means.melt(id_vars='ClassKey', var_name='Condition', value_name='Mean Abundance')
# Each condition in the color the user's chosen scheme gives it in the app.
fig = px.scatter(melted, x='ClassKey', y='Mean Abundance', color='Condition',
                 title='Class-Level Abundance: KO vs WT',
                 color_discrete_map=lc.condition_colors())
fig.update_traces(marker_size=12)
fig.update_layout(xaxis_title='Lipid Class', yaxis_title='Mean Abundance')
```

### Example 9: Selected lipids with significance — lc.lipid_distribution
User: "Bar graphs of PC 16:0_18:1 and SM d18:1_16:0, WT vs KO, with the individual points and stars"
```python
# The volcano page's Individual Lipid Analysis: a panel per lipid, mean ± SD
# bars (style='box' for boxes), a dot per sample, and the volcano test's
# significance bracket. Do not redraw this with px.bar and your own t-tests.
fig = lc.lipid_distribution('WT', 'KO', ['PC 16:0_18:1', 'SM d18:1_16:0']).figure
```
"""


def get_lc_questions_examples() -> str:
    """Few-shot examples for the LipidCruncher Questions tab."""
    return """\
## Few-Shot Examples

### Example 1: Normalization methods
User: "What normalization methods does LipidCruncher support?"
Answer: "LipidCruncher offers 5 normalization options: (1) None — use raw intensities, \
(2) Internal standard — normalize each lipid class by a user-assigned internal standard \
(you map each class to a standard; classes without their own standard can use one from \
a structurally similar class, e.g., PS can use a PE standard), \
(3) Protein — divide by each sample's protein amount in µg (e.g. from a BCA assay), giving \
intensity per µg protein, (4) Both — internal standard then protein, giving pmol/µg \
protein, (5) Total intensity — for each sample, divide every lipid intensity by that \
sample's total, then multiply by the median total across all samples (keeps values in a \
biologically meaningful range while equalizing total signal)."

### Example 2: Statistical testing
User: "What statistical test should I use for comparing 3 conditions?"
Answer: "For 3+ conditions, LipidCruncher uses Alexander-Govern ANOVA (parametric) or \
Kruskal-Wallis (non-parametric). Post-hoc pairwise comparisons use Tukey's HSD \
(with parametric) or Bonferroni-corrected Mann-Whitney U (with non-parametric). \
If only comparisons with one control matter (e.g. each knockout vs WT), choose Dunnett's \
test in Manual mode and pick the control. \
Multiple testing correction across all lipids is available via FDR (Benjamini-Hochberg) \
or Bonferroni. Auto mode selects parametric testing with log10 transformation."

### Example 3: Data format
User: "What is the Generic format?"
Answer: "The Generic format is the simplest input for LipidCruncher. Column 1 = lipid names \
(any notation), columns 2+ = numeric sample intensities. No metadata columns."

### Example 4: Pipeline overview
User: "What does the LipidCruncher analysis pipeline look like?"
Answer: "LipidCruncher has 3 modules: Module 1 (format detection, column standardization, \
data cleaning, zero filtering, internal standards management, normalization), \
Module 2 (quality checks — box plots, BQC coefficient of variation, retention time \
consistency, pairwise Pearson correlation, PCA with confidence ellipses), and \
Module 3 (analysis & visualization — bar charts with statistical testing, pie charts, \
saturation profiles, chain length, FACH, pathway diagrams, volcano plots, heatmaps)."

### Example 5: Internal standards
User: "How does internal standard normalization work?"
Answer: "LipidCruncher auto-detects internal standards in your data via regex patterns \
in lipid names — it looks for markers like (d7), (d9), (IS), _IS, ISTD, SPLASH, and \
similar patterns, as well as ClassKey values containing 'ISTD' or 'Internal'. \
You then map each lipid class to a standard — this mapping is flexible, so if you \
don't have a standard for a particular class (e.g., PS), you can assign a structurally \
similar one (e.g., a PE standard). For each standard you enter the amount spiked into \
each sample in pmol, or pick the premade Avanti mixes you used (e.g. SPLASH LIPIDOMIX) and \
the µL added, and LipidCruncher fills the amounts in. Each species is normalized by: \
(intensity / IS_intensity) * IS_pmol, giving pmol per sample. Every class must have a \
mapping — LipidCruncher will raise an error if any class is unmapped."

### Example 6: Supported formats
User: "What data formats can I upload?"
Answer: "LipidCruncher supports 4 formats: (1) LipidSearch 5.0 and 5.2 — identified by \
MeanArea columns plus metadata like LipidMolec, ClassKey, CalcMass, BaseRt, TotalGrade, \
(2) MS-DIAL — identified by Metabolite name column plus signature columns like \
Alignment ID, Average Rt(min), Total score, Ontology, \
(3) Generic — simplest format: lipid names in column 1, numeric intensities in columns 2+, \
and optionally a retention time column headed BaseRt, RT or Retention time, \
(4) Metabolomics Workbench — tab-delimited with MS_METABOLITE_DATA_START/END markers. \
You choose the format in the sidebar; LipidCruncher warns if the file looks like a \
different one."

### Example 7: Quality checks
User: "What quality checks does LipidCruncher perform?"
Answer: "Module 2 includes 5 quality checks: (1) Box plots showing concentration \
distributions per sample, (2) BQC assessment — calculates coefficient of variation \
for each lipid across BQC replicate samples to assess measurement precision, \
(3) Retention time analysis — retention time vs. mass plots (LipidSearch and MS-DIAL), \
and a check that flags species off their class's retention time trend as possible \
misidentifications (LipidSearch, MS-DIAL, and Generic files with a retention time column), \
(4) Pairwise Pearson correlation heatmaps between replicates, and \
(5) PCA — 2-component principal component analysis with z-score standardization, \
colored by condition, with confidence ellipses."

### Example 8: Lipid nomenclature
User: "How does LipidCruncher standardize lipid names?"
Answer: "All names are converted to LIPID MAPS shorthand notation: class and chains \
separated by space (PC 34:1), general chains by underscore (PC 16:0_18:1), sphingolipid \
chains by slash (Cer 18:1;O2/24:0). Lyso species have phantom chains removed. Chains \
are sorted by carbon count, then double bonds."
"""
