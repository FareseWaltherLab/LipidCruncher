Supplementary Methods

# S1. Data Input Format Specifications

## S1.1 Generic Format

For the generic format, input data are organized with a dedicated column for lipid species classification and structure, accompanied by multiple columns containing values that represent the abundance of each lipid species in a particular study sample. The values are derived from the area under the curve of each lipid species' peak in the mass spectrum, reflecting their relative abundances.

For example, in a study with 12 biological samples—four replicates of three biological conditions—the dataset would consist of rows corresponding to distinct lipid species (e.g., PC 16:0_18:2). The first column lists unique lipid identifiers followed by twelve columns each containing the intensity/abundance values for this lipid detected in each sample. All inputs must be provided as CSV files.

A column headed BaseRt, RT or Retention time (case-insensitive), anywhere after the lipid identifiers, is read as each species' retention time in minutes rather than as a sample, and enables the retention time consistency check (S4.5). When rows of one name are summed (S2.2), the combined species keeps the retention time of its largest row. Until 2026-12 such a column was read as a sample.

## S1.2 LipidSearch Format

LipidSearch files include the following columns:

- LipidMolec: Lipid species identifier

- MeanArea columns: Intensity values for each sample

- CalcMass: Calculated mass of the lipid species

- BaseRt: Base retention time (minutes)

- TotalGrade: Quality grade assigned by LipidSearch (A, B, C, or D, where A represents the highest confidence and D the lowest)

- TotalSmpIDRate(%): Sample identification rate indicating measurement reliability across samples

- FAKey: Fatty acid key containing chain composition information

## S1.3 MS-DIAL Format

MS-DIAL exports alignment results with various columns and quality metrics.

Mandatory columns:

- Metabolite name: Lipid species identification

- Intensity columns: Sample-specific intensity values

Optional columns (used for quality filtering):

- Total Score: Composite confidence score (0-100) based on accurate mass, isotopic pattern, MS/MS spectrum match, and retention time

- MS/MS matched: TRUE/FALSE indicating whether MS/MS spectrum validation passed

- Average Rt(min): Average retention time

- Average Mz: Average mass-to-charge ratio

Note: The lipid class is inferred from the lipid name; no separate class column is required.

Raw and normalized data in a single file: MS-DIAL allows exporting both raw intensity values and internally normalized data in a single file. In this format, the file structure is: metadata columns, followed by raw intensity columns for each sample, then a "Lipid IS" column, followed by normalized intensity columns for each sample. The "Lipid IS" column contains the internal standard class used for MS-DIAL's internal normalization and serves as a separator between raw and normalized data sections. Users can choose to analyze either the raw data (for normalization within LipidCruncher) or the pre-normalized data. When this combined format is detected, LipidCruncher prompts users to select which data type to use.

## S1.4 Metabolomics Workbench Format

Metabolomics Workbench files include:

- Sample information rows with experimental conditions

- Structured data section markers (MS_METABOLITE_DATA_START/END)

- Lipid names in the first column

- Intensity values for each sample in subsequent columns

The experimental conditions from the file are parsed and used to suggest the experimental setup in LipidCruncher.

# S2. Data Standardization and Filtering Procedures

## S2.1 Column Standardization

Applies to: All formats

Upon data upload, LipidCruncher initiates a standardization protocol. The user is prompted to enter essential experimental parameters, including the number of conditions, descriptive labels for each condition (such as 'WT' for wild type), and the count of replicates per condition. Additionally, the user is asked if the data include BQC samples.

During data standardization, LipidCruncher ensures uniform column naming to streamline downstream analyses:

- The column containing lipid species information, including class and structural details, is standardized as "LipidMolec"

- Intensity data for each sample are formatted as "intensity[S₁]," "intensity[S₂]," ..., "intensity[Sₙ]," where N corresponds to the total number of samples in the experiment

- A retention time column, where the format has one, is standardized as "BaseRt" (LipidSearch, MS-DIAL, and Generic files with a column headed BaseRt, RT or Retention time)

## S2.2 Initial Filtering

Applies to: All formats

LipidCruncher performs a filtering step to ensure the dataset is prepared for analysis. This involves:

- Removing empty rows

- Removing duplicate entries

- Removing invalid lipid names (e.g., empty strings, special characters, or literals like "NaN")

- Converting non-numeric intensity values to numeric format

- Replacing null or negative values with zeros

Deduplication is handled differently depending on the data format:

- LipidSearch: A LipidSearch export has one row per identification, so a lipid identified as several adducts (MainIon, e.g. [M+H]+ and [M+HCOO]-) or in both polarities has several rows. One is retained and the rows are never summed, since their signal scales differ. For a lipid class with its own internal standard in the export, only rows in the standard's adduct are considered, so that species and standard ionise alike (the internal-standard normalization assumes they do); species of that class identified only in other adducts are removed by default, and users can keep them or choose the adduct per class. A standard's adduct reflects how the spiked standard was identified rather than necessarily how its class ionises, so when most of a class's species signal (summed over samples) lies in another adduct, the class is instead quantified in that main adduct and is flagged as not matching its standard; its internal-standard concentrations are then approximate. In test exports, the standard's adduct carried 95-100% of its class's species signal in 14 of 15 classes; in the exception, matching the standard would have removed 24 of 30 species. Among the remaining rows (and for classes without their own internal standard), the entry with the best quality grade (A > B > C) is retained; among entries with the same grade, the one with the highest TotalSmpIDRate(%) is selected

- MS-DIAL: When duplicates exist, the entry with the highest Total Score is retained; if no score is available, the first occurrence is kept

- Generic and Metabolomics Workbench: Rows that repeat a lipid name (after name standardization) with identical values are removed. When a name appears on several rows with different values, LipidCruncher lists the names and asks how to combine them before processing continues: summing the rows, for separate chromatographic peaks of one species (for example isomers whose acyl chains are not resolved), or keeping the row with the largest total across samples, for the same species measured twice (for example as another adduct or in the other ion mode), where summing would count it twice. Until 2026-12, the first occurrence was kept without asking.

## S2.3 Quality-Based Filtering

Applies to: LipidSearch and MS-DIAL formats only

For generic and Metabolomics Workbench formats, quality-based filtering is not performed as these formats do not include quality metrics.

LipidSearch: LipidSearch assigns quality grades to each lipid identification: A (highest confidence), B, C, and D (lowest confidence). By default, LipidCruncher accepts grades A and B for most lipid classes. For SM (sphingomyelin) and LPC (lysophosphatidylcholine) classes, grade C is also accepted by default due to the typically lower identification confidence for these classes. Users can customize grade acceptance for each lipid class through the interface. For each unique lipid with multiple entries, the entry with the best grade is selected, as the grade reflects identification confidence; among entries with the same grade, the one with the highest TotalSmpIDRate(%) is selected, as this indicates the most consistent detection across samples. For a class with its own internal standard, this choice is made among the entries in the standard's adduct (see S2.2).

MS-DIAL: MS-DIAL provides a Total Score (0-100) reflecting identification confidence. LipidCruncher offers three predefined filtering levels, and users can adjust the threshold as needed:

- Strict: Total Score ≥ 80 AND MS/MS matched = TRUE (recommended for publication-ready data)

- Moderate (default): Total Score ≥ 60 (suitable for exploratory analysis)

- Permissive: Total Score ≥ 40 (for discovery-phase research)

- No filtering: Total Score ≥ 0 (all identifications retained)

The threshold value is fully adjustable, allowing users to set any custom minimum score based on their specific quality requirements.

## S2.4 Zero-Filtering

Applies to: All formats

A zero-filtering step removes lipid species with excessive zero or below-detection intensity values. Users can configure both the detection threshold and the percentage thresholds for filtering.

Detection Threshold: Values at or below this threshold are considered "zero." The default is 30,000 for LipidSearch format (reflecting typical instrument noise levels) and 0 for all other formats. Users can adjust this based on their instrument's noise floor.

Percentage Thresholds:

Non-BQC threshold (adjustable 50–100%, default 75%): A species fails a non-BQC condition if that condition has ≥ this percentage of replicates at or below the detection threshold.

BQC threshold (adjustable 25–100%, default 50%): A species fails the BQC condition if BQC replicates have ≥ this percentage of values at or below the detection threshold. This slider only appears when the experiment includes BQC samples.

Filtering Logic: A species is removed if:

It fails the BQC condition (when BQC samples are present), OR

It fails all non-BQC conditions

Equivalently, a species is kept only if it passes both the BQC condition (when present) and at least one non-BQC condition.

Removed species are listed directly after filtering, allowing review of excluded species and ensuring transparency of the filtering process.

## S2.5 Handling of Zero Values

While LipidCruncher generally does not impute zero values, it interprets zero values as analytes below the detection threshold of the mass spectrometer, representing negligible abundance.

Exception for log-transformed analyses: For statistical analyses requiring log transformation (volcano plots, saturation plots, and abundance bar charts), zero values are replaced with one-tenth of the smallest non-zero value in the dataset. This imputation enables the mathematical computation of logarithms while preserving the biological interpretation that these values represent quantities below the instrument's detection limit rather than true absence of the lipid.

# S3. Internal Standard Detection and Normalization

## S3.1 Automatic Standard Detection

LipidCruncher automatically identifies and segregates internal standards based on the following nomenclature patterns:

SPLASH LIPIDOMIX® Mass Spec Standard (Avanti Polar Lipids, Cat# 330707-1): Example: DG(15:0_18:1)+D7(s) is recognized as a standard for the DG class.

Deuterated labels: Patterns recognized include (d5), (d7), (d9), alternative formats such as +D# notation (e.g., +D7), suffix patterns (_IS, :(s)), and ISTD markers in metadata fields. Standards are identified using pattern matching against lipid names.

## S3.2 Custom Standards

If users employ alternative standards with different naming conventions, they can upload a CSV file specifying the standards utilized in their samples. Users must first indicate whether the standards exist within their main dataset:

Mode 1: Extract from Dataset Select this mode if the custom standards are already present in the uploaded dataset but were not automatically detected. The CSV file should contain:

A single column with lipid names (must match names in the main dataset)

The system extracts the corresponding intensity values from the main dataset.

Mode 2: External Standards Data Select this mode if the standards are external to the main dataset (e.g., separately acquired standard curves). The CSV file should contain:

Column 1: Lipid names

Column 2 (optional): ClassKey (lipid class)—if the second column contains non-numeric values, it is treated as ClassKey; otherwise, the class is inferred from the lipid name

Subsequent columns: Intensity values for each sample (must match the number of samples in the main dataset)

In both modes, column names are automatically standardized, and ClassKey is inferred from lipid names if not explicitly provided.

## S3.3 Pre-Normalization Verification

Before normalization, LipidCruncher organizes the internal standards and generates a separate bar plot for each lipid class, displaying raw intensity values of the internal standards for that class. This enables users to verify consistent sample preparation and instrument performance through uniform bar heights across samples.

## S3.4 Normalization Calculations

Internal standard-based normalization: The platform prompts users to assign the appropriate internal standard to each lipid class and input the amount of that standard spiked into each sample (pmol). The lipid concentration is calculated by dividing the lipid intensity by the internal standard intensity, then multiplying by the known standard amount, giving pmol per sample.

For premade mixtures (Avanti SPLASH LIPIDOMIX®, SphingoSPLASH I, UltimateSPLASH ONE and EquiSPLASH), users select the mixtures they spiked and the volume of each (µL per sample). Each standard in the dataset that a selected mixture contains is identified by lipid class, total chain composition (carbons and double bonds) and isotope label, so that the different naming conventions of each input format match the same component. Its amount is the vendor stock concentration (µg/mL) multiplied by the spiked volume (µL) and divided by the labelled compound's molecular weight (g/mol), which gives nmol, reported as pmol; a standard present in several selected mixtures receives the sum. Stock concentrations are the vendor's catalog targets, and users can edit any amount to match a lot's certificate of analysis.

Protein-based normalization: Users must independently determine the protein amount in each sample in µg (e.g., via BCA assay) and input these values. LipidCruncher provides two methods for entering protein amounts:

- Manual entry: Users enter the protein amount (µg) for each sample individually through the interface

- File upload: Users upload a CSV file with a column named "Protein_ug" holding each sample's protein amount in µg. An optional "Sample" column (each sample's label or name) assigns rows to samples; without it, rows are taken in sample order

The lipid concentration is calculated by dividing the lipid intensity by the protein amount.

Combined internal standards and protein normalization: The lipid concentration is calculated by first dividing the lipid intensity by the internal standard intensity, multiplying by the known standard amount, and then dividing by the protein amount, giving pmol/µg protein.

Total intensity normalization: For each sample, the intensity of every lipid species is divided by the total intensity of all lipid species in that sample. Values are then scaled by the median total intensity across all samples to preserve the original order of magnitude. This approach equalizes total lipid signal across samples and is useful when internal standards are unavailable or when a global normalization approach is preferred [19, 20].

## S3.5 Post-Normalization Column Naming

After normalization, the column names are updated to reflect the transformed data. The intensity columns ("intensity[S₁]," "intensity[S₂]," ..., "intensity[Sₙ]") are renamed to "concentration[S₁]," "concentration[S₂]," ..., "concentration[Sₙ]" to indicate that the values now represent normalized concentrations rather than raw intensities.

# S4. Quality Assessment Implementation

## S4.1 Coefficient of Variation Calculation

The coefficient of variation (CoV) is calculated for each lipid species across BQC samples by dividing the sample standard deviation by the mean and multiplying by 100 to express as a percentage. The calculation includes zero values. The mean is log10-transformed for visualization in the CoV scatter plot.

## S4.2 Coefficient of Variation Filtering

The software provides users with the option to filter data based on CoV values. If users choose to apply CoV filtering, the default threshold is 30%, though this can be adjusted based on specific needs and experimental requirements. A relatively low CoV indicates high fidelity of the data, reflecting reproducible and reliable measurements throughout the experimental workflow.

Considerations for threshold-based filtering: Threshold-based filtering may inadvertently exclude biologically meaningful lipids that exhibit naturally high variability. To mitigate this risk, LipidCruncher displays all lipids that would be removed in a reviewable table, allowing users to selectively restore specific species they judge to be of biological interest before finalizing the filter.

Recommendation: We recommend running the complete analysis pipeline both with and without the species marked for deletion to evaluate their impact on experimental outcomes.

## S4.3 Correlation Analysis

For correlation analysis, zero values are excluded from the calculation. Pearson correlation coefficients are computed for all pairwise combinations of replicates. A heatmap of correlation coefficients is generated for all replicates. Notable deviations from expected correlation patterns may suggest potential sample outliers, which could arise from biological variability or procedural inconsistencies.

## S4.4 Principal Component Analysis

Preprocessing: Data are standardized by centering each feature to mean of zero and scaling to unit variance. This handles the wide dynamic range of lipid concentrations.

Dimensionality reduction: PCA extracts the first two principal components that capture the greatest variance in the dataset.

Confidence ellipses: 95% confidence ellipses are drawn around each experimental condition. The ellipse dimensions are calculated from the eigenvalues of the covariance matrix of the PC1 and PC2 coordinates, scaled by a factor of 2 (corresponding to approximately 95% confidence). The ellipse orientation is determined by the eigenvectors.

Outlier identification: Samples falling outside the 95% confidence ellipses may indicate potential outliers, suggesting anomalies in sample preparation, data acquisition, or inherent biological differences. The PCA visualization serves as a guide for identifying such samples. Users can select and remove suspected outlier samples from the analysis.

## S4.5 Retention Time Consistency Check

Applies to: LipidSearch and MS-DIAL formats, and Generic files with a retention time column (S1.1). The retention time vs. mass plots that accompany the check need a calculated mass, so they are drawn for LipidSearch and MS-DIAL only.

Rationale: On reversed-phase liquid chromatography, the retention times of species within one lipid class follow their acyl chains: retention time rises with the total number of carbons and falls with the number of double bonds. A species far from its class's trend is likely misannotated (an isobaric species assigned by the search software) or affected by noise. The check fits this trend for each class and flags species far from it for review. The trend is refitted on every upload, so it adapts to each laboratory's column, gradient and instrument, and to absolute retention time shifts between runs.

Grouping: Species are grouped by lipid class. Ether-linked (O-, P-), hydroxylated (;O2, ;O3, including the hydroxyls implied by m-, d- and t-sphingoid bases) and oxidized species elute apart from the rest of their class, so each such subclass is fitted separately (e.g., PE and PE P-). Total carbons and double bonds are read from the species name. Species whose name has no carbons:double bonds composition (e.g., cholesterol) are not modelled.

Eligibility: A group is modelled only if it has at least 7 species, at least 5 distinct carbons:double bonds compositions, and at least two distinct carbon lengths and two distinct double bond counts. Smaller groups do not determine a trend reliably: with six species or fewer, a robust fit can pass exactly through most points, making the estimated spread zero. Species in groups that are not modelled are never flagged, and the reason a group was not modelled is reported.

Model: Within each group, retention time is regressed on total carbons (C) and double bonds (DB), both centered. The trend becomes more flexible as the group grows: C and DB for every group; C² and DB² added from 20 species; a C×DB interaction added from 60 species. A term is dropped when it adds no information (for example, DB² when the group has only two double bond counts). Every trend the group is large enough for is fitted, and the one with the smallest robust spread is kept, because a more flexible curve can bend to accommodate a cluster of misassigned species.

Robust fitting: Each trend is fitted by robust linear regression with Tukey's biweight function (statsmodels RLM), starting from a median (quantile 0.5) regression fit. No subset of species is selected beforehand: every species in the group enters the fit, and the biweight function down-weights species according to their distance from the trend, giving zero weight to those beyond approximately 4.7 robust standard deviations. Starting from the median fit rather than ordinary least squares prevents a few species many minutes off from pulling the starting trend far enough that the robust fit converges beside them instead of on the majority. The spread is the robust scale estimate of the fit (in minutes).

Leave-one-out prediction: Each species is compared with its group's trend fitted without it, so that a species at the edge of its group cannot pull the trend toward itself. The leave-one-out deviation is computed from the robust fit rather than by refitting once per species: with leverage h taken from the diagonal of X(XᵀWX)⁻¹XᵀW, where W holds the fit's final weights, the leave-one-out deviation is the fitted deviation divided by (1 − h), with 1 − h bounded below at 0.05. This is exact for the weighted fit with weights held fixed. In testing, it agreed with explicit refits on approximately 99% of flag decisions, at a fraction of the computing time.

Scoring and flagging: A species' score is its leave-one-out deviation divided by spread/√(1 − h) (the studentized deleted residual). The prediction for a species at the edge of its group is an extrapolation and therefore less certain, and this scaling accounts for that. A species is flagged when its absolute score exceeds the threshold (default 3) and its absolute deviation is at least the minimum deviation (default 0.2 minutes). The minimum deviation keeps groups with very small spread (a few hundredths of a minute) from flagging differences of no practical consequence. Both values are adjustable.

Low-signal mark: Flagged species whose mean abundance across samples lies in the lowest quarter of all species with a retention time are marked as low signal. The retention time of a faint peak is less precise, so such a flag may reflect imprecise peak picking rather than misannotation.

User review: Flagged species are never removed automatically. LipidCruncher displays observed versus predicted retention time for each class, the flagged species with their deviation, score and low-signal mark, and a per-group summary of the trend fitted and its spread; flagged species are also shown in red on the per-class retention time versus mass plots. Users may remove the flagged species from the analysis and may keep any of them they judge to be correctly identified.

Validation: The check was evaluated by planting errors in the LipidSearch and MS-DIAL example datasets: in each modelled group, 5% of species had their retention times shifted by three, five or eight times the group's spread (at least 0.3 minutes), over five random repetitions. At the default settings, 91% (LipidSearch) and 86% (MS-DIAL) of species shifted by five times the spread were flagged, and 97% and 94% of those shifted by eight times the spread. In the data as uploaded, 12.8% and 6.1% of modelled species were flagged. The script used for this evaluation (scripts/rt_model_validation.py) can be run on any LipidSearch or MS-DIAL dataset to choose settings for a given method.

Limitations: The model sees only total carbons and double bonds, so species with the same composition (e.g., PC 16:0_18:1 and PC 18:0_16:1) receive the same prediction and cannot be distinguished. The check assumes that most species in a group are correctly identified; if more than about half of a group were misidentified in the same direction, the trend would follow them. Within-run retention time drift is not modelled.

# S5. Statistical Analysis Framework

## S5.1 Test Selection

LipidCruncher offers both automated and manual modes for statistical testing.

Test type options:

- Parametric: Uses Welch's t-test for two-group comparisons or the Alexander-Govern test for multi-group comparisons (both handle unequal variances; Alexander-Govern is a heteroscedasticity-robust alternative to Welch's ANOVA)

- Non-parametric: Uses Mann-Whitney U test (two-sided) for two-group comparisons or Kruskal-Wallis test for multi-group comparisons

- Auto: Automatically selects parametric tests (Welch's t-test for two-group comparisons and the Alexander-Govern test for multi-group comparisons) and applies context-dependent multiple testing corrections based on the number of lipid classes and conditions selected (see S5.2)

## S5.2 Multiple Testing Correction Framework

The platform implements a two-level multiple testing correction system, allowing users to control false discoveries at different levels of the analysis.

Level 1 correction (across lipid classes): Controls false discoveries when testing multiple lipid classes simultaneously.

- Uncorrected: No adjustment applied; raw p-values are used

- FDR (Benjamini-Hochberg): Controls the expected proportion of false discoveries among rejected hypotheses; recommended for exploratory analyses

- Bonferroni: Controls the family-wise error rate by multiplying p-values by the number of tests; more conservative, recommended when false positives must be minimized

Level 2 correction (pairwise comparisons within multi-group tests): Controls false discoveries when performing post-hoc pairwise comparisons after a significant omnibus test.

- Uncorrected: No adjustment to pairwise p-values

- Tukey's HSD: Uses Tukey's HSD for parametric tests (which inherently controls family-wise error rate) or Bonferroni-corrected Mann-Whitney U tests for non-parametric tests

- Bonferroni: Uses Bonferroni-corrected pairwise comparisons matching the omnibus test type (Welch's t-test for parametric, Mann-Whitney U for non-parametric)

- Dunnett: Compares each condition with one control condition chosen by the user, instead of testing every pair. For parametric tests this is Dunnett's test (scipy.stats.dunnett), which controls the family-wise error rate over the comparisons with the control; its p-values come from a numerical integration with a fixed random seed, so the same data always gives the same p-values. For non-parametric tests it is Mann-Whitney U against the control, Bonferroni-corrected for the number of comparisons with the control. Because it makes fewer comparisons than Tukey's HSD, it has more power when only the comparisons with the control matter

Auto mode correction behavior: When auto mode is selected, the correction methods are determined based on the analysis context:

Level 1 (across the tests on the page: the selected lipid classes on the abundance bar chart, each selected class's SFA, MUFA and PUFA tests on the saturation plots, and the chosen lipids on the Individual Lipid Panels):

- A single test → Uncorrected (no correction needed)

- Multiple tests → FDR (Benjamini-Hochberg)

Level 2 (pairwise comparisons):

- Two conditions → Uncorrected (no post-hoc needed; only one comparison)

- Three or more conditions → Tukey's HSD (controls FWER for any number of comparisons)

Auto mode is the default on the abundance bar chart and the saturation plots. The Individual Lipid Panels start in manual mode instead (S6.6).

## S5.3 Scale-Appropriate Statistics

For the abundance bar chart analysis, statistics are calculated directly on the appropriate scale: linear scale uses mean and standard deviation of untransformed values, while log10 scale uses statistics computed from log10-transformed values. This ensures mathematically accurate error bar representation on each scale.

The bar chart's conditions start as every condition with two or more samples except BQC: BQC samples are pooled technical replicates, not a group to compare, so by default they are neither plotted nor included in the statistical tests. The user can add them.

## S5.4 Fold Change Calculation

For volcano plots, fold change is calculated using the original (non-transformed) concentration values by dividing the mean of the experimental group by the mean of the control group. The log2 of this ratio is then computed for visualization. Before the means are taken, zero values are replaced with one-tenth of the smallest non-zero value in the dataset, the same replacement the log-transformed statistical test on that lipid uses (S2), so the fold change and the p-value of a lipid absent in one condition rest on the same floor. Statistical tests are performed on log10-transformed values to improve normality, while fold change is calculated from original values for biological interpretability.

## S5.5 Interpretation Guidelines

While LipidCruncher applies log transformation to improve normality for parametric tests, it does not explicitly verify the normality assumption required by these tests. Non-parametric tests (Mann-Whitney U, Kruskal-Wallis) do not require this assumption and may be preferred when data distributions are uncertain. We recommend interpreting statistical results as exploratory guides rather than definitive conclusions. The automated significance testing provides a systematic approach to identify potentially interesting lipid changes, but researchers should consider these results in the context of biological relevance, magnitude of change, and consistency across related lipid species. We encourage users to verify notable findings with additional experimental approaches and to consider the biological plausibility of results, especially when working with small sample sizes or highly variable measurements.

# S6. Visualization Technical Details

## S6.1 Hierarchical Clustering

For lipidomic heatmaps, hierarchical clustering is performed using Ward's method with Euclidean distance. Ward's method minimizes the variance within clusters at each step of the agglomeration process. The pairwise Euclidean distances between all lipid species are first calculated, then clusters are iteratively merged based on the minimum increase in total within-cluster variance. Users select the number of clusters through an interactive interface. The dendrogram leaf ordering is used to arrange lipids in the heatmap visualization.

## S6.2 Z-Score Normalization

For heatmap visualization, z-scores are calculated row-wise (per lipid) by subtracting the row mean and dividing by the row standard deviation. This enables comparison across samples by standardizing each lipid's concentration profile. The color scale is symmetric around zero, with the range set to plus or minus the maximum absolute z-score value to ensure balanced representation of increases and decreases.

## S6.3 Class-Level Aggregation in Lipidomic Heatmaps

Lipidomic heatmaps can be displayed at species level, where each row is one lipid species, or at class level, where each row is one lipid class. Class-level rows are computed in two steps. First, for each lipid class and each sample, the concentrations of all selected species belonging to that class are summed to give a class total for that sample. Second, each class total is standardized across samples using the same row-wise z-score defined in S6.2, so that the color scale retains its meaning. Aggregation is therefore applied to concentrations before standardization, not to the species-level z-scores.

This ordering matters for interpretation. Because class totals are sums of raw concentrations, a class profile is weighted by the abundance of its member species: highly abundant species dominate the class signal, and a change confined to a low-abundance species within an otherwise abundant class may not be visible at class level. Species-level heatmaps should be used when such changes are of interest. The summation is the same class-level aggregation used for the lipid class bar charts, pie charts, and pathway visualizations, so class abundances are consistent across all four views.

Because only species belonging to the classes selected by the user are summed, class totals depend on the current class selection. The selection does not, however, affect the z-scores of any individual class, since each class row is standardized independently across samples.

## S6.4 Fold-Change Color Scale in Lipidomic Heatmaps

Lipidomic heatmaps can be colored by log2 fold change against a control condition instead of by z-score, in any of the row arrangements. In the clustered arrangement the hierarchical clustering is applied to whichever quantity is plotted, so under fold change species are grouped by how they respond relative to the control rather than by their abundance profile across samples. The user selects one of the displayed conditions as the control. For each row, the control mean is the mean of that row's values across the control replicates, and every sample, including the control replicates themselves, is expressed as the base-2 logarithm of its value divided by that control mean. Before the ratio is taken, values are floored at the smallest positive value in the row divided by ten (a per-row floor, unlike the dataset-wide one used by the statistical tests in S5), so that a single zero cannot drive a row to negative infinity. The color scale remains symmetric about zero.

The two color scales answer different questions and are not interchangeable. A z-score states where a sample sits within the spread of its own row, so a row that is constant in the control condition and reduced in the treated condition shows positive z-scores, and therefore warm colors, in the control samples. This is a correct statement about the row's internal distribution but is easily misread as an increase in the control. Under the fold-change scale the same row is near zero in the control and negative in the treated condition, which states the comparison directly. Fold change is therefore preferred when the question is the direction and magnitude of change relative to a reference condition, and z-score when the question is the relative pattern across samples without a designated reference.

Control replicates do not each equal zero. Each replicate is expressed against the mean of its own condition, so the control replicates vary around zero to the extent that the condition itself varies; their fold changes average to unity by construction. The visible spread within the control block is therefore a direct read-out of control variability.

## S6.5 Fatty Acid Composition Heatmaps


Fatty acid composition heatmaps display lipid distribution within a selected class. The x-axis shows the number of double bonds, the y-axis shows total carbon chain length, and color intensity represents the proportion of each species relative to total class abundance (percentage). Average markers are calculated as weighted means, where each lipid's double bond count or chain length is weighted by its proportional abundance in the class.

S6.6 Saturation Profile Analysis

Fatty acid chain parsing: For each lipid species, individual fatty acid chains are extracted from the lipid name. For example, PC 16:0_18:1 is parsed into two chains: 16:0 and 18:1. The number of double bonds in each chain determines its classification:

SFA (Saturated fatty acids): 0 double bonds (e.g., 16:0, 18:0, 24:0)

MUFA (Monounsaturated fatty acids): 1 double bond (e.g., 16:1, 18:1, 24:1)

PUFA (Polyunsaturated fatty acids): 2 or more double bonds (e.g., 18:2, 20:4, 22:6)

Weighted contribution calculation: Each lipid's concentration is multiplied by the proportion of its fatty acid chains in each saturation category. For example, PC 16:0_18:1 at 100 pmol contributes 50 pmol to SFA (one of two chains is saturated) and 50 pmol to MUFA (one of two chains is monounsaturated).

Class-level aggregation: Contributions from all lipid species within a class are summed to generate total SFA, MUFA, and PUFA values for that class. Results are displayed as both absolute concentrations (with standard deviation error bars) and relative percentages.

Handling of consolidated format lipids: Lipids reported in consolidated format (e.g., PC 36:2 instead of PC 18:1_18:1) cannot be accurately classified because the individual chain compositions are unknown. For example, PC 36:2 at 100 pmol could represent:

PC 18:0_18:2: 50 pmol SFA + 50 pmol PUFA

PC 18:1_18:1: 100 pmol MUFA

PC 16:0_20:2: 50 pmol SFA + 50 pmol PUFA

The same total composition yields completely different saturation profiles. LipidCruncher automatically detects lipids in consolidated format within selected classes and prompts users to either include them (classification based only on total double bonds, which may be inaccurate) or exclude them (accurate classification for remaining lipids, but reduced total abundance). Single-chain lipid classes (e.g., lysophospholipids, cholesteryl esters, monoacylglycerols) are exempted from this check as they inherently contain only one fatty acid chain.

S6.7 Metabolomic Pathway Visualization

The pathway visualization displays lipid classes as nodes in a metabolic network, connected by 25 curated edges representing known metabolic relationships (e.g., Kennedy pathway: DG→PC, DG→PE; sphingolipid biosynthesis: LCB→dhCer→Cer→SM; cardiolipin synthesis: PG→CL). Three starting presets are available: the default 18-class pathway, all 28 curated classes, or an empty canvas for building a custom network.

Circle diameter encodes the concentration fold change (mean experimental / mean control) using log2 scaling, clamped to a minimum and maximum size to maintain readability across extreme fold changes. A unit circle (fold change = 1) is always displayed as a reference. Circle color encodes the fatty acid saturation ratio (saturated chains / total chains) on the Plasma color scale. Classes present in the pathway but absent from the dataset are shown as dashed gray outlines to distinguish them from detected classes. Hovering over any node displays the class name, fold change, saturation ratio, and number of detected species.

The layout is fully customizable: users can toggle individual classes via a multiselect, add custom nodes with user-defined coordinates, add or remove edges between any active classes, reposition nodes, and toggle a coordinate grid overlay for precise placement. Pathway configurations (active classes, custom nodes, added/removed edges, position overrides) can be saved as JSON files and reloaded in future sessions.

## S6.6 Individual Lipid Panels

The Individual Lipid Panels analysis draws one panel per chosen lipid for any number of conditions: a bar (mean ± SD) or a box per condition, with a dot for each sample. Each lipid is tested exactly as the abundance bar chart tests a lipid class (S5), with the lipid's concentrations in place of the class totals: the omnibus test across the chosen conditions (Welch's t-test or Mann-Whitney U for two, Alexander-Govern ANOVA or Kruskal-Wallis for three or more), Level 1 correction across the chosen lipids (none by default, see below), and, with three or more conditions, the Level 2 post-hoc comparisons (Tukey's HSD, Bonferroni, uncorrected, or Dunnett's test against a chosen control) for lipids whose omnibus test is significant. Zero values are replaced with the dataset-wide value of S2, as in every log-transformed analysis. With two conditions each panel carries one bracket marked with its significance, or "ns". With three or more, brackets mark only the pairs the post-hoc test finds significant. Significance is marked * p < 0.05, ** p < 0.01, *** p < 0.001 and **** p < 0.0001, on adjusted p-values when a correction applies; the same scale is used on every plot.

The analysis starts in manual mode with Level 1 uncorrected and Level 2 Tukey's HSD. Uncorrected Level 1 matches the volcano plot's default, so with the same two conditions and test settings a lipid's p-value is the volcano plot's raw p-value for it, and the individual lipid panels on the volcano plot page show the same significance. It also keeps a lipid's significance independent of which other lipids are chosen. Level 2 corrects only across the comparisons within one lipid, so it does not depend on that choice either. When a Level 1 correction is chosen, it covers only the chosen lipids, so a lipid's adjusted p-value changes with the choice, and the analysis warns about this when fewer than all lipids of the class are chosen.

# S7. Best Practices for Experimental Design

For optimal experimental design and reliable results in lipidomics studies, several best practices are suggested:

Biological replicates. There should be at least 4–6 biological replicates for each condition to ensure statistical rigor and account for biological variability.

Batch quality control samples. The creation of at least three batch quality control (BQC) samples is crucial. BQC samples are technical replicates generated by pooling equal aliquots from each experimental sample and are essential for evaluating measurement consistency and monitoring instrument performance throughout the analysis.

Normalization strategy. We advise using both internal standards (lipid molecules spiked in at known amounts) and protein-based normalization methods when possible, as this combined approach provides the most robust quantification.

# S8. Case Study: Sample Identifiers and Internal Standards

## S8.1 Sample Identifier Assignment

For the ADGAT-DKO case study, LipidCruncher processed the input dataset and assigned sample identifiers as follows:

## S8.2 Internal Standards Used

After data standardization and filtering, LipidCruncher automatically identified nine internal standards from the SPLASH LIPIDOMIX® mixture:

- DG(15:0-18:1)+D7(s)

- LPC(18:1)+D7(s)

- LPE(18:1)+D7(s)

- PC(15:0-18:1)+D7(s)

- PE(15:0-18:1)+D7(s)

- PG(15:0-18:1)+D7(s)

- SM(d36:2)+D9(s)

- ChE(18:1)+D7(s)

- TG(15:0-15:0-18:1)+D7(s)

Each internal standard was assigned to normalize lipid species of the corresponding class based on structural similarity.

## S8.3 Dataset Summary

The refined dataset contained 942 endogenous lipid species spanning 15 lipid classes: AcCa, Cer, ChE, CL, DG, HexCer, LPC, LPE, PC, PE, PG, PI, PS, SM, and TG.

# S9. Experimental Procedures for ADGAT-DKO Mouse Case Study

This section provides detailed experimental methods for the generation of lipidomic data from adipose tissue of mice lacking triacylglycerol synthesis enzymes DGAT1 and DGAT2, which was used to demonstrate LipidCruncher's analytical capabilities in the main manuscript.

## S9.1 Chemicals

The following reagents were purchased from commercial vendors. Acetonitrile, methanol, water (all HPLC/MS grade), chloroform (HPLC grade), ammonium formate, ammonium acetate, formic acid, and acetic acid were from Sigma-Aldrich. SPLASH® LIPIDOMIX® Mass Spec Standard was from Avanti Polar Lipids, Cat# 330707-1EA.

## S9.2 Mouse Husbandry

Mice lacking triacylglycerol synthesis enzymes DGAT1 and DGAT2 in adipose tissue (ADGAT-DKO mice) were generated as described in [29]. Mice were housed as per the guidelines from Harvard Center for Comparative Medicine. Mice were maintained in a barrier facility at room temperature (22ºC) on a regular 12-h light and 12-h dark cycle. Mice had ad libitum access to food and water. Mice were fed on standard laboratory chow diet (PicoLab® Rodent Diet 20, 5053; less than 4.5% crude fat). Inguinal white adipose tissue of 12-week-old male mice was used for lipid profiling.

## S9.3 Sample Extraction and LC-MS/MS Analysis

Lipidomic profiling of inguinal white adipose tissue (iWAT) followed established protocols. Approximately 50 mg of iWAT was homogenized in 1 mL of ice-cold phosphate-buffered saline (PBS) using a bead mill homogenizer. Tissue lysates (50 μg) were then transferred to Pyrex glass tubes with polytetrafluoroethylene-lined caps for lipid extraction.

Lipids were extracted using the Folch method [30]. Briefly, 6 mL of ice-cold chloroform:methanol (2:1, v:v) was added to each sample, followed by 1.5 mL of water. To ensure thorough mixing of polar and non-polar phases, the tubes were vortexed vigorously. SPLASH mix internal standards were spiked into each sample before extraction. Protein concentrations were quantified using a bicinchoninic acid assay (Thermo Scientific, 23225, Waltham, MA) to normalize lipid amounts.

After vortexing, samples were centrifuged at 1100 rpm for 30 min at 4°C to facilitate phase separation. The lower organic phase, containing extracted lipids, was carefully transferred to a new glass tube with a sterile glass pipette to ensure minimal disruption of the interphase layer containing cellular debris and precipitated proteins. Solvents were evaporated under a gentle nitrogen stream until complete dryness. The dried lipid extracts were reconstituted in 250 μL of chloroform:methanol (2:1, v:v) and stored at –80°C until further analysis.

For lipid separation and identification, ultra-high-performance liquid chromatography was coupled with tandem mass spectrometry (MS/MS). Lipid extracts were analyzed using a Thermo Acclaim C30 reverse-phase column (2.1 × 250 mm, 3 μm, Thermo Fisher Scientific) maintained at 55°C. The chromatographic system consisted of a Dionex UltiMate 3000 HPLC system coupled to a Q Exactive Orbitrap mass spectrometer (Thermo Fisher Scientific) equipped with a heated electrospray ionization (HESI) probe.

Each sample (5 μL) was analyzed separately under both positive and negative ionization modes. The mobile phase composition was as follows:

- Mobile phase A: 60:40 (v/v) water:acetonitrile with 10 mM ammonium formate and 0.1% formic acid

- Mobile phase B: 90:10 (v/v) 2-propanol:acetonitrile with 10 mM ammonium formate and 0.1% formic acid

Mass spectrometric analysis was performed in full-scan/data-dependent MS² mode. Full-scan spectra were acquired at a resolution of 70,000 with an automatic gain control target of 1 × 10⁶ and a maximum injection time of 50 ms, covering an m/z range of 133.4–2000. For data-dependent MS², the top 10 most abundant precursor ions from each full scan were selected for fragmentation using a 1.0 Da isolation window and a stepped normalized collision energy of 15, 25, and 35 units. MS² spectra were recorded at a resolution of 17,500 with an automatic gain control target of 2 × 10⁵ and a maximum injection time of 100 ms.

Lipid identification and data processing were performed using LipidSearch software (version 5.0 SP, Thermo Fisher Scientific).