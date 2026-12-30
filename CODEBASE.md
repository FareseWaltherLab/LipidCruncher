# LipidCruncher — Codebase Documentation

A professional lipidomics data analysis application built with Streamlit, developed by the Farese & Walther Lab at Memorial Sloan Kettering Cancer Center. LipidCruncher enables researchers to process, analyze, and visualize lipidomic data from multiple sources without requiring bioinformatics expertise.

Two workflows sit alongside that pipeline, each on its own page rather than as a step inside it:

- **AI Studio** — a Claude-powered chat with three tabs: questions about LipidCruncher itself, questions about and custom Plotly figures of the user's own data, and converting an unsupported CSV into the Generic format. AI-generated code is executed in a hardened child process, never in the app process.
- **Stable Isotope Tracing** — natural-isotope-abundance correction for ¹³C/¹⁵N tracing experiments, run through the real IsoCorrectoR R package in an `Rscript` subprocess.

Both follow the same layering as the main pipeline; each adds one out-of-process execution boundary of its own.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Architecture Overview](#architecture-overview)
3. [Directory Structure](#directory-structure)
4. [Application Flow](#application-flow)
   - [Module 1: Data Cleaning, Filtering, & Normalization](#module-1-data-cleaning-filtering--normalization)
   - [Module 2: Quality Check & Analysis](#module-2-quality-check--analysis-single-page)
   - [AI Studio](#ai-studio-separate-page)
   - [Stable Isotope Tracing](#stable-isotope-tracing-separate-workflow)
5. [Layer-by-Layer Reference](#layer-by-layer-reference)
   - [Models](#models)
   - [Services](#services)
   - [Workflows](#workflows)
   - [Adapter](#adapter)
   - [UI](#ui)
6. [Supported Data Formats](#supported-data-formats)
7. [Session State Management](#session-state-management)
8. [Testing](#testing)
9. [Deployment](#deployment)
10. [Troubleshooting](#troubleshooting)
11. [Extending the Application](#extending-the-application)

---

## Quick Start

```bash
# Create and activate virtual environment
python3.11 -m venv lipidcruncher_env
source lipidcruncher_env/bin/activate

# Install dependencies
pip install -r requirements.txt -c constraints.txt

# Run the application
streamlit run src/main_app.py

# Run tests
pytest tests/ -v
```

The app opens at `http://localhost:8501`.

---

## Architecture Overview

LipidCruncher follows a **layered architecture** with strict dependency rules — each layer only imports from the layer below it:

```
┌─────────────────────────────────────────────────┐
│  UI Layer  (Streamlit components)               │
│  src/main_app.py + src/app/ui/                  │
└───────────────────┬─────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────┐
│  Adapter Layer  (session state + caching)        │
│  src/app/adapters/streamlit_adapter.py           │
└───────────────────┬─────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────┐
│  Workflow Layer  (orchestration)                  │
│  src/app/workflows/                              │
└───────────────────┬─────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────┐
│  Services Layer  (business logic)                │
│  src/app/services/                               │
└───────────────────┬─────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────┐
│  Models Layer  (data structures)                 │
│  src/app/models/                                 │
└─────────────────────────────────────────────────┘
```

**Where the two companion subsystems sit.** Neither is a parallel architecture — both enter at the UI layer and descend the same stack. What each adds is a boundary at the bottom, where work leaves the Python process:

```
AI Studio                              Stable Isotope Tracing
─────────                              ──────────────────────
ui/ai_studio/ + ui/ai_chat/           ui/isotope_tracing_page.py
        │                                      │
   StreamlitAdapter                       StreamlitAdapter
        │                                      │
 workflows/ai_chat.py                  workflows/isotope_tracing.py
 workflows/ai_studio.py                        │
 workflows/pipeline_api.py  (`lc`)             │
        │                                      │
 services/ai_chat/                     services/isotope_correction/
        │                                      │
   ┌────▼─────────────────┐              ┌─────▼──────────────┐
   │ child process        │              │ Rscript subprocess │
   │ sandbox_runner.py    │              │ run_isocorrector.R │
   │ UNTRUSTED (AI code)  │              │ TRUSTED (ours)     │
   └──────────────────────┘              └────────────────────┘
```

The two boundaries exist for opposite reasons. The sandbox child process contains code **we did not write and do not trust**; the `Rscript` subprocess runs a bundled wrapper that *is* ours, and exists only because IsoCorrectoR is an R package and the app is Python. See [AI Chat Services](#ai-chat-services-servicesai_chat) and [Isotope Correction](#isotope-correction-servicesisotope_correction) for each.

**Key design principles:**

- **Services and workflows are pure** — they have zero Streamlit dependencies, use only static methods, and are fully testable in isolation.
- **Models are immutable** — Pydantic models with `frozen=True` make them hashable and safe for `@st.cache_data`.
- **The adapter is the only bridge** — `StreamlitAdapter` is the sole point where Streamlit concerns (caching, session state) meet business logic. UI files may touch their own session-state keys directly, but every key belongs to a stage in the registry (`session_state.py`), and invalidation goes through the adapter.
- **UI modules mostly render and collect input** — most logic lives in services and workflows, reached mostly through the adapter. Some orchestration still happens in `main_app.py` and the UI modules (the Module 1 step order and the zero-filtering call in `main_app.py`, the direct pathway plotter call in `analysis/_pathway.py`, picking the high-CoV lipids for the BQC filter in `quality_check.py`), and many UI modules import services or workflows directly.
- **AI-generated code is untrusted** — every model output goes through `SandboxService` before execution. **The security boundary is the child process**, not the parser: code runs via `sandbox_runner.py` with no inherited environment, OS limits on file writes, new processes, CPU and (Linux) memory, and a hard kill on timeout; results come back as JSON, never pickle. On Linux x86_64 a seccomp filter makes the kernel refuse sockets, `ptrace` and `process_vm_*` in the child (fails closed; no-op on other platforms), and the app process is marked non-dumpable. File reads are blocked only by a Python-level hook inside the child (no namespaces), so they are weaker than the rest. The AST validator and curated builtins run in front of it as defense-in-depth, never as the boundary on their own.

---

## Directory Structure

```
LipidCruncher/
├── src/
│   ├── images/                              # UI assets (logo, module PDFs)
│   ├── main_app.py                          # Entry point (enum-based page routing)
│   └── app/
│       ├── constants.py                     # Shared constants, enums, format mappings
│       ├── lipid_nomenclature.py            # LIPID MAPS nomenclature functions
│       ├── models/                          # Pydantic data models
│       │   ├── experiment.py                #   ExperimentConfig
│       │   ├── sample_frame.py              #   SampleFrame
│       │   ├── normalization.py             #   NormalizationConfig
│       │   ├── statistics.py                #   StatisticalTestConfig
│       │   ├── chat.py                      #   ChatMessage, ChatSession, ChatMode, AIConfig, SandboxConfig
│       │   └── isotope_tracing.py           #   IsotopeCorrectionConfig
│       ├── services/                        # Pure business logic
│       │   ├── __init__.py                  #   Public API: re-exports services + exceptions
│       │   ├── exceptions.py                #   Typed exception hierarchy (ServiceError, etc.)
│       │   ├── format_detection.py          #   DataFormat enum + detection
│       │   ├── data_standardization.py      #   Standardization entry point (DataStandardizationService)
│       │   ├── lipid_names.py               #   Lipid name → LIPID MAPS shorthand, class inference
│       │   ├── standardization/             #   One standardizer per format
│       │   │   ├── result.py                #     StandardizationResult
│       │   │   ├── lipidsearch.py           #     MeanArea exports + dual-polarity alignment merge
│       │   │   ├── msdial.py                #     Header/sample detection, sample override
│       │   │   ├── generic.py               #     Name + optional ClassKey + samples
│       │   │   └── workbench.py             #     MS_METABOLITE_DATA block
│       │   ├── lipidsearch_alignment.py     #   LipidSearch 5.2 dual-polarity pairing + merge
│       │   ├── data_cleaning/               #   Format-specific cleaning
│       │   │   ├── __init__.py              #     Registry dispatch (DataCleaningService)
│       │   │   ├── exceptions.py            #     Domain-specific cleaning exceptions
│       │   │   ├── base.py                  #     BaseDataCleaner
│       │   │   ├── configs.py               #     GradeFilterConfig, QualityFilterConfig
│       │   │   ├── lipidsearch.py           #     LipidSearchCleaner
│       │   │   ├── msdial.py               #     MSDIALCleaner
│       │   │   └── generic.py               #     GenericCleaner
│       │   ├── normalization.py             #   NormalizationService
│       │   ├── quality_check.py             #   QualityCheckService
│       │   ├── retention_time_model.py      #   RetentionTimeModelService (per-class RT trend, flags)
│       │   ├── statistical_testing.py       #   StatisticalTestingService
│       │   ├── standards.py                 #   Standards extraction/validation
│       │   ├── validation.py                #   Data validation helpers
│       │   ├── zero_filtering.py            #   ZeroFilteringService
│       │   ├── filter_guidance.py           #   FilterGuidanceService (filter explanations, non-default notices)
│       │   ├── sample_grouping.py           #   Sample assignment to conditions
│       │   ├── report_generator.py          #   PDF report generation
│       │   ├── lsi_report.py               #   LSI compliance checklist generation
│       │   ├── ai_chat/                     #   AI Studio service layer (Anthropic API + sandbox)
│       │   │   ├── __init__.py              #     Public API: re-exports AI services + exceptions
│       │   │   ├── exceptions.py            #     AIChatError, AIClientError, SandboxError
│       │   │   ├── ai_client.py             #     Anthropic SDK wrapper + streamed tool-use loop
│       │   │   ├── sandbox.py               #     Sandboxed execution, parent side (validate → spawn child → time out)
│       │   │   ├── sandbox_runner.py        #     Child-process entry point that actually runs the AI's code
│       │   │   ├── interaction_logger.py    #     One JSON record per chat turn / feedback event (stdout → CloudWatch)
│       │   │   ├── usage_limits.py          #     Per-session / per-client / global AI usage caps (in process)
│       │   │   ├── schema_extractor.py      #     DataFrame → schema description for prompts
│       │   │   ├── column_detector.py       #     AI reading of an upload's columns for the Studio sidebar
│       │   │   ├── codebase_tools.py        #     search_codebase / read_file_section / list_files / read_documentation tools
│       │   │   ├── knowledge_base.py        #     Condensed app knowledge embedded in system prompts
│       │   │   ├── prompt_templates.py      #     Per-mode system prompts (transform, Ask Your Data, LC Q)
│       │   │   ├── prompt_examples.py       #     Few-shot example prompts shown in chat UI
│       │   │   ├── data_transformer.py      #     DataTransformerService (CSV → Generic format)
│       │   │   └── output_checks.py         #     Checks AI output against its data (tables, stated numbers, chart colors)
│       │   ├── isotope_correction/          #   Stable isotope tracing (IsoCorrectoR)
│       │   │   ├── service.py               #     IsotopeCorrectionService (Rscript subprocess)
│       │   │   ├── run_isocorrector.R       #     Bundled trusted R wrapper
│       │   │   ├── validation.py            #     Pure-Python input validation
│       │   │   ├── input_builder.py         #     Molecule/Element files from the Measurement file
│       │   │   ├── r_runtime.py             #     R/IsoCorrectoR availability detection
│       │   │   └── exceptions.py            #     IsotopeError hierarchy
│       │   └── plotting/                    #   Visualization services
│       │       ├── __init__.py              #     Public API: re-exports all plotters + shared utils
│       │       ├── _shared.py               #     Shared utilities (colors, significance, validation)
│       │       ├── box_plot.py
│       │       ├── bqc_plotter.py
│       │       ├── correlation.py
│       │       ├── pca.py
│       │       ├── retention_time.py
│       │       ├── standards_plotter.py
│       │       ├── abundance_bar_chart.py
│       │       ├── abundance_pie_chart.py
│       │       ├── saturation_plot.py
│       │       ├── chain_length_plot.py
│       │       ├── fach.py
│       │       ├── isotopologue_distribution.py  # isotope tracing: stacked corrected fractions
│       │       ├── pathway_viz.py
│       │       ├── volcano_plot.py
│       │       ├── lipid_distribution.py    #   per-lipid panels (volcano page, Individual Lipid Panels)
│       │       ├── lipidomic_heatmap.py
│       │       └── heatmap_layout.py        #   condition strip, class column, square cells
│       ├── workflows/                       # Orchestration layer
│       │   ├── data_ingestion.py            #   DataIngestionWorkflow
│       │   ├── normalization.py             #   NormalizationWorkflow
│       │   ├── quality_check.py             #   QualityCheckWorkflow
│       │   ├── analysis.py                  #   AnalysisWorkflow
│       │   ├── ai_chat.py                   #   AIChatWorkflow facade (inherits the three below)
│       │   ├── ai_transform.py              #   TransformWorkflow: diagnose, run + check the code
│       │   ├── ai_data_questions.py         #   DataQuestionsWorkflow (Ask Your Data): code → table/figure, answer from output
│       │   ├── ai_lc_questions.py           #   LCQuestionsWorkflow: conversation with tools
│       │   ├── ai_chat_shared.py            #   notes shared by the tabs
│       │   ├── ai_studio.py                 #   AIStudioWorkflow (the Studio's data setup)
│       │   ├── pipeline_api.py              #   PipelineAPI — the `lc` object AI-generated code calls into
│       │   └── isotope_tracing.py           #   IsotopeTracingWorkflow
│       ├── adapters/
│       │   ├── streamlit_adapter.py         #   StreamlitAdapter (facade: setup, resets, navigation)
│       │   ├── session_state.py             #   SessionState, stage registry (_STAGES)
│       │   ├── sidebar_state.py             #   regroup snapshot + exclusion memory
│       │   ├── module1_cache.py             #   cached Module 1 wrappers
│       │   ├── qc_cache.py                  #   cached Quality Check wrappers
│       │   ├── analysis_cache.py            #   cached analysis wrappers
│       │   ├── ai_studio.py                 #   AI Studio state, stage keys, data writes
│       │   ├── ai_chat_calls.py             #   the tabs' AI calls, usage limits, turn log
│       │   └── isotope.py                   #   isotope page state, stage keys, R calls
│       └── ui/                              # Streamlit UI components
│           ├── landing_page.py
│           ├── isotope_tracing_page.py      #   Stable isotope tracing page
│           ├── format_requirements.py
│           ├── zero_filtering.py
│           ├── standards_plots.py
│           ├── download_utils.py
│           ├── sample_labels.py             #   Sidebar switch: original sample names vs s1, s2, ... app-wide
│           ├── sample_names.py              #   Sample display-name mapping helpers (pure logic)
│           ├── st_helpers.py                #   Shared UI helpers (export buttons, section headers)
│           ├── ai_studio_page.py            #   AI Studio entry point (main_app.py imports it)
│           ├── ai_studio/                   #   Standalone AI Studio page
│           │   ├── page.py                  #     Layout, notices, preview, navigation
│           │   ├── data_source.py           #     Uploader, pipeline import, standard-format advisory
│           │   ├── sidebar.py               #     Sample columns, conditions, exclusion, BQC, Confirm, apply
│           │   └── tabs.py                  #     The three tabs and when each is open
│           ├── ai_chat/                     #   AI chat panels (per-tab UI)
│           │   ├── __init__.py              #     Re-exports tab-specific display_* functions
│           │   ├── chat_panel.py            #     display_* entry points + helpers the tabs share
│           │   ├── _lipidcruncher_questions_ui.py  # Tab 1: app Q&A
│           │   ├── _data_questions_ui.py    #     Tab 2: Ask Your Data (questions and figures)
│           │   ├── _data_transform_ui.py    #     Tab 3: CSV → Generic transformation
│           │   ├── _interaction_log.py      #     Per-turn logging + thumbs / comment feedback widgets
│           │   ├── _safe_markdown.py        #     Escapes markdown images in AI text (S6)
│           │   └── _turn_errors.py          #     Per-tab last error + Retry
│           ├── sidebar/                     #   Sidebar input components
│           │   ├── file_upload.py
│           │   ├── column_mapping.py
│           │   ├── experiment_config.py
│           │   ├── sample_grouping.py
│           │   └── confirm_inputs.py
│           ├── main_content/                #   Main area content
│           │   ├── data_processing.py
│           │   ├── internal_standards.py
│           │   ├── normalization.py
│           │   ├── quality_check.py
│           │   ├── lsi_report.py            #   LSI compliance report UI
│           │   └── analysis/                #   Analysis visualizations
│           │       ├── _entry.py
│           │       ├── _shared.py
│           │       ├── _utils.py
│           │       ├── _bar_chart.py
│           │       ├── _pie_charts.py
│           │       ├── _saturation.py
│           │       ├── _chain_length.py
│           │       ├── _fach.py
│           │       ├── _pathway.py
│           │       ├── _pathway_state.py    #     Pathway session state management
│           │       ├── _pathway_editor.py   #     Pathway layout customization panel
│           │       ├── _volcano.py
│           │       └── _heatmap.py
│           └── content/                     #   Static docs/help text
│               ├── sample_data.py
│               ├── processing_docs.py
│               ├── normalization_docs.py
│               ├── standards_help.py
│               └── analysis_docs.py         #   Statistical testing & saturation docs
├── scripts/                                 # Local tooling, not part of the deployed app
│   ├── pull_ai_logs.py                      #   CloudWatch → ai_studio_logs.jsonl (AI Studio turns + feedback)
│   ├── feedback_viewer.py                   #   `streamlit run` viewer: verdicts, comments, full turn context
│   └── ai_feedback_records.py               #   Pure join/parse helpers used by the viewer (unit-tested)
├── tests/
│   ├── conftest.py                          # Shared fixtures
│   ├── unit/                                # Unit tests
│   ├── integration/                         # Integration tests
│   └── ui/                                  # UI tests (Streamlit AppTest)
├── sample_datasets/                         # Test data (one per format)
│   ├── lipidsearch5_test_dataset.csv
│   ├── msdial_test_dataset.csv
│   ├── generic_test_dataset.csv
│   ├── mw_test_dataset.csv
│   └── isotope_tracing/                     # IsoCorrectoR inputs + golden output
├── .streamlit/config.toml                   # Server settings (upload cap: maxUploadSize = 1024 MB)
├── requirements.txt
├── pytest.ini
├── Dockerfile                               # Single image: app + AI Studio (+ R/IsoCorrectoR with WITH_R=1)
└── README.md
```

---

## Application Flow

The app has four pages: a **landing page**, the **main app page**, an **AI Studio page**, and the **isotope tracing page**. The landing page asks *where do you want to start?* and offers all three destinations as stacked buttons — the main lipidomics app (`Page.APP`), the stable isotope tracing workflow (`Page.ISOTOPE_TRACING`), and the AI Studio (`Page.AI_STUDIO`) — each with a one-line caption. The main app page has two modules that the user progresses through sequentially. The AI Studio is also reachable from the end of Module 2 (so users can take pipeline output into AI-driven exploration); a round-trip back to the main app preserves sidebar widget state via `StreamlitAdapter.preserve_main_app_widgets()` / `restore_navigation_widgets()`.

### Module 1: Data Cleaning, Filtering, & Normalization

```
Format Selection → CSV Upload → Column Standardization → Data Cleaning
    → Zero Filtering → Internal Standards Management → Normalization
```

1. **Format selection** — the user picks the input format in the sidebar dropdown; `resolve_format_enum()` (`constants.py`) maps it to a `DataFormat`. Detection only drives a sidebar warning when the file looks like a different format.
2. **Column standardization** — maps format-specific column names (e.g., `MeanArea[s1]`) to standard names (`intensity[s1]`).
3. **Data cleaning** — format-specific pipeline (grade filtering for LipidSearch, score filtering for MS-DIAL, basic cleanup for Generic).
4. **Zero filtering** — removes lipid species with excessive missing values (configurable thresholds).
5. **Internal standards** — auto-detected via regex patterns; user can review, remove, or upload custom standards.
6. **Normalization** — five options: none, internal standard, protein, internal standards + protein, or total intensity.

**Output:** `normalized_df` stored in session state.

### Module 2: Quality Check & Analysis (single page)

**Quality Check section:**
```
Box Plots → BQC Assessment → Retention Time → Correlation → PCA
```

- **Box plots** — concentration distributions and missing value percentages per sample.
- **BQC assessment** — coefficient of variation across BQC samples; user can remove high-CoV lipids.
- **Retention time** — one expander, LipidSearch/MS-DIAL only (when BaseRt column exists): RT vs. mass plots (flagged species red in Individual Mode), then the consistency check, which fits each class's RT trend on carbons and double bonds and flags species far from it; user can remove flagged species, keeping any they choose. Method: `docs/supplementary_methods.md` S4.5; tune settings on a dataset with `scripts/rt_model_validation.py`.
- **Pairwise correlation** — Pearson correlation heatmaps between replicates.
- **PCA** — principal component analysis; user can remove outlier samples.

**Analysis section:**
```
Bar Charts | Pie Charts | Saturation | Chain Length | FACH | Pathway | Volcano | Heatmap | Lipid Panels
```

Each analysis type is independent and user-selectable. All produce interactive plots with SVG and CSV export, and every analysis shown is included in the PDF report: each page calls `_clear_pdf_plots` on entry and `_publish(key, figure)` for each figure it draws (`analysis/_shared.py`); `_publish` accepts only keys listed in `ANALYSIS_PAGES` (`report_generator.py`), the table that also orders and captions the report's analysis pages. `tests/ui/test_pdf_keys.py` pins which keys each page leaves after each selection change.

### AI Studio (separate page)

Reached via `Page.AI_STUDIO`. Independent of the main pipeline — users can upload a fresh CSV or import the current pipeline DataFrame in one of three states (`chat_studio_pipeline_source`): `raw` (standardized column names, not yet filtered or normalized), `normalized` (Module 1 output), or `qc_filtered` (Module 2 output, with high-CoV lipids and PCA-removed samples excluded). The page exposes three tabs:

1. **LipidCruncher Questions** — Q&A about the app's features and methods. No data required. The AI may use codebase / documentation tools to ground its answers.
2. **Ask Your Data** (internally `data_questions`; Data Questions and Custom Visualization until 2026-11-08) — explore, summarize and plot the uploaded dataset. The AI's code runs in the sandbox and may return a table (`result_df`), a Plotly figure (`fig`), or both; each message keeps its own (`chat_questions_outputs`). The explanation streamed before the code is only a plan; after the code runs, a second call writes the answer from its actual output (`_answer_from_results`, which also gets a summary of the figure), streamed as it is written, so the numbers in it are results, not guesses. Figures get the empty-figure and direction-colour checks. Raw pipeline imports are allowed: `build_values_context(…, raw_import=True)` tells the model, and the answer and figure title say the data are raw.
3. **Transform to Generic** — convert an arbitrary CSV into LipidCruncher's Generic format. A format diagnostic guesses lipid-name / intensity / metadata columns; the AI iterates on transformation code until the output validates.

All AI-generated code runs through `SandboxService`, which executes it in a hardened child process (`sandbox_runner.py`) with AST validation and curated builtins in front as defense-in-depth. The AI runs in a streamed tool-use loop (`AIClientService.stream_tool_loop`) so it can `search_codebase`, `read_file_section`, `list_files`, or `read_documentation` before answering, and generated code can call into the pipeline itself through `PipelineAPI` (exposed as `lc`). Each turn — and each thumbs-up/down with optional comment — is logged as a JSON record by `interaction_logger`.

In-app guidance sits alongside the tabs: page-level *How to use the AI Studio* and *How the AI works — and its limits* expanders (what reaches the API, where code runs, usage limits), plus an *About this tab* expander in each of the three tabs.

### Stable Isotope Tracing (separate workflow)

Reached from the landing-page mode choice (`Page.ISOTOPE_TRACING`); fully independent of Modules 1–2.

```
Upload 3 files (Measurement, Molecule, Element; or generate the last two) → Validate → IsoCorrectoR (Rscript) → Distribution plot + corrected tables + CSV download
```

1. **Upload / sample data** — three IsoCorrectoR CSVs, or the bundled example. Or upload only the Measurement file and generate the Molecule and Element files from its lipids (`input_builder`): the user checks each lipid's formula, ion form and labelled-atom count, and picks the labelled element and its purity.
2. **Settings** — `IsotopeCorrectionConfig` (tracer-impurity, UHR mode, etc.).
3. **Validation** — pure-Python structural checks before R is invoked.
4. **Correction** — `IsotopeCorrectionService` runs the real IsoCorrectoR via an `Rscript` subprocess.
5. **Results** — an isotopologue-distribution plot (stacked corrected fractions per sample, grouped by condition, via `IsotopologuePlotterService`), then corrected intensities, fractions, mean enrichment, residuals, raw data — viewed and downloaded as CSV; run log shown.

Requires R + IsoCorrectoR; degrades gracefully (clear notice) where R is absent.

---

## Layer-by-Layer Reference

### Models

Located in `src/app/models/`. All are frozen Pydantic `BaseModel` subclasses (immutable, hashable).

| Model | File | Purpose |
|---|---|---|
| `ExperimentConfig` | `experiment.py` | Defines experimental setup: number of conditions, condition labels, sample counts. Auto-derives `n_conditions` from `conditions_list` if omitted. Validates condition label uniqueness. Computed properties generate sample labels (s1, s2, ...) and group them by condition. Provides `without_samples()` for creating configs after sample removal. |
| `NormalizationConfig` | `normalization.py` | Normalization method (`none`, `internal_standard`, `protein`, `both`, `total_intensity`), selected lipid classes, standard-to-class mappings, concentrations. |
| `SampleFrame` | `sample_frame.py` | A frame whose samples are labelled s1..sN, with its `ExperimentConfig`, display names and each sample's `origin` (its label in the uploaded file). `renumbered(df, experiment, old_to_new)` moves names and origins through a regroup, sidebar exclusion or PCA exclusion; per-sample inputs such as protein amounts are keyed by origin, so renumbering cannot hand them to another sample. |
| `StatisticalTestConfig` | `statistics.py` | Test type (`parametric`, `non_parametric`, `auto`), multiple-testing correction (`fdr_bh`, `bonferroni`), post-hoc method (`tukey`, `bonferroni`, `dunnett` with its `control_condition`), `auto_transform` flag for log10 transformation. |
| `ChatMessage` | `chat.py` | A single chat message: `role` ("user" / "assistant"), `content`, optional `code`, optional `figure_key`. Implements `__hash__` so `ChatSession` (which holds a tuple of messages) stays hashable for caching. |
| `ChatSession` | `chat.py` | Immutable chat history: `mode` (`ChatMode` enum), tuple of `ChatMessage`, and `schema_context` (pre-computed DataFrame schema). `add_message()` returns a new session; `to_api_messages()` formats history for the Anthropic API and re-injects each assistant message's stored `code` so the model sees its own previous attempts. |
| `ChatMode` | `chat.py` | Enum: `DATA_TRANSFORM`, `VISUALIZATION`, `DATA_QUESTIONS`, `LIPIDCRUNCHER_QUESTIONS`. |
| `AIConfig` | `chat.py` | Anthropic API config: `model` (default `claude-sonnet-5-5`), `max_tokens` (1–8192, thinking included), `effort` (`output_config.effort`, default `low`). API version 2026-10-21 refuses `temperature`; a reply with `stop_reason` `refusal` becomes an `AIClientError`. |
| `SandboxConfig` | `chat.py` | Limits for sandboxed execution: `execution_timeout` (seconds), `max_output_rows`, `max_output_bytes`, `max_memory_bytes`. |
| `IsotopeCorrectionConfig` | `isotope_tracing.py` | One field per IsoCorrectoR `IsoCorrection()` setting (`correct_tracer_impurity`, `correct_tracer_element_core`, `calculate_mean_enrichment`, `ultra_high_res`, `correct_also_monoisotopic`, `calculation_threshold_uhr`). Used by the stable isotope tracing workflow. |

### Services

Located in `src/app/services/`. All classes use **static methods only** — no instance state, no Streamlit imports. A unified public API (`services/__init__.py`) re-exports all services, exceptions, and result dataclasses.

#### Exception Hierarchy (`services/exceptions.py`)

Typed exceptions replace scattered `ValueError` raises, enabling callers to distinguish error categories. All inherit from `ValueError` for backward compatibility.

```
ServiceError (base)
├── ConfigurationError   — user-fixable settings (overly strict filters, invalid config)
├── EmptyDataError       — empty or missing input data
└── ValidationError      — data fails structural or content validation
```

Domain-specific subclasses exist in `data_cleaning/exceptions.py` (`DataCleaningError`, etc.) using multiple inheritance so callers can catch at either the domain or service level.

#### Data Cleaning (`services/data_cleaning/`)

| Class | Purpose |
|---|---|
| `BaseDataCleaner` | Common utilities: lipid column detection, numeric conversion, internal standard extraction (regex-based), lipid name validation. |
| `LipidSearchCleaner` | Grade-based filtering (A/B/C/D per class), adduct matching (a class with its own internal standard in the export is quantified in the standard's `MainIon` adduct, or in its species' main adduct by summed signal when that differs, listed in the note as not matching its standard; its species seen only in other adducts are removed unless `GradeFilterConfig.keep_other_adducts`; `class_adducts` lets the user set a class's adduct, or `ANY_ADDUCT`), best-peak deduplication (best grade, then highest TotalSmpIDRate(%)), column standardization (`MeanArea[*]` → `intensity[*]`). The `Adducts:` cleaning message (`ADDUCT_NOTE_PREFIX`) is shown in Module 1; `MainIon` stays in the cleaned data. |
| `MSDIALCleaner` | Score threshold filtering, optional MS/MS requirement, deduplication by highest score, sample column auto-detection. |
| `GenericCleaner` | Basic cleanup: invalid lipid removal, zero column check, standard extraction. Used for Generic and Metabolomics Workbench formats. Keeps `BaseRt` when a Generic upload had a retention time column (`RT_HEADERS` in `services/standardization/generic.py`); a summed repeated name keeps its largest row's retention time. |

Configuration models (frozen Pydantic): `GradeFilterConfig` (per-class grade selections), `QualityFilterConfig` (score threshold, MS/MS flag). Results returned as `CleaningResult` dataclass.

Cleaning is dispatched via a **registry pattern** in `data_cleaning/__init__.py`: `DataCleaningService.clean_data()` looks up the format in `_CLEANER_REGISTRY` (a `Dict[DataFormat, type]` mapping) and delegates to the appropriate cleaner. Adding a new format requires only a registry entry and a new cleaner class.

#### Core Services

| Service | File | Purpose |
|---|---|---|
| `FormatDetectionService` | `format_detection.py` | Detects a `DataFormat` from column signatures, most-specific first (LipidSearch → MS-DIAL → Generic); Metabolomics Workbench is recognised only from raw text by its start/end markers, not from a DataFrame. In the app it only feeds the sidebar format-mismatch warning (`StreamlitAdapter.detect_format_mismatch()`); the format itself comes from the sidebar dropdown. |
| `DataStandardizationService` | `data_standardization.py` | Entry point that converts each format to the common schema (`LipidMolec`, `ClassKey`, `intensity[*]`); the work is in `lipid_names.py` (name standardization, class inference) and one module per format under `standardization/`. For LipidSearch 5.2 dual-polarity exports, merges each sample's positive/negative files via the alignment map. |
| `lipidsearch_alignment` | `lipidsearch_alignment.py` | Parses the LipidSearch Alignment Setting file, pairs each biological sample's positive/negative runs by raw-filename base, and merges their per-file `OriginalArea[s{cond}-{file}]` columns into flat `intensity[s1..sN]`. |
| `NormalizationService` | `normalization.py` | Four methods: internal standard (divide by standard intensity), protein (divide by protein concentration), internal standards + protein (standard then protein), total intensity (divide by per-sample total, scale by median). |
| `QualityCheckService` | `quality_check.py` | The QC decisions that change the data or the choices: the BQC high-CoV rule (`high_cov_lipids`, CoV ≥ threshold) and filter, RT availability check, correlation-eligible conditions, PCA sample removal (with `old_to_new`). The QC plots and their data come from the plotter services (see below). |
| `RetentionTimeModelService` | `retention_time_model.py` | `check()` groups species by class plus subclass tag (P-, O-, ;O2, ox), fits a robust (Tukey biweight, median-started) trend of RT on carbons and double bonds per group, and scores each species against the trend fitted without it (leave-one-out via leverage). Flags at \|score\| > 3 and ≥ 0.2 min; marks flagged low-abundance species as low signal. Never removes anything. |
| `StatisticalTestingService` | `statistical_testing.py` | Parametric (Welch's t-test, Alexander-Govern ANOVA) and non-parametric (Mann-Whitney, Kruskal-Wallis) tests with two-level correction (between-class and post-hoc). Auto mode selects parametric with log10 transform, FDR for 2+ classes, Tukey for 3+ conditions. Uses dataset-wide zero replacement for consistent detection-floor handling. |
| `ZeroFilteringService` | `zero_filtering.py` | Removes lipids exceeding configurable zero-value thresholds (default: 75% for non-BQC, 50% for BQC samples). |
| `FilterGuidanceService` | `filter_guidance.py` | What the post-upload filters mean for a design ("kept if detected in at least 1 of 3 replicates in any one condition", computed with `ZeroFilteringService.detections_needed`, the filter's own comparison) and one `FilterNotice` per setting changed from its default: zero filter, LipidSearch grades, MS-DIAL score/MS/MS, BQC CoV, retention time check (settings, species removed and kept). `ui/filter_guidance.py` shows the notices under each filter's panel (outside the expander, so they're seen while it is collapsed: warnings when loosened, notes when stricter) and lists them in the PDF cover and the LSI report as "Filters changed from defaults". The default thresholds are rules of thumb, and the wording says so. |
| `StandardsService` | `standards.py` | Standards extraction, validation, and class-to-standard mapping. |
| `ReportGeneratorService` | `report_generator.py` | Generates PDF reports from collected plots and analysis results; `ANALYSIS_PAGES` lists every analysis figure key with its page caption, cover entry and layout. |
| `LSIReportService` | `lsi_report.py` | Generates Lipidomics Standards Initiative (LSI) compliance checklists with auto-filled fields from the analysis pipeline. Supports PDF and CSV export. |

#### AI Chat Services (`services/ai_chat/`)

All services are stateless static methods. The Anthropic API key is read from `ANTHROPIC_API_KEY` (env var or `st.secrets`) at call time; the service layer never imports Streamlit.

| Service / Module | File | Purpose |
|---|---|---|
| `AIClientService` | `ai_client.py` | Anthropic SDK wrapper. `stream_tool_loop()` runs the tool-use loop (caps round-trips at 4; each turn's text starts a new paragraph) and `stream_explanation()` wraps it to yield only the prose before the code block — every tab renders through `st.write_stream`; and `extract_code_block()` to pull ` ```python ` blocks out of responses; `complete()` is one plain call (no tools, no streaming), used to write the Data Questions answer. `tests/conftest.py` makes `complete()` fail outside the eval suite, so tests stay offline. System prompts are marked for prompt caching. |
| `SandboxService` + `validate_code()` | `sandbox.py` | Runs AI-generated Python. **The security boundary is the child process**, not the parser: code executes via `sandbox_runner.py` in a separate process with no inherited environment (so `ANTHROPIC_API_KEY` is not passed to it), the limits listed under `sandbox_runner`, and a hard kill on timeout. The timeout starts when the child signals it is ready (imports and limits in place, which took ~2.9 s locally); start-up has its own `_STARTUP_TIMEOUT` (30 s). The parent decodes the child's JSON response (never pickle), reads at most `max_output_bytes` of it, and runs at most `MAX_CONCURRENT_EXECUTIONS` (2) children at once. The AST validator (import allowlist — `math`, `statistics`, `re`, the pre-loaded `pd`/`np`/`px`/`go`, and the analysis submodules in `ANALYSIS_MODULES` (`scipy.stats`, `sklearn.decomposition`, …, never whole packages); block-list of dunders and dangerous builtins) and the curated `_SAFE_BUILTINS` map run in front as defense-in-depth — never sufficient alone, since `pd`/`np` expose real modules by ordinary attribute access. Returns `SandboxResult(success, figure, result_df, stdout, error_message, execution_time, startup_time, methods)`. |
| `sandbox_runner` | `sandbox_runner.py` | The child-process entry point (`python -m app.services.ai_chat.sandbox_runner <fd>`): reads a pickled request from stdin (written by the app), hardens itself, executes the code, and writes a JSON response to a dedicated pipe. Hardening fails closed: it refuses to run as root (exempt from `RLIMIT_NPROC`; the image runs as the unprivileged `app` user), sets `RLIMIT_FSIZE` 0 → no file writes, `RLIMIT_CPU`, `RLIMIT_NPROC` 0 → no new processes, `RLIMIT_AS` → memory cap (Linux only; macOS cannot lower it), reads each back, then installs an audit-hook read guard and neuters `socket` in place. If any step fails, the code is not run. The read guard and socket patch are in-process Python hooks, which native code could get around. Covered end to end by `tests/unit/test_sandbox_isolation.py`. |
| `ColumnDetectorService` | `column_detector.py` | The AI Studio sidebar's column reading: sends an upload's shape, column types, non-null and distinct counts and first 3 rows (`describe`) and gets back one JSON object, `ColumnRoles`: wide (lipid column, sample columns = numeric columns minus those the AI calls non-samples) or long (lipid, sample and intensity columns). `parse` refuses any answer naming a column the file lacks or a sample / intensity column without numbers. `AIStudioWorkflow.detect_column_roles` returns None on any failure, and the adapter's `studio_column_roles` asks once per upload (cached in `studio_ai_columns`, cleared with the data), counted as one AI message. Pipeline imports keep the pipeline's columns and experiment (rules, auto-confirmed) unless raw data the pipeline never standardized (no `intensity[*]`/`concentration[*]` columns), which is read like an upload. The sidebar's rules stand in whenever it is None. The user checks every reading: a wide one pre-fills the editable sample picker, and a long one can be overruled (`studio_long_layout_radio`). The Transform tab's opening message and the AI's pre-analysis come from the same reading (`diagnose_format(df, roles, long_overruled)`, via the adapter's `studio_transform_reading`), rebuilt while its conversation is empty if the reading changes (`chat_transform_basis`). |
| `SchemaExtractorService` | `schema_extractor.py` | Builds a compact textual schema (column names, dtypes, example values) for inclusion in prompts — keeps raw data out of the API call. |
| `DataTransformerService` | `data_transformer.py` | Drives the CSV → Generic format transformation: builds prompt context, calls AI, runs the returned code in the sandbox, validates that the output is Generic-shaped, refuses metadata kept as sample columns (unless the user keeps them: `keep_columns`, offered via `metadata_columns` and the Transform tab's "Keep … as samples" button, which re-runs the code with `AIChatWorkflow.keep_transform_columns`) and values moved to another lipid. Returns `TransformationResult(success, result_df, explanation, code, sandbox_result, validation_errors, report)`; `report` (`compare_to_upload`) is the app's own count of lipids kept/removed, columns dropped and values changed, shown with the preview. |
| `check_values_stay_with_their_lipid` / `check_lipid_table` | `output_checks.py` | Catch an AI table whose values moved to another lipid (columns combined by index after a filter): an output row that is an exact copy of a *different* lipid's source row, matching lipids and columns by name. The transform runs it on `result_df`; Data Questions runs `check_lipid_table` (names in any text column or the index; summary tables pass unchecked) and withholds a failing table, returning the reason to the model. `numbers_not_computed` lists numbers the explanation states that the code never printed, returned or plotted (Ask Your Data turns carry them as `unverified_numbers`; logged in schema 4, not shown). `check_direction_colors` warns, in the answer, when a chart's up/down legend colors contradict the sign of its values. |
| `codebase_tools` | `codebase_tools.py` | Tool definitions for the Anthropic tools API plus an `execute_tool` dispatcher. Four read-only tools, each path-validated against an allowlist (`src/app`, `tests`, plus `CODEBASE.md` and the two tracked papers in `docs/`; never the whole folder, which also holds untracked local notes) with output capped at 8 KB (40 KB for documentation): `search_codebase`, `read_file_section`, `list_files`, `read_documentation` (paper, supplementary methods, release notes, CODEBASE, etc.). |
| `knowledge_base` | `knowledge_base.py` | `get_app_knowledge()` — condensed reference (formats, modules, terminology) injected into system prompts so the assistant doesn't need to query the codebase for basic context. |
| `prompt_templates` | `prompt_templates.py` | Per-mode system prompts (`data_transform_system_prompt`, `data_questions_system_prompt`, `lipidcruncher_questions_system_prompt`) and `build_transform_context` / `build_diagnostic_context` helpers. Includes `METHODOLOGY_CLARIFICATION_RULES` so the AI clarifies methodology before running aggregations or ratios. |
| `prompt_examples` | `prompt_examples.py` | Few-shot example prompts shown as clickable buttons in each AI Studio tab. |
| `UsageLimitService` | `usage_limits.py` | AI Studio usage limits, counted in the app process (not session state, so "Reset Chat", a new conversation or a reload cannot reset them), per UTC day: 50 messages / 20 code executions per browser session, 150 messages per client address, 1,000 messages for the whole app. `refusal()` before rendering the input, `start_turn()` checks and counts atomically, `record_execution()`. The adapter supplies the session id and the client address (last `X-Forwarded-For` entry, which the ALB appends; `st.context.ip_address` is the ALB's own). In memory and per process, so not a spending cap: **set a spend limit on the Anthropic workspace** as the backstop. |
| `interaction_logger` | `interaction_logger.py` | Emits one JSON record per chat turn and per feedback event to stdout (shipped to CloudWatch Logs by the container's `awslogs` driver). A turn record (schema 2) holds the question, answer, code, outcome flags, model id, a dataset descriptor (`describe_dataset` — shape and column names, not the table's values, though answers and printed output can quote them), the prior conversation (last 20 messages, truncated) and a summary of the figure (`summarize_figure`: trace types, names, point counts and titles, never the plotted values; schema 3). Pure — the UI/adapter supplies the fields, including an anonymous session id; emission failures are swallowed so logging can never break a turn. `scripts/pull_ai_logs.py` + `scripts/feedback_viewer.py` read the records back. The AI Studio page tells users what is logged (`_DATA_USE_NOTICE`). How long CloudWatch keeps the records is the log group's retention setting, which is infrastructure, not code: unset, they are kept indefinitely. |

Exception hierarchy in `ai_chat/exceptions.py`:

```
AIChatError (base)
├── AIClientError       — API authentication / SDK / network failures
└── SandboxError        — code rejected by AST validator or runtime failure
```
#### Isotope Correction (`services/isotope_correction/`)

The stable isotope tracing module. Runs the real **IsoCorrectoR** R/Bioconductor package via an `Rscript` subprocess (no `rpy2`) — the app is Python, IsoCorrectoR is R.

| File | Purpose |
|---|---|
| `service.py` | `IsotopeCorrectionService.run_correction()` — writes the three input DataFrames + a JSON config to a temp dir, invokes the R wrapper, parses the CSV outputs back into a `CorrectionResult` (corrected intensities, fractions, mean enrichment, residuals, raw data, run log). |
| `run_isocorrector.R` | **Bundled, trusted** R wrapper: reads the JSON config, calls `IsoCorrection()`, writes outputs. The executed R is *ours*; the user supplies data files, not code (so the AI-sandbox boundary does not apply). Passed file-path **arguments**, never shell-interpolated. |
| `validation.py` | Pure-Python structural validation of the three files *before* R runs (molecule-name consistency, numeric intensities, and a resolution-mode/ID-format check that catches UHR-vs-standard mismatches with an actionable message). |
| `input_builder.py` | Writes the Molecule and Element files from the Measurement file. `molecule_table()` lists its lipids with a suggested neutral formula (`lipid_formula()`: per-class backbone + chains, so the formula is the full one, labelled atoms included), ion form and labelled-atom count (the heaviest isotopologue measured); `build_input_files()` turns the user-checked table into the two files: ion formula + `Lab<element><n>`, and natural abundances (`NATURAL_ABUNDANCE`) for every element present plus the tracer's mass shift and purity. Unknown classes get a blank formula for the user to type in. |
| `r_runtime.py` | `find_rscript()` / `check_isocorrector_available()` / `require_isocorrector()` — graceful detection so the rest of the app runs where R is absent. |
| `exceptions.py` | `IsotopeError` → `RRuntimeError` (R missing, crashed or timed out; message ends with the tail of stderr) and `IsotopeInputError` (IsoCorrectoR rejected the inputs; message is its reason, from the wrapper's `ISOCORRECTOR_ERROR:` line). Structural problems are caught earlier by `validate_inputs`. |

#### Plotting Services (`services/plotting/`)

Each module provides a static service class that returns Plotly or Matplotlib figures. They share conventions: static methods only, no Streamlit imports, validate inputs, return `go.Figure` or `plt.Figure`.

Shared utilities live in `_shared.py`: `p_value_to_marker()` (significance strings), `generate_class_color_mapping()` / `generate_condition_color_mapping()` (consistent color assignment: classes from the 20-color `CLASS_COLORS`, conditions from the named scheme in `CONDITION_PALETTES` in `constants.py`, chosen in the sidebar's "Color scheme" picker and passed down as `palette`), `tint()` / `outlined_marker()` (bars and boxes colored by condition fill with a light tint and are outlined in the color), and `validate_dataframe()` (non-null, non-empty, required columns).

| Service | Output |
|---|---|
| `BoxPlotService` | Missing value bars + concentration box plots |
| `BQCPlotterService` | CoV scatter plot (high-CoV lipids highlighted) |
| `CorrelationPlotterService` | Pairwise Pearson correlation heatmap |
| `PCAPlotterService` | PCA biplot colored by condition |
| `RetentionTimePlotterService` | Single and multi-class RT scatter plots; observed vs. predicted RT for the consistency check (`plot_model_fit`) |
| `StandardsPlotterService` | Internal standards visualization |
| `BarChartPlotterService` | Mean ± std per condition per class (with optional stats) |
| `PieChartPlotterService` | Class composition per condition |
| `SaturationPlotterService` | Saturation degree distribution |
| `ChainLengthPlotterService` | Carbon chain length and double bond bubble charts |
| `FACHPlotterService` | Fatty acid composition heatmap |
| `IsotopologuePlotterService` | Isotope tracing: one molecule's corrected fractions as stacked bars per sample, grouped by condition; conditions and replicates are read from sample names (`WT_13C_1` is replicate 1 of `WT_13C`) and can be regrouped in an editable table; optionally rescales the shown isotopologues to 100% |
| `PathwayVizPlotterService` | Interactive Plotly metabolic pathway network (data-driven, editable layout, 28 lipid classes) |
| `VolcanoPlotterService` | Fold-change vs. p-value scatter; per-lipid bar/box panels with a dot per sample and significance brackets, one for the volcano's two conditions or one per given pair (`lipid_distribution.py`) |
| `LipidomicHeatmapPlotterService` | Heatmaps in four modes — `regular`, `clustered` (Ward hierarchical clustering), `class_grouped` (one row per species, blocked by class, paged), `class_aggregated` (one row per class) — coloured by row Z-score or by log2 fold change against a control condition; under `class_grouped` + log2FC, species are sorted within each block by mean fold change |

### Workflows

Located in `src/app/workflows/`. These orchestrate multi-step pipelines by calling services in sequence. Pure logic — no Streamlit.

| Workflow | Key Method | What It Does |
|---|---|---|
| `DataIngestionWorkflow` | `run()` → `IngestionResult` | Format detection (only if no format is given) → cleaning → standards validation. Returns cleaned DataFrame + internal standards + messages. Zero filtering is not part of it: it runs afterwards in `ui/zero_filtering.py`, called from `main_app.py`, with thresholds the user adjusts. |
| `NormalizationWorkflow` | `run()` → `NormalizationWorkflowResult` | Validates inputs → preserves essential columns (CalcMass, BaseRt) → applies normalization → restores columns. `adduct_mismatches()` lists classes whose chosen standard was measured in another adduct (`MainIon`) than their species; the mapping UI shows them as warnings. |
| `QualityCheckWorkflow` | Individual step methods | Non-sequential: `validate_inputs()`, `high_cov_lipids()`, `apply_bqc_filter()`, `check_retention_time_availability()`, `check_retention_time_model()`, `exclude_rt_flagged()`, `get_eligible_correlation_conditions()`, `remove_samples()`. The QC plots are built by the adapter calling `BoxPlotService`, `BQCPlotterService`, `CorrelationPlotterService` and `PCAPlotterService`; `tests/integration/test_module2_pipeline.py` drives that same path. |
| `AnalysisWorkflow` | Individual analysis methods | Non-sequential: `run_bar_chart()`, `run_pie_charts()`, `run_saturation()`, `run_chain_length()`, `run_fach()`, `compute_pathway_data()` (the pathway page draws the diagram itself, with the user's layout edits), `run_volcano()`, `run_heatmap()`, `run_lipid_panels()` (per-lipid panels for any number of conditions, tested by `StatisticalTestingService.run_lipid_level_tests()`, the bar chart's tests with each lipid as a class). |
| `AIChatWorkflow` | One module per chat mode (`ai_transform.py`, `ai_data_questions.py`, `ai_lc_questions.py`; the facade in `ai_chat.py` inherits their classes and re-exports the result types) | Orchestrates the AI Studio chat loop. `diagnose_format()` decides if a CSV needs transformation. Per-mode session starters (`start_transform_session`, `start_data_questions_session`, `start_lc_questions_session`) and streaming message handlers (`stream_transform_message`, `stream_data_questions_message`, `stream_lc_questions_message`). Each appends the user message to an immutable `ChatSession` and returns `(text_generator, finalize)`: the UI streams the generator, then `finalize()` runs any returned code in the sandbox, appends the assistant message and returns a typed result (`TransformStepResult`, `DataQuestionsStepResult` — with `result_df` and `figure`); the LC questions handler returns `(session, stream)` and the UI appends the answer. `diagnose_format()` returns `FormatDiagnosticResult`. Tests drive turns the same way (`tests/ai_turns.py`). |
| `AIStudioWorkflow` | Individual step methods | The AI Studio's data setup: `read_upload()` (delimiter + format, Workbench recognised from its text), `is_blocked_standard_format()`, `raw_import_frame()` / `import_setup()` (which frame, experiment and BQC label a pipeline import brings over), `detected_sample_columns()`, `plain_long_columns()` / `wide_from_long()` (a long upload with one value per lipid and sample is turned into a column per sample in the sidebar, and Transform to Generic then works on that table; anything else goes to Transform to Generic), `apply_user_experiment()` (renames each condition's samples to contiguous `{prefix}[s1..sN]`, and the lipid column to `LipidMolec`, adding a `ClassKey` read from the names when the file has none), `apply_snapshot()`, `derive_experiment()`. `AIStudioAdapter` and the `ui/ai_studio/` sidebar call it. |
| `PipelineAPI` | Instance methods, injected as `lc` | Not a workflow but a workflow-layer facade: gives AI-generated sandbox code the pipeline's own analytics instead of re-invented heuristics — `conditions()`, `samples_for()`, `regroup()` (an `lc` over the same data with conditions pooled or left out, sharing `methods_used`), `compare_species()`, `compare_classes()`, `class_summary()`, `correlations()` (vectorized species-by-species Pearson, zeros as not detected like the QC correlation), and one method per Module 3 analysis (`bar_chart()`, `pie_charts()`, `saturation()`, `chain_length()`, `fatty_acid_composition()`, `pathway()`, `volcano()`, `heatmap()`), each returning an `LCResult`; `combine_pies()`, which stacks the pies `pie_charts()` returned into one figure as the Pie Charts page shows them (a turn displays one figure), each pie keeping its own legend; plus `colored_bars()`, a plotting helper that colors each bar from its own row (so a re-sort cannot miscolor it). |
| `IsotopeTracingWorkflow` | `run()` → `IsotopeTracingResult` | Validate the three input files → run `IsotopeCorrectionService` → typed result (success + `CorrectionResult`, or `validation_errors` / `error_message`). Separate from the lipidomics pipeline. |

### Adapter

`src/app/adapters/streamlit_adapter.py` — the `StreamlitAdapter` class is the one facade the UI calls. `SessionState` and `_STAGES` live in `session_state.py`; the sidebar's manual-regroup snapshot and sample-exclusion memory (`begin_regroup` / `apply_regroup` / `undo_regroup`, `restore_excluded_samples` / `save_excluded_samples`) in `sidebar_state.py`; the cached wrappers in `module1_cache.py`, `qc_cache.py` and `analysis_cache.py`; and the AI Studio's state and stage keys in `ai_studio.py`, its tabs' AI calls, usage limits and turn log in `ai_chat_calls.py`, and the isotope page's in `isotope.py`. `StreamlitAdapter` inherits all of their classes (and `SessionState` the two pages' state classes) (`tests/unit/test_adapter_facade.py` checks every `StreamlitAdapter.<name>` in use resolves). It provides:

- **`SessionState` dataclass** — defines all session state keys with defaults and documents ownership (which UI file manages which keys).
- **`initialize_session_state()`** — populates `st.session_state` from `SessionState` defaults on first run.
- **Stage registry (`_STAGES`) and `invalidate_from(stage)`** — every session key (SessionState field, widget key, plain key or f-string key prefix) belongs to one pipeline stage: `upload` → `standardize` → `experiment` → `processing` → `report` → `ai_studio` → `isotope` → `qc` → `analysis` (the AI Studio and isotope stages sit before `qc` so every main-app reset clears them but Next / Back do not). `invalidate_from(stage)` clears that stage and every later one. The resets below are built on it.
- **`reset_data_state()`** — clears every stage (full reset on new upload / Back to Home); `reset_format_derived_state()` clears from `standardize`; `reset_to_experiment_setup()` from `experiment`.
- **Navigation actions** — `go_to_quality_check()` (Next), `back_to_data_processing()` (both clear from `qc`) and `back_to_home()`; `main_app.py` and the UI test scripts call these rather than resetting state themselves.
- **Widget value preservation** — `restore_widget_value()` / `save_widget_value()` persist widget selections across module navigation.
- **Cached wrappers** — every workflow/service call that should be cached is wrapped with `@st.cache_data` and custom hash functions for Pydantic models and DataFrames.
- **AI Studio state** — `chat_studio_df`, `chat_studio_df_original`, `chat_studio_df_converted` (the sidebar's conversion of a long upload, which the Transform tab reads instead of the original), `chat_studio_experiment`, `chat_studio_pipeline_source`, `studio_applied_snapshot` (set when the user confirms the inputs; the gate Ask Your Data checks), plus per-tab conversations `chat_lc_questions_session`, `chat_data_questions_session`, `chat_transform_session`, their intro context (`chat_transform_diagnostic`) and results (`chat_questions_outputs` — message index → that turn's (table, figure) — `chat_transform_result` with its `chat_transform_report`, `chat_transform_refused_metadata` / `chat_transform_kept_columns` (sample columns refused for metadata-like names / kept by the user for the conversation)). Per-turn UI keys: `chat_pending_prompt_{lc,dq,transform}` (an example or Retry prompt to send next), `chat_{tab}_last_error` / `chat_{tab}_failed_input` (`_turn_errors.py`; LC uses `chat_lc_retry_input`), `chat_turn_ids` / `ai_feedback_logged` (feedback widgets) and `ai_log_session_id` (the anonymous session id used for logs and usage limits, in no stage, so no reset clears it). The usage counters are not in session state at all (`usage_limits.py`).
- **AI streaming wrappers** — `stream_ai_transform()`, `stream_ai_viz()` and `stream_ai_data_questions()` return `(explanation_generator, finalize)`: the UI streams the explanation through `st.write_stream`, then calls `finalize()` to run the code and get the typed step result. `stream_ai_lc_questions()` returns `(session_with_user_message, text_chunk_generator)` — no code to execute, so the UI just accumulates the text. `get_cached_lc_answer()` / `set_cached_lc_answer()` cache the canonical answers to the example LipidCruncher questions (instant repeats, and a fallback when the API is down), `log_ai_turn()` logs a completed turn (adding the model id, the dataset descriptor from session state, the prior conversation and the figure) and `log_ai_feedback()` records thumbs / comments.
- **Isotope tracing** — `run_isotope_correction()` wraps `IsotopeTracingWorkflow` for the isotope page.
- **Cross-page widget preservation** — `preserve_main_app_widgets()` / `preserve_ai_studio_widgets()` snapshot widget values into `_nav_preserved_*` keys before navigation; `restore_navigation_widgets()` re-hydrates them on return. Required because Streamlit garbage-collects widget keys when their owning page is not rendered.

### UI

Located in `src/app/ui/`. Presentation layer that calls adapter/workflow (and in places service) methods and renders results.

**Sidebar components** (`ui/sidebar/`):
| File | Responsibility |
|---|---|
| `file_upload.py` | CSV upload widget, sample data loader |
| `column_mapping.py` | Displays standardized column names, MS-DIAL sample override |
| `experiment_config.py` | Number of conditions, condition labels, sample counts |
| `sample_grouping.py` | Assign samples to conditions, BQC label selection |
| `confirm_inputs.py` | Final confirmation checkbox before processing |

**Main content** (`ui/main_content/`):
| File | Responsibility |
|---|---|
| `data_processing.py` | Format docs, filter config, ingestion pipeline, filtered data display |
| `internal_standards.py` | Review/edit auto-detected standards, upload custom standards |
| `normalization.py` | Normalization method selection, standard mapping, protein input |
| `quality_check.py` | All QC steps rendered with interactive controls |
| `lsi_report.py` | LSI compliance checklist generation and export (PDF/CSV) |
| `analysis/` | Subpackage with one module per analysis type (`_bar_chart.py`, `_volcano.py`, etc.) plus shared utilities. The pathway module is decomposed into `_pathway.py` (main rendering), `_pathway_state.py` (session state accessors), and `_pathway_editor.py` (layout customization panel). |

**Static content** (`ui/content/`): Documentation text for processing steps, normalization methods, sample data descriptions, standards help, and analysis methodology (statistical testing guide, saturation profile calculations).

**Utilities**: `landing_page.py` (home page), `format_requirements.py` (format-specific column requirements), `zero_filtering.py` (interactive threshold sliders), `filter_guidance.py` (filter notices on screen and the reports' list of changed filters), `standards_plots.py` (standards visualization), `download_utils.py` (SVG/CSV export helpers), `sample_labels.py` (original-name vs s-label display switch), `color_scheme.py` (the condition color scheme picker; pages pass `current_palette()` to the adapter), `sample_names.py` (sample display-name mapping), `st_helpers.py` (shared UI helpers: export buttons, section headers, widget persistence).

**AI Studio** (`ui/ai_studio/` + `ui/ai_chat/`; `ui/ai_studio_page.py` is the entry point `main_app.py` imports). Data logic is in `AIStudioWorkflow`; the Studio's session-state writes (upload, import, applied experiment, reset, leaving the page) are `AIStudioAdapter` methods. The sidebar widgets handle their own keys.
| File | Responsibility |
|---|---|
| `ai_studio/page.py` | Top-level page: notices, data preview, the tabs, round-trip navigation back to the main app. Carries the two page-level help expanders (*How to use the AI Studio*, *How the AI works — and its limits*); each tab module carries its own *About this tab* expander. |
| `ai_studio/data_source.py` | Sidebar uploader and import from the main pipeline (QC-filtered / Normalized / Raw); the advisory that replaces the setup when an upload is LipidSearch, MS-DIAL or Metabolomics Workbench. |
| `ai_studio/sidebar.py` | The rest of the sidebar, mirroring the main app's: Sample Columns, Assign Conditions, Exclude Samples, BQC, Confirm Inputs, and the apply step (re-applied only when its snapshot changes, which restarts the Ask Your Data chat). |
| `ai_studio/tabs.py` | The three tabs and when each is open: Ask Your Data behind the "Confirm" step (Raw imports included), Transform once there is a file (not for Normalized / QC-filtered imports). |
| `ai_chat/chat_panel.py` | The `display_*` entry points (start each tab's conversation, then delegate to its `_*_ui.py`) and the helpers the tabs share: `render_messages`, `render_example_prompts`, `usage_refused` / `start_turn_refused` (usage limits), `next_user_input`, and `run_code_turn` (one streamed turn of Ask Your Data / Transform: stream, `finalize()` — with `answer_streams`, `finalize(on_answer=…)` shows the written answer as it streams — the tab's `on_result`, logging, Retry on failure); `render_messages(session, outputs=…)` draws each message's own table and figure. |
| `ai_chat/_lipidcruncher_questions_ui.py` | Tab 1 — Q&A about LipidCruncher itself. |
| `ai_chat/_data_questions_ui.py` | Tab 2 — Ask Your Data: questions about and figures of the loaded DataFrame, each message with its own table and figure. |
| `ai_chat/_data_transform_ui.py` | Tab 3 — CSV → Generic format transformation, with download of the result. |
| `ai_chat/_interaction_log.py` | `record_turn()` (one structured log record per turn) and `render_feedback()` (thumbs up/down + optional comment under each assistant message). |
**Isotope tracing page** (`isotope_tracing_page.py`): a standalone page (route `Page.ISOTOPE_TRACING`, reached from the landing-page mode choice) for the stable isotope tracing workflow — three file uploaders (or the Measurement uploader plus an on-page builder that generates the Molecule and Element files) + sample-data loader, a settings panel mapping 1:1 to `IsotopeCorrectionConfig`, in-app help expanders (*How to Run a Correction* with a rejection-message → fix table, *Input File Requirements*, *About Isotope Correction*), run button, result tables with per-table CSV download and a *How to Read These Tables* expander explaining each IsoCorrectoR output and what a healthy run looks like, run-log expander, and a graceful "R runtime unavailable" notice.

---

## Supported Data Formats

| Format | Enum Value | Detection Signature | Key Columns |
|---|---|---|---|
| LipidSearch | `LIPIDSEARCH` | Flat `MeanArea[*]` (5.0 / sample-grouped 5.2) **or** per-file `OriginalArea[s{cond}-{file}]` (5.2 dual-polarity, condition-grouped — requires the Alignment Setting file) + required metadata | `LipidMolec`, `ClassKey`, `BaseRt`, `CalcMass`, `TotalGrade`, `MeanArea[s1]`… / `OriginalArea[s1-1]`… |
| MS-DIAL | `MSDIAL` | `Metabolite name` + signature columns OR `Alignment ID` | `Metabolite name`, `Ontology`, `Total score`, sample columns auto-detected |
| Generic | `GENERIC` | Lipid names in first column + numeric data | `LipidMolec`, `ClassKey`, numeric sample columns |
| Metabolomics Workbench | `METABOLOMICS_WORKBENCH` | `START`/`END` text markers | Comma-separated CSV with metadata headers |

The format is chosen in the sidebar dropdown, not detected. Detection (LipidSearch → MS-DIAL → Generic, most specific first) only feeds a sidebar warning when the file looks like a different format; it is skipped for Metabolomics Workbench uploads, which are parsed from text before that check.

### Lipid Name Nomenclature (LIPID MAPS)

All lipid names are standardized to [LIPID MAPS shorthand notation](https://www.lipidmaps.org/) (Liebisch et al. 2020):

| Feature | Old Format | LIPID MAPS Format |
|---------|-----------|-------------------|
| Class separator | Parentheses: `PC(34:1)` | Space: `PC 34:1` |
| Chain separator (general) | Underscore: `PC(16:0_18:1)` | Underscore: `PC 16:0_18:1` |
| Chain separator (sphingolipids) | Underscore: `Cer(d18:1_24:0)` | Slash: `Cer 18:1;O2/24:0` |
| Hydroxyl notation | `;2O` | `;O2` (element before count) |
| Lyso species | `LPC(20:0_0:0)` | `LPC 20:0` (phantom chain removed) |
| Chain ordering | Alphabetical | Ascending by carbon count, then double bonds |

Nomenclature functions live in `lipid_nomenclature.py`: `parse_lipid_name()`, `normalize_hydroxyl()`, `sort_chains_lipid_maps()`, `remove_phantom_chains()`, `format_lipid_name()`. All lipid class sets (`SPHINGOLIPID_CLASSES`, `SINGLE_CHAIN_CLASSES`, `LYSO_CLASSES`) are `frozenset` for immutability. The functions are re-exported from `constants.py` for backward compatibility.

---

## Session State Management

All session state is managed through the `SessionState` dataclass in `adapters/session_state.py`. Key principles:

1. **Single ownership** — each key is owned by exactly one UI file (documented in `SessionState` docstring) and belongs to exactly one stage in `_STAGES`. A new widget key must be added to its stage; `tests/unit/test_streamlit_adapter.py::TestStageRegistry` fails on a literal `key='...'` that is not registered.
2. **Stage invalidation** — `invalidate_from(stage)` clears a stage and everything after it; `clear_stage(stage)` clears one (the AI Studio and isotope pages use it for their own state). `tests/ui/test_reset_matrix.py` pins what each trigger clears (regenerate `reset_matrix.json` with `UPDATE_RESET_MATRIX=1` after an intended change).
3. **Widget preservation** — when the user navigates between modules, widget values are saved to `_preserved_*` keys and restored on return. Cross-page navigation between the main app and AI Studio uses a separate `_nav_preserved_*` snapshot via `preserve_main_app_widgets()` / `preserve_ai_studio_widgets()` / `restore_navigation_widgets()`.
4. **Cascade resets** — navigating back to Module 1 resets both QC and Analysis state. Going home resets everything.
5. **Page routing** — the active page is controlled by a `Page` enum (`LANDING`, `APP`, `AI_STUDIO`, `ISOTOPE_TRACING`) stored in `st.session_state.page`; aliases `PAGE_LANDING`, `PAGE_APP`, `PAGE_AI_STUDIO`, `PAGE_ISOTOPE_TRACING` are exported from `constants.py` for backward compatibility.

**Important state keys and their flow:**

```
raw_df → standardized_df → processing_frame.df → cleaned_df → normalized_df → QC output → analysis input
```

Each DataFrame flows forward through the pipeline. In Module 1, `main_app` passes each step's output to the next and writes `cleaned_df` and `intsta_df` once per run: `cleaned_df` is `DataIngestionWorkflow.analysis_frame(zero-filtered data, active standards)` (sorted by class, without any lipid used as a standard), which is both the "Final Filtered Data" table and normalization's input. `processing_frame` is a `SampleFrame`: `standardized_df` minus any samples excluded in the sidebar, with the experiment, names and origins of the renumbered survivors. In `_display_module2_and_3` (`main_app.py`) QC runs on `normalized_df` and its output goes straight to the analyses; `qc_continuation_df` is still written but nothing in the app reads it. On entry to Module 2, `_module1_handoff` freezes the setup Module 1 ran with (`qc_input_frame`, `qc_input_bqc_label`), so a later sidebar exclusion or regroup only shows a warning instead of being paired with the already-normalized data. PCA exclusion renumbers `qc_input_frame` into `qc_frame`. `ui/sample_labels.py` reads each label space's names from these frames; `tests/ui/test_sample_identity.py` pins that every per-sample value follows its sample through all three renumberings.

Downstream state is cleared by explicit resets: a new upload or sample-data load calls `reset_for_new_source()` (which runs `reset_data_state()` and clears the cache), a format change calls `reset_format_derived_state()`, the sidebar "Reset session" button calls `reset_to_experiment_setup()`, "Back to Home" calls `reset_data_state()`, and the Next/Back buttons between modules call `go_to_quality_check()` / `back_to_data_processing()`, which clear the `qc` and `analysis` stages. One stage also clears its results when its input changes: `StreamlitAdapter.track_inputs(stage, *inputs)` fingerprints what a stage is computed from and resets its `derived` fields (and later stages') when that differs from the last run, keeping the user's settings. The analysis module tracks its data, experiment, BQC label and shown sample names, so a Quality Check change cannot leave other pages' figures (and LSI statistics) in the reports.

The isotope tracing page owns the `iso_`-prefixed keys (`iso_measurement_df`, `iso_molecule_df`, `iso_element_df`, `iso_result`, and `iso_result_key`, the inputs + settings the result belongs to), the `isotope` stage of `_STAGES`, cleared with `clear_stage('isotope')` when leaving the page.

---

## Testing

### Configuration

```ini
# pytest.ini
[pytest]
pythonpath = src scripts
testpaths = tests
```

This allows imports like `from app.services.normalization import NormalizationService` in tests.

### Test Organization

| Directory | Scope |
|---|---|
| `tests/unit/` | Individual services, models, workflows, plotters, adapter, sandbox isolation |
| `tests/integration/` | End-to-end pipeline per module, AI tool use, isotope golden run |
| `tests/ui/` | Streamlit component rendering (AppTest framework) |

### Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Specific test file
pytest tests/unit/test_normalization.py -v

# Integration tests
pytest tests/integration/ -v

# With coverage
pytest tests/ --cov=src/app --cov-report=term-missing
```

### Test Patterns

- **Service tests** — pure function testing, no mocking needed. Create test DataFrames, call static methods, assert results.
- **Workflow tests** — integration-style, testing multi-step pipelines with realistic data.
- **UI tests** — run small wrapper scripts through Streamlit's `AppTest` (`streamlit.testing.v1`) and inspect widgets and `session_state`; the wrapper scripts and app fixtures live in `tests/ui/conftest.py`. `test_file_upload.py` calls the upload helpers directly instead.
- **Fixtures** — `tests/conftest.py` provides `make_experiment()` / `make_dataframe()` factories and `ExperimentConfig` fixtures; `tests/integration/conftest.py` has helpers that load each sample dataset.

### Sample Datasets

`sample_datasets/` contains one test CSV per format, used by both the test suite and the app's "Load Sample Data" feature. The `isotope_tracing/` subfolder holds the IsoCorrectoR golden dataset (the three input files plus `golden_output/`), used by the sample-data loader and the R-gated parity test.

---

## Deployment

### Docker

```bash
# Build (add --build-arg WITH_R=1 for the stable isotope tracing page)
docker build -t lipidcruncher .

# Run
docker run -p 8501:8501 lipidcruncher
```

The Dockerfile uses `python:3.11-slim`, installs `poppler-utils` (for `pdf2image`, which renders the landing page's module PDFs) and, only with `--build-arg WITH_R=1`, R + Bioconductor + IsoCorrectoR + `jsonlite` (for the stable isotope tracing module; without it that page reports R as unavailable), and runs `streamlit run src/main_app.py` as the unprivileged `app` user (the AI Studio sandbox refuses to run code as root).

**One image, many deployments.** There is a single Dockerfile; what an image contains is decided by the branch it is built from, and deployments are separated by ECR tag and ECS service rather than by a second Dockerfile. Build for Fargate with `--platform linux/amd64`. The R layer dominates a cold build but sits before the application `COPY`, so it stays cached across app changes. `ANTHROPIC_API_KEY` is injected at run time (ECS `secrets`), never baked into the image; without it every page works except the AI Studio.

### Local Development

```bash
source lipidcruncher_env/bin/activate
streamlit run src/main_app.py
```

The app runs on port 8501 by default. Server settings live in `.streamlit/config.toml`; `maxUploadSize = 1024` sets the 1 GB upload cap, and the sidebar reads it back with `st.get_option("server.maxUploadSize")` rather than hard-coding a number.

---

## Troubleshooting

### Common Issues

**"No normalized data available"** — The user tried to access Module 2 without completing normalization in Module 1. Ensure `normalized_df` is set in session state before navigating.

**File not read correctly / wrong format** — The format comes from the sidebar dropdown (mapped to a `DataFormat` by `resolve_format_enum()` in `constants.py`), not from detection. Check that the selected format matches the file and that the file has the expected columns (`ui/format_requirements.py`). `FormatDetectionService.detect_format()` only drives the sidebar warning shown when the file looks like another format (`StreamlitAdapter.detect_format_mismatch()`); it checks LipidSearch, then MS-DIAL, then Generic, and is skipped for Metabolomics Workbench.

**Internal standards not detected** — The regex patterns in `constants.py` (`INTERNAL_STANDARD_LIPID_PATTERNS`) define what's recognized. If a lab uses non-standard naming, the patterns may need to be extended.

**Caching issues** — If the app shows stale data after code changes, clear the Streamlit cache (`st.cache_data.clear()`) or restart the app. The adapter's `@st.cache_data` decorators cache based on input hashes.

**Session state key errors** — All valid keys are defined in the `SessionState` dataclass. If a key is missing, ensure `StreamlitAdapter.initialize_session_state()` runs before any access (it's called at module level in `main_app.py`).

**Statistical tests return NaN** — This happens when a condition has too few samples or all values are identical. The `StatisticalTestingService` handles this gracefully but the UI should indicate it.

**BQC steps unavailable** — BQC assessment requires BQC samples to be labeled during experiment configuration. If no BQC label is set, BQC-related QC steps are skipped.

**PDF report generation fails** — Reports are built with `reportlab`, and Plotly figures are rasterized with `kaleido` (`report_generator.py`); check that `kaleido` is installed (`pip install kaleido`). Poppler (`brew install poppler` on macOS) is only needed for the landing page's module images.

**AI Studio: "ANTHROPIC_API_KEY environment variable is not set"** — Set the key in your shell (`export ANTHROPIC_API_KEY=...`) or add it to `.streamlit/secrets.toml` as `ANTHROPIC_API_KEY = "..."`. `main_app.py` copies the secret into `os.environ` at startup so the service layer can read it.

**AI Studio: "Import of '...' is not allowed"** — The AI generated code that uses an import outside the sandbox whitelist. Either ask the AI to rewrite without that library, or add the submodule to `ANALYSIS_MODULES` in `services/ai_chat/sandbox.py` if it is genuinely needed and compute-only (the prompts list that tuple).

**AI Studio: empty figure / no result** — `AIChatWorkflow` detects empty Plotly figures and surfaces the generated code below the empty plot for troubleshooting; usually a filter, group-by, or column-name mismatch eliminated all rows before plotting.

### Debugging Tips

- **Check session state**: In a Streamlit callback or after an error, inspect `st.session_state` to see what data is available at each stage.
- **Test services in isolation**: Since all services are pure static methods, you can test any business logic in a Python REPL without running Streamlit.
- **Check the adapter**: If a cached result seems wrong, the issue is usually in the hash function or the cache key. Look at the `@st.cache_data` wrappers in `adapters/*_cache.py`.

---

## Extending the Application

### Adding a New Analysis Type

1. **Create a plotting service** in `services/plotting/new_plot.py` with a static method returning a Plotly/Matplotlib figure.
2. **Add a method** to `AnalysisWorkflow` in `workflows/analysis.py` that calls the new service.
3. **Add a cached wrapper** in `StreamlitAdapter` if the computation is expensive.
4. **Create a UI module** at `ui/main_content/analysis/_new_plot.py` following the pattern of existing analysis modules.
5. **Register it** in `ui/main_content/analysis/_entry.py` to add it to the analysis type selector.
6. **Add tests** in `tests/unit/` for the plotter service and update integration tests.

### Adding a New Data Format

1. **Add an enum value** to `DataFormat` in `services/format_detection.py`.
2. **Add detection logic** in `FormatDetectionService.detect_format()` — place it in the correct priority order (it feeds the sidebar format-mismatch warning).
3. **Create a cleaner** in `services/data_cleaning/` extending `BaseDataCleaner`.
4. **Register the cleaner** in `_CLEANER_REGISTRY` in `data_cleaning/__init__.py`.
5. **Add standardization logic** as a module in `services/standardization/` and dispatch to it from `DataStandardizationService.validate_and_standardize`.
6. **Update the format display mapping** in `constants.py` (`get_format_display_to_enum()`) and add the format to `FORMAT_OPTIONS` (the sidebar dropdown).
7. **Add a sample dataset** in `sample_datasets/`.
8. **Add format requirements** in `ui/format_requirements.py`.
9. **Add tests** covering detection, cleaning, and end-to-end ingestion.

### Adding a New AI Studio Tab

1. **Add a `ChatMode` enum value** in `models/chat.py` if the new tab has its own conversation type.
2. **Add a system prompt** in `services/ai_chat/prompt_templates.py` that defines scope and tone.
3. **Add session start + handler methods** to `AIChatWorkflow` in `workflows/ai_chat.py`. Build it on `AIClientService.stream_tool_loop` / `stream_explanation` (pass `TOOL_DEFINITIONS` if the AI needs codebase / documentation tools) and return `(generator, finalize)` like the existing tabs.
4. **Add a UI module** at `ui/ai_chat/_<tab>_ui.py` calling the workflow methods through the adapter.
5. **Register the tab** in `ui/ai_studio/tabs.py` and re-export the display function from `ui/ai_chat/__init__.py`.
6. **Add session-state keys** with the `chat_*` prefix in `SessionState` in `streamlit_adapter.py`.
7. **Add tests** under `tests/unit/test_ai_chat_*` for the workflow and `tests/integration/test_ai_tool_use.py` for any new tools.

### Extending the Sandbox

Sandbox changes are security-critical — review carefully. Never route AI code around the child process: the AST validator and builtin allowlist are defense-in-depth, not the boundary.

1. **New safe builtin** — add to `_SAFE_BUILTINS` in `services/ai_chat/sandbox.py`. Avoid anything that touches I/O, threading, or attribute introspection.
2. **New importable module** — add the narrowest submodule that does the job to `ANALYSIS_MODULES` (never a whole package: `import scipy` would bring `scipy.io`). Confirm it reads no files, fetches nothing and has no `eval`/`exec`/pickle-style escape hatches.
3. **Changing the child process** — process hardening lives in `_harden()` in `sandbox_runner.py`. It fails closed: if a control cannot be applied (or the process runs as root), the code is not run. Keep it that way, and keep the image's non-root `USER`.
4. **Update tests** — `tests/unit/test_ai_sandbox.py` covers AST validation, blocked dunders / builtins, timeout, and output limits; `tests/unit/test_sandbox_isolation.py` drives each escape (env, filesystem, network, subprocess) end to end through the real child process, and pins the JSON result channel, fail-closed hardening, and the memory, output and concurrency limits (the memory tests run on Linux only). Both must stay passing.

### Adding a New QC Step

1. **Add the computation** to a plotter service under `services/plotting/` (a plot) or to `QualityCheckService` (a decision that changes the data), with a `QualityCheckWorkflow` method for the latter.
2. **Add a cached wrapper** in `adapters/qc_cache.py` if needed.
3. **Add UI rendering** in `ui/main_content/quality_check.py`.
4. **Add session state keys** to `SessionState` with the `qc_` prefix.
5. **Add tests** on the path the app runs.

### Key Conventions

- **Services are stateless** — all methods are `@staticmethod`. No instance variables.
- **Return dataclasses, not tuples** — workflow results are typed dataclasses for clarity.
- **Typed exceptions** — raise `ConfigurationError`, `EmptyDataError`, or `ValidationError` (from `services/exceptions.py`) instead of bare `ValueError`.
- **Immutable collections** — constants use `Tuple` and `frozenset` instead of mutable `List`/`set` to prevent accidental mutation in cached contexts.
- **Enum-based routing** — `Page` and `Module` enums in `constants.py` replace raw strings for type-safe page/module navigation. Backward-compatible aliases (`PAGE_LANDING`, `MODULE_DATA_PROCESSING`, etc.) are provided.
- **Prefix session state keys** — by module: `qc_*`, `analysis_*`, `_preserved_*`, etc.
- **Plotting services return figures** — the UI layer handles rendering with `st.plotly_chart()` or `st.pyplot()`.
- **Constants go in `constants.py`** — thresholds, regex patterns, format mappings. Nomenclature functions live in `lipid_nomenclature.py`.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| streamlit | 1.66.1 | UI framework |
| pandas | 1.5.3 | Data manipulation |
| numpy | 1.26.4 | Numerical computing |
| scipy | 1.13.1 | Statistical tests (Welch's t-test, Alexander-Govern, Mann-Whitney, Kruskal-Wallis); hierarchical clustering for the heatmap |
| scikit-learn | 1.5.2 | PCA, StandardScaler |
| statsmodels | 0.14.0 | Multiple testing correction (FDR, Bonferroni), Tukey HSD |
| plotly | 5.18.0 | Interactive visualizations |
| matplotlib | 3.7.1 | Static plots (correlation heatmaps) |
| seaborn | 0.12.2 | Statistical plot styling |
| kaleido | 0.2.1 | Plotly static image export |
| reportlab | 3.6.13 | PDF generation |
| pdf2image | 1.17.0 | PDF to image conversion (landing-page module images; needs Poppler) |
| pillow | 13.0.0 | Image processing |
| anthropic | 2.6.0 | Claude API SDK (2.x sends API version 2026-10-21; HTTP via `httpx2`) for the AI Studio (chat completion + tool use). Reads `ANTHROPIC_API_KEY` from environment or `st.secrets`. |
| pydantic | 2.11.3 | Frozen data models and configs |
| pyarrow | 23.0.1 | Streamlit dependency, pinned to stay on numpy 1.x |
