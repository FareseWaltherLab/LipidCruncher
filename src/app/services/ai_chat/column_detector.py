"""
The AI's reading of an AI Studio upload's columns: which holds the lipid
names, and which hold the samples (a wide file) or name them (a long one).

The answer only pre-fills the sidebar, which the user confirms, and is
checked against the file first: every column it names must exist, and
sample and intensity columns must hold numbers. Pure logic — no Streamlit
imports.
"""
import json
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import pandas as pd

from ...models.chat import AIConfig
from ..sample_inference import SampleInferenceService
from .ai_client import AIClientService
from .prompt_templates import column_detection_system_prompt, data_block

# Rows of the file the AI sees, as in the data tabs.
SAMPLE_ROWS = 3


@dataclass(frozen=True)
class ColumnRoles:
    """What the AI found the upload's columns to be.

    Attributes:
        layout: 'wide' (a column per sample) or 'long' (a row per lipid
            and sample).
        lipid_column: The column of lipid names.
        sample_columns: Wide: the sample columns, in file order.
        sample_column: Long: the column naming the samples.
        value_column: Long: the intensity column; None when several could be.
        reason: The AI's one-sentence explanation, for the user.
    """
    layout: str
    lipid_column: Any
    sample_columns: Tuple[Any, ...] = ()
    sample_column: Any = None
    value_column: Any = None
    reason: str = ""


class ColumnDetectorService:
    """Asks the AI which columns are which. Static methods only."""

    @staticmethod
    def describe(df: pd.DataFrame) -> str:
        """What the AI is sent: shape, each column's type, non-null and
        distinct counts, and the first rows. Distinct counts are what show
        a long layout (180 rows = 15 lipids x 12 replicates)."""
        lines = [f"Shape: {df.shape[0]} rows x {df.shape[1]} columns", "", "Columns:"]
        for col in df.columns:
            lines.append(
                f"  - {col} ({df[col].dtype}, {df[col].notna().sum()} non-null, "
                f"{df[col].nunique()} distinct)"
            )
        rows = df.head(SAMPLE_ROWS).to_string(index=False, max_colwidth=40)
        lines.extend(["", f"First {min(SAMPLE_ROWS, len(df))} rows:", rows])
        return data_block("dataframe_schema", "\n".join(lines))

    @staticmethod
    def detect(df: pd.DataFrame, config: Optional[AIConfig] = None) -> ColumnRoles:
        """Ask the AI, then check its answer against the file.

        Raises:
            AIClientError: The call failed (no key, network, refusal).
            ValueError: The answer is not a usable reading of this file.
        """
        reply = AIClientService.complete(
            messages=[{"role": "user", "content": ColumnDetectorService.describe(df)}],
            system_prompt=column_detection_system_prompt(),
            config=config or AIConfig(max_tokens=2048),
        )
        return ColumnDetectorService.parse(reply, df)

    @staticmethod
    def parse(reply: str, df: pd.DataFrame) -> ColumnRoles:
        """The AI's JSON answer as ColumnRoles, if it fits the file.

        A wide answer names the numeric columns that are not samples; the
        samples are the other numeric columns, so a long list of samples
        never has to be written out.

        Raises:
            ValueError: No JSON object, a column the file lacks, a sample or
                intensity column without numbers, or no sample left.
        """
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        if match is None:
            raise ValueError("the answer holds no JSON object")
        data = json.loads(match.group(0))
        by_name = {str(c): c for c in df.columns}
        numeric = SampleInferenceService.numeric_columns(df)

        def column(name):
            if not isinstance(name, str) or name not in by_name:
                raise ValueError(f"no column {name!r} in the file")
            return by_name[name]

        lipid = column(data.get("lipid_column"))
        reason = str(data.get("reason") or "").strip()
        layout = data.get("layout")
        if layout == "long":
            sample = column(data.get("sample_column"))
            if sample == lipid:
                raise ValueError("the sample column is the lipid column")
            value = data.get("value_column")
            value = column(value) if value is not None else None
            if value is not None and value not in numeric:
                raise ValueError(f"intensity column {value!r} holds no numbers")
            return ColumnRoles(
                layout="long", lipid_column=lipid, sample_column=sample,
                value_column=value, reason=reason,
            )
        if layout == "wide":
            others = data.get("non_sample_columns") or []
            if not isinstance(others, list):
                raise ValueError("non_sample_columns is not a list")
            excluded = {column(c) for c in others}
            samples = tuple(c for c in numeric if c != lipid and c not in excluded)
            if not samples:
                raise ValueError("no sample columns left")
            return ColumnRoles(
                layout="wide", lipid_column=lipid, sample_columns=samples,
                reason=reason,
            )
        raise ValueError(f"unknown layout {layout!r}")
