"""
Retention time coherence check.

On reversed-phase LC, retention time within one lipid class follows the
chains: it rises with total carbons and falls with double bonds. A species
far from its class's trend is likely misannotated (an isobaric species the
search software picked wrongly) or noise. This service fits that trend per
class, refitting on every upload, and flags species far from it for review.
It never removes anything.

Ether (O-, P-), hydroxylated (;O2, ;O3) and oxidized species elute apart
from the rest of their class, so each such subclass gets its own trend.
Species with the same carbons and double bonds sit at the same prediction,
so this check cannot tell them apart.

Each species is judged against its class's trend fitted without it, so a
species at the edge of its class cannot pull the trend toward itself; its
score allows for that prediction being an extrapolation.
Flagged species in the weakest quarter by mean abundance are marked low
signal: a faint peak's apex, and so its retention time, is less precise.

Pure business logic - no Streamlit dependencies.
"""
import re
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..lipid_nomenclature import parse_lipid_name
from .plotting.fach import FACHPlotterService


# A species is flagged when it is both this many robust standard deviations
# and this many minutes from its class trend. The minutes floor keeps tight
# classes (spread ~0.02 min) from flagging differences nobody would act on.
DEFAULT_THRESHOLD = 3.0
DEFAULT_MIN_DEVIATION = 0.2

# A class is modelled only with at least this many distinct carbon:double
# bond compositions, at least two carbon lengths and two double bond counts.
MIN_COMPOSITIONS = 5

# ... and at least this many species. The straight trend has three terms; a
# robust fit can pass exactly through three of six points, which makes the
# median deviation (the spread) zero and every other species look infinitely
# far off. With seven or more, most deviations are never all zero.
MIN_SPECIES = 7

# The trend gets more flexible as a class grows: curvature from this many
# species, a carbons x double bonds interaction from the next.
QUADRATIC_FROM = 20
INTERACTION_FROM = 60

# Species in this lowest fraction of mean abundance (over every species with
# a retention time) are marked low signal.
LOW_SIGNAL_QUANTILE = 0.25

# Leave-one-out divides a deviation by (1 - leverage). A species that alone
# pins down part of the trend has leverage near 1; capping the divisor keeps
# its deviation from growing without bound.
_MIN_LOO_DIVISOR = 0.05

_SPHINGOID_HYDROXYLS = {'m': 1, 'd': 2, 't': 3}

# The group of species whose name has no carbons:double bonds (Ch, CoQ9).
UNPARSED_GROUP = 'No chain composition'


@dataclass
class RetentionTimeModelResult:
    """Result of the retention time coherence check.

    Attributes:
        species: One row per species with a retention time: LipidMolec,
            ClassKey, Group, Carbons, DoubleBonds, BaseRt, PredictedRt
            (from the class's trend fitted without the species), Deviation
            (observed - predicted, minutes), Score (deviation in robust
            standard deviations, wider for a species at the edge of its
            class, whose prediction is an extrapolation), Flagged and LowSignal (mean abundance in
            the lowest LOW_SIGNAL_QUANTILE; False without sample columns).
            Species whose group was not modelled have no prediction and are
            never flagged.
        groups: One row per group: Group, Species, Model (the terms
            fitted, empty when not modelled), Spread (robust standard
            deviation of the deviations, minutes), Flagged and Note (why a
            group was not modelled).
    """
    species: pd.DataFrame
    groups: pd.DataFrame

    @property
    def flagged_lipids(self) -> List[str]:
        """Names of the flagged species."""
        return self.species.loc[self.species['Flagged'], 'LipidMolec'].tolist()


class RetentionTimeModelService:
    """Fits per-class retention time trends and flags species far from them.

    All methods are static - no instance state required.
    """

    @staticmethod
    def model_group(lipid_name: str, class_key: str) -> str:
        """The group a species is modelled in: its class plus any subclass tag.

        Examples:
            ('PE P-18:0_22:6', 'PE')    -> 'PE P-'
            ('TG 16:0_O-18:1_18:1', 'TG') -> 'TG O-'
            ('Cer 18:1;O2/24:0', 'Cer') -> 'Cer ;O2'
            ('SM t42:3', 'SM')          -> 'SM ;O3'
            ('PC 16:0_18:1', 'PC')      -> 'PC'
        """
        _, chains, _ = parse_lipid_name(lipid_name)
        tags = []
        if 'P-' in chains:
            tags.append('P-')
        elif 'O-' in chains:
            tags.append('O-')
        hydroxyls = sum(int(n or 1) for n in re.findall(r';O(\d*)', chains))
        for chain in re.split(r'[/_]', chains):
            if re.match(r'^[mdt]\d', chain):
                hydroxyls += _SPHINGOID_HYDROXYLS[chain[0]]
        if hydroxyls:
            tags.append(f';O{hydroxyls}')
        if re.search(r'\+\d*O', chains):
            tags.append('ox')
        return f"{class_key} {''.join(tags)}".strip()

    @staticmethod
    def check(
        df: pd.DataFrame,
        threshold: float = DEFAULT_THRESHOLD,
        min_deviation: float = DEFAULT_MIN_DEVIATION,
    ) -> RetentionTimeModelResult:
        """Fit each group's retention time trend and flag outlying species.

        Args:
            df: DataFrame with LipidMolec, ClassKey and BaseRt columns, and
                optionally the per-sample concentration[...] or intensity[...]
                columns the low-signal mark is read from.
            threshold: Flag at this many robust standard deviations.
            min_deviation: ... and only when at least this many minutes off.

        Raises:
            ValueError: If df is empty, missing required columns, or has no
                retention times.
        """
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty")
        for col in ('LipidMolec', 'ClassKey', 'BaseRt'):
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        has_rt = df['BaseRt'].notna()
        species = df.loc[has_rt, ['LipidMolec', 'ClassKey', 'BaseRt']]
        if species.empty:
            raise ValueError("No species has a retention time")
        species = species.reset_index(drop=True)
        abundance = _mean_abundance(df.loc[has_rt])
        if abundance is None:
            species['LowSignal'] = False
        else:
            abundance = abundance.reset_index(drop=True)
            species['LowSignal'] = abundance <= abundance.quantile(LOW_SIGNAL_QUANTILE)
        parsed = species['LipidMolec'].map(FACHPlotterService.parse_carbon_db)
        species['Carbons'] = [p[0] for p in parsed]
        species['DoubleBonds'] = [p[1] for p in parsed]
        species['Group'] = [
            RetentionTimeModelService.model_group(name, cls)
            for name, cls in zip(species['LipidMolec'], species['ClassKey'])
        ]
        species['PredictedRt'] = np.nan
        species['ScoreSpread'] = np.nan

        groups = []
        unparsed = species['Carbons'].isna()
        if unparsed.any():
            species.loc[unparsed, 'Group'] = UNPARSED_GROUP
            groups.append(_group_row(
                UNPARSED_GROUP, int(unparsed.sum()),
                note='No carbons:double bonds in the name',
            ))
        for group, members in species[~unparsed].groupby('Group', sort=False):
            note = _too_few(members)
            if note:
                groups.append(_group_row(group, len(members), note=note))
                continue
            predicted, spread, terms, score_spread = _fit(members)
            species.loc[members.index, 'PredictedRt'] = predicted
            species.loc[members.index, 'ScoreSpread'] = score_spread
            groups.append(_group_row(group, len(members), model=terms, spread=spread))

        species['Deviation'] = species['BaseRt'] - species['PredictedRt']
        species['Score'] = species['Deviation'] / species['ScoreSpread']
        species['Flagged'] = (
            (species['Score'].abs() > threshold)
            & (species['Deviation'].abs() >= min_deviation)
        )

        groups_df = pd.DataFrame(groups)
        groups_df['Flagged'] = groups_df['Group'].map(
            species.groupby('Group')['Flagged'].sum()
        ).fillna(0).astype(int)
        species = species[[
            'LipidMolec', 'ClassKey', 'Group', 'Carbons', 'DoubleBonds',
            'BaseRt', 'PredictedRt', 'Deviation', 'Score', 'Flagged', 'LowSignal',
        ]]
        groups_df = groups_df[['Group', 'Species', 'Model', 'Spread', 'Flagged', 'Note']]
        return RetentionTimeModelResult(species=species, groups=groups_df)


def _mean_abundance(df: pd.DataFrame) -> Optional[pd.Series]:
    """Each species' mean over its sample columns (concentration[...], else
    intensity[...]), or None without either."""
    for prefix in ('concentration[', 'intensity['):
        columns = [c for c in df.columns if c.startswith(prefix)]
        if columns:
            return df[columns].apply(pd.to_numeric, errors='coerce').mean(axis=1)
    return None


def _group_row(
    group: str, n: int, model: str = '', spread: Optional[float] = None, note: str = '',
) -> dict:
    return {
        'Group': group, 'Species': n, 'Model': model,
        'Spread': np.nan if spread is None else spread, 'Note': note,
    }


def _too_few(members: pd.DataFrame) -> str:
    """Why a group cannot be modelled, or '' if it can."""
    if len(members) < MIN_SPECIES:
        return f'Fewer than {MIN_SPECIES} species'
    compositions = members[['Carbons', 'DoubleBonds']].drop_duplicates()
    if len(compositions) < MIN_COMPOSITIONS:
        return f'Fewer than {MIN_COMPOSITIONS} carbon:double bond compositions'
    if compositions['Carbons'].nunique() < 2 or compositions['DoubleBonds'].nunique() < 2:
        return 'Needs at least two carbon lengths and two double bond counts'
    return ''


def _fit(members: pd.DataFrame):
    """Robust fit of BaseRt on carbons and double bonds.

    Fits every trend the group is big enough for and keeps the one that
    follows the majority most tightly: a more flexible curve can bend to
    straddle a cluster of misassigned species, which the tighter fit then
    shows as outliers.

    Each species' prediction is the chosen trend refitted without it,
    computed from its leverage rather than by refitting once per species:
    deviation without it = deviation / (1 - leverage), with leverage taken
    from the robust fit's final weights (a species weighted 0 already had no
    pull, so its prediction does not change).

    A prediction made without the species is an extrapolation when the
    species sits at the edge of its class, so it is less certain: its
    deviation varies by spread / sqrt(1 - leverage), and the score divides
    by that (the studentized deleted residual).

    Returns (predicted, spread, terms, score_spread): the leave-one-out
    retention times, the robust standard deviation of the deviations, the
    terms used, and each species' spread for its score.
    """
    c = members['Carbons'].to_numpy(float)
    d = members['DoubleBonds'].to_numpy(float)
    c = c - c.mean()
    d = d - d.mean()
    y = members['BaseRt'].to_numpy(float)
    tiers = [[('C', c), ('DB', d)]]
    if len(members) >= QUADRATIC_FROM:
        tiers.append(tiers[-1] + [('C²', c ** 2), ('DB²', d ** 2)])
    if len(members) >= INTERACTION_FROM:
        tiers.append(tiers[-1] + [('C×DB', c * d)])

    best = None
    for candidates in tiers:
        # Keep a term only if it adds information (DB² with two double
        # bond counts is a copy of DB), so the fit is never singular.
        names, columns = [], [np.ones_like(c)]
        for name, column in candidates:
            trial = np.column_stack(columns + [column])
            if np.linalg.matrix_rank(trial) == trial.shape[1]:
                names.append(name)
                columns.append(column)
        X = np.column_stack(columns)
        # Start from the median fit, not least squares: a few species many
        # minutes off drag a least squares start far enough that the robust
        # fit settles beside them instead of on the majority. The start
        # need not converge, so its iteration warnings are noise.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            start = sm.QuantReg(y, X).fit(q=0.5).params
        fit = sm.RLM(y, X, M=sm.robust.norms.TukeyBiweight()).fit(start_params=start)
        spread = max(float(fit.scale), 1e-6)
        if best is None or spread < best[2]:
            best = (X, fit, spread, ' + '.join(names))

    X, fit, spread, terms = best
    weighted = X * fit.weights[:, None]
    leverage = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(weighted.T @ X), weighted)
    divisor = np.clip(1 - leverage, _MIN_LOO_DIVISOR, None)
    predicted = y - (y - fit.fittedvalues) / divisor
    return predicted, spread, terms, spread / np.sqrt(divisor)
