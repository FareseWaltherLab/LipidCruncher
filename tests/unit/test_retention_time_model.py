"""Tests for RetentionTimeModelService — per-class retention time trends."""

import numpy as np
import pandas as pd
import pytest

from app.services.retention_time_model import (
    MIN_COMPOSITIONS,
    MIN_SPECIES,
    UNPARSED_GROUP,
    RetentionTimeModelService,
)


def _class_df(class_key, compositions, rt, name=None, noise=0.03, seed=0):
    """One class whose retention time follows rt(carbons, double bonds).

    name(c, d) gives each species' name; the default is a sum composition.
    """
    rng = np.random.default_rng(seed)
    name = name or (lambda c, d: f'{class_key} {c}:{d}')
    return pd.DataFrame({
        'LipidMolec': [name(c, d) for c, d in compositions],
        'ClassKey': class_key,
        'BaseRt': [rt(c, d) + rng.normal(0, noise) for c, d in compositions],
    })


PC_COMPOSITIONS = [(c, d) for c in range(30, 42, 2) for d in range(0, 5)]  # 30 species


def _pc(c, d):
    return 0.6 * c - 0.9 * d


def _shift(df, lipid, minutes):
    df = df.copy()
    df.loc[df['LipidMolec'] == lipid, 'BaseRt'] += minutes
    return df


def _row(result, lipid):
    return result.species.set_index('LipidMolec').loc[lipid]


# =============================================================================
# Grouping
# =============================================================================

class TestModelGroup:
    @pytest.mark.parametrize('name, class_key, group', [
        ('PC 16:0_18:1', 'PC', 'PC'),
        ('PC 34:1', 'PC', 'PC'),
        ('PE P-18:0_22:6', 'PE', 'PE P-'),
        ('PE 18:1_P-20:3', 'PE', 'PE P-'),
        ('PC O-38:4', 'PC', 'PC O-'),
        ('TG 16:0_O-18:1_18:1', 'TG', 'TG O-'),
        ('Cer 18:1;O2/24:0', 'Cer', 'Cer ;O2'),
        ('Cer 18:0;O3/24:1', 'Cer', 'Cer ;O3'),
        ('SM d18:1/16:0', 'SM', 'SM ;O2'),
        ('SM t42:3', 'SM', 'SM ;O3'),
        ('PE 18:0_20:4+O', 'PE', 'PE ox'),
        ('Ch', 'Ch', 'Ch'),
    ])
    def test_group(self, name, class_key, group):
        assert RetentionTimeModelService.model_group(name, class_key) == group


# =============================================================================
# Flagging
# =============================================================================

class TestCheck:
    def test_clean_class_has_no_flags(self):
        result = RetentionTimeModelService.check(_class_df('PC', PC_COMPOSITIONS, _pc))
        assert result.flagged_lipids == []
        assert result.species['PredictedRt'].notna().all()

    def test_flags_a_shifted_species(self):
        df = _shift(_class_df('PC', PC_COMPOSITIONS, _pc), 'PC 36:2', 1.5)
        result = RetentionTimeModelService.check(df)
        assert result.flagged_lipids == ['PC 36:2']
        row = _row(result, 'PC 36:2')
        assert row['Deviation'] == pytest.approx(1.5, abs=0.15)
        assert row['PredictedRt'] == pytest.approx(_pc(36, 2), abs=0.1)

    def test_shift_below_min_deviation_is_not_flagged(self):
        # 0.15 min is many spreads off (noise 0.03) but under the 0.2 floor.
        df = _shift(_class_df('PC', PC_COMPOSITIONS, _pc, noise=0.01), 'PC 36:2', 0.15)
        result = RetentionTimeModelService.check(df)
        assert _row(result, 'PC 36:2')['Score'] > 5
        assert result.flagged_lipids == []
        assert RetentionTimeModelService.check(df, min_deviation=0.1).flagged_lipids == ['PC 36:2']

    def test_threshold_decides(self):
        df = _shift(_class_df('PC', PC_COMPOSITIONS, _pc, noise=0.1), 'PC 36:2', 0.5)
        score = abs(_row(RetentionTimeModelService.check(df), 'PC 36:2')['Score'])
        below = RetentionTimeModelService.check(df, threshold=score - 0.1, min_deviation=0)
        above = RetentionTimeModelService.check(df, threshold=score + 0.1, min_deviation=0)
        assert 'PC 36:2' in below.flagged_lipids
        assert 'PC 36:2' not in above.flagged_lipids

    def test_ethers_get_their_own_trend(self):
        # Plasmalogens elute a minute earlier than diacyl PE: pooled, they
        # would all look wrong; apart, none is.
        compositions = [(c, d) for c in range(34, 42, 2) for d in range(1, 6)]
        diacyl = _class_df('PE', compositions, _pc, seed=1)
        plasmalogen = _class_df(
            'PE', compositions, lambda c, d: _pc(c, d) - 1.0, seed=2,
            name=lambda c, d: f'PE P-{c}:{d}',
        )
        result = RetentionTimeModelService.check(pd.concat([diacyl, plasmalogen]))
        assert result.flagged_lipids == []
        assert set(result.groups['Group']) == {'PE', 'PE P-'}

    def test_tighter_trend_exposes_a_misassigned_cluster(self):
        # The odd-chain ethers, two of them at the ends of the carbon range,
        # sit 3.5 min late (as in a LipidSearch 5.2 liver run). The curved
        # trend bends through them and flags none; the straight one follows
        # the majority and flags them all.
        even = [
            (32, 0), (32, 1), (34, 1), (34, 2), (34, 3), (34, 4), (34, 5),
            (36, 1), (36, 2), (36, 3), (36, 4), (36, 5), (36, 6), (38, 1),
            (38, 2), (38, 4), (38, 5), (38, 6), (38, 7), (40, 3), (40, 4),
            (40, 5), (40, 6), (40, 7), (40, 8), (40, 9), (42, 4), (42, 5),
            (42, 6), (42, 7), (44, 7), (44, 12),
        ]
        odd = [(19, 0), (49, 6), (33, 6), (35, 4), (35, 6), (35, 7), (37, 5)]
        df = _class_df(
            'PC', even + odd, _pc, noise=0.15, seed=1,
            name=lambda c, d: f'PC O-{c}:{d}',
        )
        late = df['LipidMolec'].isin([f'PC O-{c}:{d}' for c, d in odd])
        df.loc[late, 'BaseRt'] += 3.5
        result = RetentionTimeModelService.check(df)
        flagged = set(result.flagged_lipids)
        assert set(df.loc[late, 'LipidMolec']) <= flagged
        assert len(flagged) <= late.sum() + 2
        assert result.groups.loc[0, 'Model'] == 'C + DB'

    def test_curvature_used_when_the_trend_bends(self):
        compositions = [(c, d) for c in range(30, 56, 2) for d in range(0, 4)]  # 52 species
        df = _class_df('TG', compositions, lambda c, d: 0.02 * (c - 30) ** 2 + c - d)
        result = RetentionTimeModelService.check(df)
        assert 'C²' in result.groups.set_index('Group').loc['TG', 'Model']
        assert result.flagged_lipids == []

    def test_two_double_bond_counts_still_fit(self):
        # DB² would copy DB; the term is dropped rather than failing.
        compositions = [(c, d) for c in range(20, 40) for d in (0, 1)]
        result = RetentionTimeModelService.check(_class_df('PC', compositions, _pc))
        assert 'DB²' not in result.groups.set_index('Group').loc['PC', 'Model']
        assert result.species['PredictedRt'].notna().all()


# =============================================================================
# Leave-one-out
# =============================================================================

class TestLeaveOneOut:
    def test_edge_species_cannot_pull_the_trend_toward_itself(self):
        # PC 48:2 sits alone beyond the class, 0.6 min late. Fitted with it,
        # the trend bent toward it (1.2 SD, not flagged); fitted without it,
        # it is 3.7 SD off.
        df = pd.concat([
            _class_df('PC', PC_COMPOSITIONS, _pc, noise=0.05, seed=5),
            _class_df('PC', [(48, 2)], lambda c, d: _pc(c, d) + 0.6, noise=0),
        ])
        result = RetentionTimeModelService.check(df)
        assert result.flagged_lipids == ['PC 48:2']
        assert _row(result, 'PC 48:2')['Deviation'] == pytest.approx(0.6, abs=0.15)

    def test_prediction_matches_refitting_without_the_species(self):
        df = _class_df('PC', PC_COMPOSITIONS, _pc, noise=0.05, seed=3)
        result = RetentionTimeModelService.check(df)
        for lipid in ('PC 30:0', 'PC 36:2', 'PC 40:4'):
            without = RetentionTimeModelService.check(df[df['LipidMolec'] != lipid])
            # The refit without it never sees the species, so predict it from
            # a copy whose retention time is too far off to carry any weight.
            probe = pd.concat([
                df[df['LipidMolec'] != lipid],
                df[df['LipidMolec'] == lipid].assign(BaseRt=1000.0),
            ])
            refit = _row(RetentionTimeModelService.check(probe), lipid)['PredictedRt']
            assert without.flagged_lipids == []
            assert _row(result, lipid)['PredictedRt'] == pytest.approx(refit, abs=0.02)

    def test_edge_species_on_the_trend_is_not_flagged(self):
        # Its prediction without it is an extrapolation; the score allows for that.
        for seed in range(10):
            df = pd.concat([
                _class_df('PC', PC_COMPOSITIONS, _pc, noise=0.05, seed=seed),
                _class_df('PC', [(48, 2)], _pc, noise=0.05, seed=100 + seed),
            ])
            assert 'PC 48:2' not in RetentionTimeModelService.check(df).flagged_lipids


# =============================================================================
# Low signal
# =============================================================================

class TestLowSignal:
    def _with_abundance(self, prefix):
        df = _class_df('PC', PC_COMPOSITIONS, _pc)
        # Abundance rises down the table: the first quarter is the weakest.
        for s in (1, 2):
            df[f'{prefix}[s{s}]'] = np.arange(1, len(df) + 1) * 100.0
        return df

    @pytest.mark.parametrize('prefix', ['concentration', 'intensity'])
    def test_weakest_quarter_is_marked(self, prefix):
        df = self._with_abundance(prefix)
        species = RetentionTimeModelService.check(df).species
        weakest = df['LipidMolec'].iloc[:int(np.ceil(0.25 * len(df)))]
        assert set(species.loc[species['LowSignal'], 'LipidMolec']) == set(weakest)

    def test_concentration_is_read_before_intensity(self):
        df = self._with_abundance('intensity')
        df['concentration[s1]'] = np.arange(len(df), 0, -1) * 100.0  # reversed
        species = RetentionTimeModelService.check(df).species
        assert species.set_index('LipidMolec').loc[df['LipidMolec'].iloc[-1], 'LowSignal']

    def test_no_sample_columns_marks_nothing(self):
        species = RetentionTimeModelService.check(_class_df('PC', PC_COMPOSITIONS, _pc)).species
        assert not species['LowSignal'].any()


# =============================================================================
# What is not modelled
# =============================================================================

class TestNotModelled:
    def test_small_class_is_skipped(self):
        # Eight species, but only four compositions (two molecular species each).
        compositions = [(34, 1), (36, 2), (38, 4), (40, 6)]
        small = pd.concat([
            _class_df('PG', compositions, _pc),
            _class_df('PG', compositions, _pc, name=lambda c, d: f'PG 18:0_{c - 18}:{d}'),
        ])
        df = pd.concat([_class_df('PC', PC_COMPOSITIONS, _pc), _shift(small, 'PG 36:2', 5)])
        result = RetentionTimeModelService.check(df)
        pg = result.groups.set_index('Group').loc['PG']
        assert pg['Model'] == '' and str(MIN_COMPOSITIONS) in pg['Note']
        assert pd.isna(_row(result, 'PG 36:2')['PredictedRt'])
        assert result.flagged_lipids == []

    def test_six_species_are_too_few(self):
        # Six species on a straight line except one 0.5 min off: a robust fit
        # through the others had a spread of ~0 and scored it ~500,000 SDs
        # off (LPE in the LipidSearch 5.0 sample).
        compositions = [(16, 0), (18, 0), (18, 1), (18, 2), (20, 4), (22, 6)]
        df = _shift(_class_df('LPE', compositions, _pc, noise=0), 'LPE 18:2', -0.5)
        result = RetentionTimeModelService.check(df)
        lpe = result.groups.set_index('Group').loc['LPE']
        assert lpe['Model'] == '' and str(MIN_SPECIES) in lpe['Note']
        assert result.flagged_lipids == []

    def test_one_double_bond_count_is_skipped(self):
        df = _class_df('AcCa', [(c, 0) for c in range(10, 26, 2)], _pc)
        result = RetentionTimeModelService.check(df)
        assert 'double bond counts' in result.groups.loc[0, 'Note']
        assert result.species['PredictedRt'].isna().all()

    def test_unparsed_names_are_skipped(self):
        df = pd.concat([
            _class_df('PC', PC_COMPOSITIONS, _pc),
            pd.DataFrame({'LipidMolec': ['Ch', 'Co Q9'], 'ClassKey': ['Ch', 'Co'], 'BaseRt': [40.0, 45.0]}),
        ])
        result = RetentionTimeModelService.check(df)
        unparsed = result.species[result.species['Group'] == UNPARSED_GROUP]
        assert sorted(unparsed['LipidMolec']) == ['Ch', 'Co Q9']
        assert result.groups.set_index('Group').loc[UNPARSED_GROUP, 'Species'] == 2
        assert not unparsed['Flagged'].any()

    def test_species_without_retention_time_are_left_out(self):
        df = _class_df('PC', PC_COMPOSITIONS, _pc)
        df.loc[df['LipidMolec'] == 'PC 36:2', 'BaseRt'] = np.nan
        result = RetentionTimeModelService.check(df)
        assert 'PC 36:2' not in set(result.species['LipidMolec'])
        assert len(result.species) == len(df) - 1

    def test_groups_count_their_flags(self):
        df = _shift(_class_df('PC', PC_COMPOSITIONS, _pc), 'PC 36:2', 1.5)
        groups = RetentionTimeModelService.check(df).groups.set_index('Group')
        assert groups.loc['PC', 'Flagged'] == 1
        assert groups.loc['PC', 'Species'] == len(PC_COMPOSITIONS)


class TestValidation:
    def test_empty_raises(self):
        with pytest.raises(ValueError, match='empty'):
            RetentionTimeModelService.check(pd.DataFrame())

    @pytest.mark.parametrize('column', ['LipidMolec', 'ClassKey', 'BaseRt'])
    def test_missing_column_raises(self, column):
        df = _class_df('PC', PC_COMPOSITIONS, _pc).drop(columns=column)
        with pytest.raises(ValueError, match=column):
            RetentionTimeModelService.check(df)

    def test_no_retention_times_raises(self):
        df = _class_df('PC', PC_COMPOSITIONS, _pc).assign(BaseRt=np.nan)
        with pytest.raises(ValueError, match='retention time'):
            RetentionTimeModelService.check(df)
