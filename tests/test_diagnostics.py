"""
Ward diagnostics (wardq.explain, scripts/06_ward_diagnostics.py) -- issues 2, 5, 13 and 14.

* Contributions are exact (they add up to the predictions) and out of fold (a ward's own target never
  reaches the models that explain it); they reproduce the benchmark's out-of-fold predictions. The
  whole report of a ward (domain sums, material deficits, indicator list) is unchanged when only its
  own official score changes.
* Deterministic: a re-run gives byte-identical tables, equal to the files in results/.
* The material-deficit rule and indicator rules (i)-(v) hold for every ward and every listed
  indicator; contributions whose fold coefficient runs against the reviewed direction never count
  in a service domain; context (direction 0) features and Scheduled Caste/Tribe shares are never
  listed.
* Not every ward is flagged; the best-ranked ward is not told "mobile phone only".
* Wording is associational, never causal or prescriptive.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from conftest import require_artefact
from wardq import explain as E
from wardq import models as M
from wardq import validation as V
from wardq.config import N_REPEATS, STABILITY, TAU, TAU_INDICATOR
from wardq.features import load_feature_dictionary

BEST_WARD, WORST_WARD = 168, 6           # official WQS 2013 rank 1 and rank 198
CAUSAL_WORDS = re.compile(r"\b(fix\w*|improv\w*|increas\w*|rais\w*|caus\w*|because|due to|leads? to|drives?|"
                          r"priorit\w*|weakness\w*|confirmed|lack\w*|boost\w*|should|must|need\w*)\b", re.I)
TECHNICAL_TERM = "ventilated improved pit"   # census latrine category (VIP latrine), not advice


# --------------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dictionary() -> pd.DataFrame:
    return load_feature_dictionary()


@pytest.fixture(scope="module")
def run(wards, features, dictionary):
    """(oof, result) of the diagnostics exactly as scripts/06 computes them."""
    return E.run_ward_diagnostics(wards, features, dictionary)


@pytest.fixture(scope="module")
def oof(run):
    return run[0]


@pytest.fixture(scope="module")
def result(run):
    return run[1]


@pytest.fixture(scope="module")
def indicators(result) -> pd.DataFrame:
    """One row per (ward, listed indicator) parsed from the JSON column."""
    rows = []
    for _, r in result.deficits.iterrows():
        for rank, ind in enumerate(json.loads(r["indicators"])):
            rows.append({"ward_no": int(r["ward_no"]), "rank": rank, **ind})
    return pd.DataFrame(rows)


def _direction(dictionary: pd.DataFrame) -> pd.Series:
    return dictionary.set_index("feature")["direction"].astype(int)


# --------------------------------------------------------------------------------------------------
# Exact, out-of-fold contributions
# --------------------------------------------------------------------------------------------------
def test_linear_contributions_add_up_to_prediction(features, target):
    pipe = M.make_model("ridge").fit(features, target)
    contrib, base = E.linear_contributions(pipe, features)
    assert list(contrib.columns) == list(features.columns)
    assert np.allclose(base + contrib.sum(axis=1).to_numpy(), pipe.predict(features), rtol=0, atol=1e-10)
    # column order of the input does not matter; the pipeline's order is used
    shuffled, base2 = E.linear_contributions(pipe, features[features.columns[::-1]])
    assert base2 == base and np.array_equal(shuffled.to_numpy(), contrib.to_numpy())


def test_linear_contributions_reject_other_models(features, target):
    with pytest.raises(TypeError):
        E.linear_contributions(M.make_model("lasso"), features)
    with pytest.raises(TypeError):
        E.linear_contributions(M.make_model("et"), features)
    with pytest.raises(ValueError, match="not fitted"):
        E.linear_contributions(M.make_model("ridge"), features)
    pipe = M.make_model("ridge").fit(features, target)
    with pytest.raises(ValueError, match="missing features"):
        E.linear_contributions(pipe, features.drop(columns=features.columns[0]))


def test_oof_contributions_reproduce_benchmark_predictions(oof):
    allp = V.read_result_csv(require_artefact("results/oof_predictions.csv"))
    bench = allp[(allp["model"] == M.FINAL_MODEL) & (allp["scheme"] == "random")]
    wards, _, P = V.oof_matrix(bench)
    assert np.array_equal(wards, oof.wards)
    assert P.shape == oof.pred.shape == (N_REPEATS, len(wards))
    assert np.abs(P - oof.pred).max() < 1e-9
    assert np.allclose(oof.base + oof.per_repeat.sum(axis=2), oof.pred, rtol=0, atol=1e-12)


def test_ward_is_never_explained_by_a_model_that_saw_its_score(features, target, oof, wards, dictionary, result):
    """Changing only a ward's own WQS must leave its whole report bit-for-bit unchanged: out-of-fold
    contributions and coefficients, domain sums, material deficits and the list of indicators (while
    the explanations of the wards whose models trained on it do change). Ward 47 (row 46) is the
    reviewers' example: with an all-ward coefficient in rule (iv), its own score changed its list."""
    for i, delta in ((0, 5.0), (46, 3.5 - target[46]), (167, -1.7)):     # wards 1, 47 and 168
        y2 = target.copy()
        y2[i] += delta
        oof2 = E.oof_contributions(features, y2)
        assert np.array_equal(oof2.per_repeat[:, i, :], oof.per_repeat[:, i, :])
        assert np.array_equal(oof2.coef[:, i, :], oof.coef[:, i, :])
        assert np.array_equal(oof2.base[:, i], oof.base[:, i])
        others = np.setdiff1d(np.arange(len(target)), [i])
        assert not np.array_equal(oof2.per_repeat[:, others, :], oof.per_repeat[:, others, :]), \
            "the perturbation should change the explanations of the other wards"
        wards2 = wards.copy()
        wards2["wqs_2013"] = y2                           # the changed score reaches every input of the rules
        res2 = E.ward_deficits(oof2, features, wards2, dictionary)
        ward = int(features.index[i])
        pd.testing.assert_frame_equal(res2.deficits[res2.deficits["ward_no"] == ward].reset_index(drop=True),
                                      result.deficits[result.deficits["ward_no"] == ward].reset_index(drop=True))
        pd.testing.assert_frame_equal(
            res2.diagnostics[res2.diagnostics["ward_no"] == ward].reset_index(drop=True),
            result.diagnostics[result.diagnostics["ward_no"] == ward].reset_index(drop=True))


def test_explanations_come_from_the_benchmark_splits(oof):
    assert len(oof.alphas) == N_REPEATS * 5
    assert oof.alphas[["repeat", "fold"]].drop_duplicates().shape[0] == N_REPEATS * 5
    assert (oof.alphas["alpha"] > M.RIDGE_ALPHAS.min()).all() and (oof.alphas["alpha"] < M.RIDGE_ALPHAS.max()).all()


# --------------------------------------------------------------------------------------------------
# Reproducibility (issue 13)
# --------------------------------------------------------------------------------------------------
def test_deterministic_rerun_and_files_up_to_date(wards, features, dictionary, result):
    _, again = E.run_ward_diagnostics(wards, features, dictionary)
    for name, a, b in (("ward_diagnostics.csv", result.diagnostics, again.diagnostics),
                       ("ward_deficits.csv", result.deficits, again.deficits)):
        h1 = hashlib.sha256(E.to_csv_text(a).encode()).hexdigest()
        h2 = hashlib.sha256(E.to_csv_text(b).encode()).hexdigest()
        assert h1 == h2, f"{name}: two runs differ"
        on_disk = hashlib.sha256(require_artefact(f"results/{name}").read_bytes()).hexdigest()
        assert on_disk == h1, f"results/{name} is stale: run python scripts/06_ward_diagnostics.py"


def test_summary_json_matches_tables(result):
    with open(require_artefact("results/ward_diagnostics_summary.json"), encoding="utf-8") as fh:
        s = json.load(fh)
    d = result.deficits
    flagged = d["main_deficit_domain"] != E.NO_DEFICIT
    assert s["n_wards"] == len(d) == 198
    assert s["n_wards_with_material_deficit"] == int(flagged.sum())
    for g, k in s["main_deficit_domain_counts"].items():
        assert k == int((d["main_deficit_domain"] == g).sum())
    assert s["rules"]["tau_wqs_points"] == TAU and s["rules"]["stability"] == STABILITY


# --------------------------------------------------------------------------------------------------
# Groups and the material-deficit rule (issue 14)
# --------------------------------------------------------------------------------------------------
def test_groups_partition_features_and_context_is_direction_zero(result, features, dictionary):
    direction = _direction(dictionary)
    listed = [c for cols in result.groups.values() for c in cols]
    assert sorted(listed) == sorted(features.columns) and len(listed) == len(set(listed))
    assert all(direction[c] == 0 for c in result.groups[E.CONTEXT_GROUP])
    for g, cols in result.groups.items():
        if g != E.CONTEXT_GROUP:
            assert all(direction[c] != 0 for c in cols), g
    service = [g for g in result.groups if g != E.CONTEXT_GROUP]
    rows = result.diagnostics[result.diagnostics["ward_no"] == result.diagnostics["ward_no"].iloc[0]]
    assert rows["domain"].tolist() == service + [E.NOT_INTERPRETED_GROUP, E.CONTEXT_GROUP]
    assert rows["kind"].tolist() == ["service"] * len(service) + ["not_interpreted", "context"]


def test_group_contributions_add_up_to_prediction(result, oof):
    total = result.diagnostics.groupby("ward_no", sort=True)["contrib_mean"].sum().loc[oof.wards].to_numpy()
    assert np.allclose(oof.base.mean(axis=0) + total, oof.pred.mean(axis=0), rtol=0, atol=1e-10)


def _independent_group_sums(oof, result, dictionary) -> tuple[list[str], np.ndarray]:
    """Group sums recomputed here: a service indicator counts in its domain only in repeats where the
    fold model's coefficient has the sign of its direction; the rest of the service contributions form
    the not-interpreted group; direction-0 features form the context group."""
    direction = _direction(dictionary).loc[oof.features].to_numpy()
    C, K = oof.per_repeat, oof.coef
    agree = (direction != 0) & (np.sign(K) == direction)
    service = [g for g in result.groups if g != E.CONTEXT_GROUP]
    cols = []
    for g in service:
        idx = [oof.features.index(c) for c in result.groups[g]]
        cols.append((C[..., idx] * agree[..., idx]).sum(axis=-1))
    cols.append((C * ((direction != 0) & ~agree)).sum(axis=-1))
    cols.append(C[..., direction == 0].sum(axis=-1))
    return service + [E.NOT_INTERPRETED_GROUP, E.CONTEXT_GROUP], np.stack(cols, axis=-1)


def test_material_deficit_rule(result, oof, dictionary):
    names, S = _independent_group_sums(oof, result, dictionary)           # (R, n, G)
    k_min = E.min_repeats(S.shape[0], STABILITY)
    assert k_min == 8
    expected = (S <= -TAU).sum(axis=0) >= k_min
    expected[:, names.index(E.CONTEXT_GROUP)] = False                       # context is never a deficit
    expected[:, names.index(E.NOT_INTERPRETED_GROUP)] = False               # nor are uninterpreted contributions
    got = result.diagnostics["material"].to_numpy().reshape(len(oof.wards), len(names))
    assert np.array_equal(got, expected)
    assert np.allclose(result.diagnostics["contrib_mean"].to_numpy().reshape(expected.shape), S.mean(axis=0),
                       rtol=0, atol=1e-12)
    assert not result.diagnostics.loc[result.diagnostics["kind"] != "service", "material"].any()


def test_contributions_against_direction_never_count_in_a_service_domain(oof, result, dictionary):
    """A contribution whose fold coefficient runs against the reviewed direction (e.g. lat_public, whose
    coefficient is positive in most folds) must neither create nor offset a service deficit: it is
    reported in the not-interpreted group (review VB-2)."""
    direction = _direction(dictionary).loc[oof.features].to_numpy()
    j = oof.features.index("lat_public")
    against = np.sign(oof.coef[..., j]) != direction[j]
    assert against.mean() > 0.5, "lat_public was expected to have a coefficient against its direction"
    names, S = _independent_group_sums(oof, result, dictionary)
    # removing lat_public's contributions where its coefficient is against the direction leaves the
    # sanitation sum unchanged: they were never in it
    k = names.index("Household sanitation and drainage")
    C2 = oof.per_repeat.copy()
    C2[..., j] = np.where(against, 0.0, C2[..., j])
    names2, S2 = _independent_group_sums(oof._replace(per_repeat=C2), result, dictionary)
    assert np.array_equal(S[..., k], S2[..., k])
    ni = result.diagnostics[result.diagnostics["kind"] == "not_interpreted"]["contrib_mean"].abs()
    assert ni.max() > 0, "some contributions are expected to be uninterpreted"


def test_main_deficit_is_most_negative_material_domain(result):
    diag = result.diagnostics
    for _, r in result.deficits.iterrows():
        mat = diag[(diag["ward_no"] == r["ward_no"]) & diag["material"]]
        assert r["n_material"] == len(mat)
        assert json.loads(r["material_domains"]) == mat.sort_values("contrib_mean")["domain"].tolist()
        if mat.empty:
            assert r["main_deficit_domain"] == E.NO_DEFICIT
            assert r["summary"] == E.NO_DEFICIT_TEXT
            assert r["n_indicators"] == 0 and json.loads(r["indicators"]) == []
            assert pd.isna(r["main_deficit_contrib_mean"])
        else:
            best = mat.loc[mat["contrib_mean"].idxmin()]
            assert r["main_deficit_domain"] == best["domain"]
            assert r["main_deficit_contrib_mean"] == best["contrib_mean"] < 0


def test_not_all_wards_flagged(result):
    flagged = (result.deficits["main_deficit_domain"] != E.NO_DEFICIT).sum()
    n = len(result.deficits)
    assert 0 < flagged < n, "the rule must neither flag every ward (issue 14) nor none"
    assert flagged < n / 2, "the specification expects a minority of wards to be flagged"


# --------------------------------------------------------------------------------------------------
# Indicators to examine: rules (i)-(iv) (issues 5 and 14)
# --------------------------------------------------------------------------------------------------
def test_every_listed_indicator_satisfies_rules_i_to_v(indicators, result, oof, features, dictionary):
    assert not indicators.empty
    direction = _direction(dictionary)
    medians = features.median()
    pos_w = {w: i for i, w in enumerate(oof.wards)}
    pos_f = {c: j for j, c in enumerate(oof.features)}
    material = result.deficits.set_index("ward_no")["material_domains"].map(json.loads)
    k_min = E.min_repeats(N_REPEATS, STABILITY)
    for _, ind in indicators.iterrows():
        w, f = ind["ward_no"], ind["feature"]
        c = oof.per_repeat[:, pos_w[w], pos_f[f]]
        x, med, dirn = features.at[w, f], medians[f], direction[f]
        assert dirn != 0, f"(i) ward {w}: context feature {f} listed"
        assert (c < 0).sum() >= k_min and c.mean() < 0, f"(ii) ward {w}: {f} not stably negative"
        assert (x < med) if dirn > 0 else (x > med), f"(iii) ward {w}: {f} not on the undesirable side"
        k = oof.coef[:, pos_w[w], pos_f[f]]
        assert (np.sign(k) == dirn).sum() >= k_min, f"(iv) ward {w}: fold coefficients of {f} disagree with direction"
        assert c.mean() <= -TAU_INDICATOR, f"(v) ward {w}: {f} contributes less than {TAU_INDICATOR} points"
        assert ind["domain"] in material[w], f"ward {w}: {f} is not in one of its material domains"
        assert ind["value"] == pytest.approx(x, abs=1e-6) and ind["city_median"] == pytest.approx(med, abs=1e-6)
        assert ind["contrib_mean"] == pytest.approx(c.mean(), abs=1e-6)
    # listed in order of the most negative contribution first
    for _, g in indicators.groupby("ward_no"):
        assert g.sort_values("rank")["contrib_mean"].is_monotonic_increasing


def test_rule_table_matches_listed_indicators(result, indicators):
    rules = result.feature_rules
    listed = rules[rules["listed"]][["ward_no", "feature"]]
    assert len(listed) == len(indicators)
    assert set(map(tuple, listed.to_numpy())) == set(map(tuple, indicators[["ward_no", "feature"]].to_numpy()))
    all_rules = rules[["rule_i_direction", "rule_ii_stable_negative", "rule_iii_undesirable_side",
                       "rule_iv_coef_agrees", "rule_v_material_size", "in_material_domain"]].all(axis=1)
    assert rules["listed"].equals(all_rules)


def test_coefficients_disagreeing_with_direction_are_never_listed(indicators, oof, dictionary):
    """Rule (iv) uses only the fold models that explained the ward: an indicator is never listed when
    those models' coefficients run against its direction in more than 2 of the 10 repeats; features
    whose coefficient runs against the direction in every fold are never listed at all."""
    direction = _direction(dictionary).loc[oof.features].to_numpy()
    agree = (np.sign(oof.coef) == direction).sum(axis=0)                  # (n, p) repeats that agree
    k_min = E.min_repeats(N_REPEATS, STABILITY)
    pos_w = {w: i for i, w in enumerate(oof.wards)}
    for _, ind in indicators.iterrows():
        assert agree[pos_w[ind["ward_no"]], oof.features.index(ind["feature"])] >= k_min
    never = {f for j, f in enumerate(oof.features) if direction[j] != 0 and (agree[:, j] == 0).all()}
    assert never, "expected features whose fold coefficients always run against the direction"
    assert not never & set(indicators["feature"])


def test_no_direction_zero_feature_is_ever_listed(indicators, dictionary):
    direction = _direction(dictionary)
    assert (indicators["feature"].map(direction) != 0).all()
    assert "phone_mobile_only" not in set(indicators["feature"])


def test_best_ward_not_told_mobile_only_and_worst_ward_flagged(result):
    d = result.deficits.set_index("ward_no")
    best = d.loc[BEST_WARD]
    assert "mobile" not in best["indicators"].lower() and "mobile" not in best["summary"].lower()
    assert best["main_deficit_domain"] == E.NO_DEFICIT          # rank 1: nothing material
    worst = d.loc[WORST_WARD]
    assert worst["main_deficit_domain"] != E.NO_DEFICIT and worst["n_indicators"] > 0


def test_complementary_pairs_have_opposite_directions(dictionary):
    direction = _direction(dictionary)
    pairs = [("lat_within_premises", "open_defecation"), ("lat_within_premises", "lat_public"),
             ("water_tap_treated", "water_tap_untreated"), ("drain_closed", "drain_open"),
             ("drain_closed", "drain_none"), ("water_within_premises", "water_away"),
             ("light_electric", "light_none"), ("lat_flush_sewer", "lat_pit_open")]
    for good, bad in pairs:
        assert direction[good] == 1 and direction[bad] == -1, (good, bad)


# --------------------------------------------------------------------------------------------------
# Ethics and wording (issues 12 and 15)
# --------------------------------------------------------------------------------------------------
def test_no_scheduled_caste_or_tribe_anywhere(result, oof, indicators):
    banned = ("sc_share", "st_share", "caste", "tribe", "scheduled")
    names = " ".join(oof.features + list(result.groups)).lower()
    text = " ".join(result.deficits["indicators"].tolist() + result.deficits["summary"].tolist()).lower()
    for word in banned:
        assert word not in names and word not in text, word


def test_wording_is_associational_not_causal(result):
    texts = (result.deficits["summary"].tolist() + list(result.groups) + [E.INDICATOR_PHRASE, E.NO_DEFICIT_TEXT]
             + [i["label"] for s in result.deficits["indicators"] for i in json.loads(s)])
    texts = [t.replace(TECHNICAL_TERM, "") for t in texts]
    bad = sorted({m.group(0) for t in texts for m in [CAUSAL_WORDS.search(t)] if m})
    assert not bad, f"causal or prescriptive wording in the diagnostics: {bad}"
    flagged = result.deficits[result.deficits["n_indicators"] > 0]
    assert flagged["summary"].str.contains(E.INDICATOR_PHRASE, regex=False).all()


# --------------------------------------------------------------------------------------------------
# Helpers and input checks
# --------------------------------------------------------------------------------------------------
def test_min_repeats():
    assert E.min_repeats(10, 0.8) == 8 and E.min_repeats(10, 0.75) == 8 and E.min_repeats(5, 0.8) == 4
    assert E.min_repeats(1, 0.8) == 1
    with pytest.raises(ValueError):
        E.min_repeats(10, 0)


def test_domain_sums_frame_and_array_agree(oof, result):
    frame = E.domain_sums(oof.mean, result.groups)
    arr = E.domain_sums(oof.per_repeat, result.groups, oof.features).mean(axis=0)
    assert list(frame.columns) == list(result.groups)
    assert np.allclose(frame.to_numpy(), arr, rtol=0, atol=1e-12)


def test_ward_deficits_rejects_misaligned_inputs(oof, features, wards, dictionary):
    with pytest.raises(ValueError, match="same order"):
        E.ward_deficits(oof, features, wards.iloc[::-1], dictionary)
    with pytest.raises(ValueError, match="do(es)? not match"):
        E.ward_deficits(oof, features[features.columns[::-1]], wards, dictionary)
    with pytest.raises(ValueError, match="tau"):
        E.ward_deficits(oof, features, wards, dictionary, tau=0.0)
    with pytest.raises(ValueError, match="tau"):
        E.ward_deficits(oof, features, wards, dictionary, tau_indicator=0.0)


def test_summary_quotes_value_and_median_with_their_unit(result):
    """Review VB-6: the one-line summary gives the city median with the same unit and precision as the
    ward's value (e.g. '15.00% of households (city median 1.05%)')."""
    quoted = re.compile(r": (-?[\d.]+)(%| )([^()]*?) ?\(city median (-?[\d.]+)(%| )([^)]*)\)")
    n = 0
    for text in result.deficits["summary"]:
        for m in quoted.finditer(text):
            value, median = m.group(1), m.group(4)
            assert len(value.split(".")[-1]) == len(median.split(".")[-1]), m.group(0)
            if m.group(2) == "%":
                assert m.group(5) == "%", m.group(0)
            else:
                assert m.group(3).strip() == m.group(6).strip(), m.group(0)
            n += 1
    assert n > 0


def test_no_deficit_label_survives_plain_csv_reading():
    """The 'no material deficit' value is not a pandas missing-value marker (review VE-F11 / VF-16)."""
    d = pd.read_csv(require_artefact("results/ward_deficits.csv"))
    assert not d["main_deficit_domain"].isna().any()
    assert (d["main_deficit_domain"] == E.NO_DEFICIT).sum() > 0


def test_ward_table_agrees_with_explanations(oof):
    """results/ward_table.csv (written by 02) holds the same out-of-fold predictions."""
    t = V.read_result_csv(require_artefact("results/ward_table.csv")).set_index("ward_no").loc[oof.wards]
    assert np.abs(t["pred_oof"].to_numpy() - oof.pred.mean(axis=0)).max() < 1e-9
    assert np.allclose(t["residual"], t["wqs_2013"] - t["pred_oof"], rtol=0, atol=1e-12)
