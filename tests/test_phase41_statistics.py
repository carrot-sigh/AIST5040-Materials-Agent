import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase41_statistics import describe, paired_report


def test_no_data_is_null_and_all_pairs_stay_listed():
    r = paired_report([102, 103, 104, 105, 106], {}, {})
    assert r["paired_differences"]["mean"] is None
    assert r["missing_or_incomplete_seeds"] == [102, 103, 104, 105, 106]
    assert r["paired_differences"]["mean_t_interval_95"] is None


def test_effect_sizes_intervals_and_five_pair_limit():
    r = paired_report([102, 103, 104, 105, 106],
                      {s: 0 for s in range(102, 107)},
                      {s: s - 101 for s in range(102, 107)})
    assert r["paired_differences"]["mean"] == 3
    assert r["paired_differences"]["sample_sd"] > 0
    assert r["paired_differences"]["paired_standardized_effect_dz"] > 0
    assert len(r["paired_differences"]["mean_t_interval_95"]) == 2
    assert len(r["bootstrap_mean_percentile_interval_95"]) == 2
    assert r["exact_sign_flip"]["p_two_sided"] == .0625


def test_zero_variance_effect_and_interval_not_invented():
    r = paired_report([102, 103], {102: 1, 103: 1}, {102: 2, 103: 2})
    assert r["paired_differences"]["paired_standardized_effect_dz"] is None
    assert r["paired_differences"]["mean_t_interval_95"] is None
    assert describe([1])["sample_sd"] is None
