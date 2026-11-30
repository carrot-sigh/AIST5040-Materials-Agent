"""Predeclared small-cohort descriptions; offline only, no significance promises."""
from itertools import product
import statistics


def describe(values):
    from scipy.stats import t
    n = len(values)
    mean = statistics.mean(values) if n else None
    sd = statistics.stdev(values) if n >= 2 else None
    interval = None
    if n >= 2 and sd > 0:
        margin = float(t.ppf(.975, n - 1)) * sd / n**.5
        interval = [mean - margin, mean + margin]
    return {"n": n, "values": values, "mean": mean, "sample_sd": sd,
            "mean_t_interval_95": interval,
            "interval_assumptions": "independent seed replicates, approximately normal mean/differences; exploratory at n<=5, not distribution-free; null for n<2 or zero variance"}


def paired_report(planned_seeds, scalar, diagnostic):
    """Mappings contain completed primary endpoints only; missing values are None."""
    from phase4_analyze import exact_paired
    pairs = [{"seed": s, "scalar": scalar.get(s), "diagnostic": diagnostic.get(s),
              "difference": diagnostic[s] - scalar[s]
              if scalar.get(s) is not None and diagnostic.get(s) is not None else None}
             for s in planned_seeds]
    differences = [p["difference"] for p in pairs if p["difference"] is not None]
    result = describe(differences)
    result["paired_standardized_effect_dz"] = (
        result["mean"] / result["sample_sd"]
        if result["sample_sd"] is not None and result["sample_sd"] > 0 else None)
    bootstrap = None
    if len(differences) >= 2 and result["sample_sd"] > 0:
        import numpy as np
        means = [statistics.mean(v) for v in product(differences, repeat=len(differences))]
        bootstrap = [float(v) for v in np.quantile(means, [.025, .975], method="linear")]
    return {"pairs": pairs, "n_planned_pairs": len(planned_seeds),
            "missing_or_incomplete_seeds": [p["seed"] for p in pairs if p["difference"] is None],
            "difference_units": "MatterSim Operational discoveries per 16 fixed evaluation slots",
            "paired_differences": result, "exact_sign_flip": exact_paired(differences),
            "bootstrap_mean_percentile_interval_95": bootstrap,
            "bootstrap_rule": "enumerate all n^n ordered paired-difference resamples; exploratory percentile interval, not exact frequentist coverage",
            "minimum_two_sided_p_for_five_pairs": .0625,
            "incomplete_pair_policy": "all planned pairs listed; no imputation; complete-case quantities explicitly labelled",
            "effect_size_interval": None,
            "effect_size_interval_note": "No reliable standardized-effect interval asserted at five pairs; raw-difference uncertainty intervals provided instead."}
