"""Small, reproducible EOS calibration structures and reference values."""
from __future__ import annotations

import json
from pathlib import Path

from pymatgen.core import Lattice, Structure

from .benchmark import _calculator
from .eos import EOSConfig, evaluate_eos, relax_equilibrium


def calibration_structures():
    def fcc(symbol, a):
        return Structure(Lattice.cubic(a), [symbol]*4,
                         [[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]])
    def rocksalt(a, cation, anion):
        sites = [[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]]
        return Structure(Lattice.cubic(a), [cation]*4+[anion]*4,
                         sites+[[((x+.5)%1),y,z] for x,y,z in sites])
    def diamond(symbol, a):
        fcc_sites = [[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]]
        shift = [.25,.25,.25]
        return Structure(Lattice.cubic(a), [symbol]*8,
                         fcc_sites+[[((x+shift[0])%1),((y+shift[1])%1),((z+shift[2])%1)] for x,y,z in fcc_sites])
    tib2 = Structure(Lattice.hexagonal(3.03, 3.23), ["Ti","B","B"],
                     [[0,0,0],[1/3,2/3,.5],[2/3,1/3,.5]])
    return {
        "diamond": (diamond("C",3.567), 443.0, "https://jarvis-materials-design.github.io/dbdocs/jarvisdft/"),
        "TiC": (rocksalt(4.33,"Ti","C"), None, "235(2) GPa lead: DOI 10.1016/S0925-8388(99)00159-0; full primary source not retrieved; error comparison withheld"),
        "TiN": (rocksalt(4.24,"Ti","N"), None, "271(4) GPa lead: PII S0038109813005929; primary source access denied; error comparison withheld"),
        "TiB2": (tib2, 256.7, "https://pmc.ncbi.nlm.nih.gov/articles/PMC5198855/ (experimental Vinet EOS, 256.7 +/- 7.7 GPa)"),
        "Si": (diamond("Si",5.431), 99.2, "https://jarvis-materials-design.github.io/dbdocs/jarvisdft/"),
        "Al": (fcc("Al",4.05), 79.4, "https://jarvis-materials-design.github.io/dbdocs/jarvisdft/"),
        "MgO": (rocksalt(4.212,"Mg","O"), 165.0, "https://jarvis-materials-design.github.io/dbdocs/jarvisdft/"),
    }


def run_calibration(output: Path, device="cuda:0", config: EOSConfig | None = None):
    output.mkdir(parents=True, exist_ok=False)
    records = []
    cfg = config or EOSConfig()
    for backend in ("chgnet", "mattersim"):
        calc = _calculator(backend, device, Path("results/mattersim_assets/mattersim-v1.0.0-1M.pth"))
        for name, (structure, reference, source) in calibration_structures().items():
            relaxed, prep = relax_equilibrium(structure, calc, cfg)
            relaxed.to(filename=str(output/f"{backend}_{name}_equilibrium.cif"), fmt="cif")
            result = evaluate_eos(relaxed, calc, cfg)
            if not prep["converged"]:
                result.status = "equilibrium_nonconvergence"
                result.bulk_modulus_gpa = None
                result.error = "zero-pressure starting-cell relaxation did not converge"
            pred = result.bulk_modulus_gpa
            records.append({"material": name, "backend": backend, "reference_bulk_modulus_gpa": reference,
                            "reference_source": source, "predicted_bulk_modulus_gpa": pred,
                            "absolute_error_gpa": abs(pred-reference) if pred is not None and reference is not None else None,
                            "relative_error_percent": abs(pred-reference)/reference*100 if pred is not None and reference is not None else None,
                            "threshold_reference_class_gt_200": reference > 200 if reference is not None else None,
                            "threshold_prediction_class_gt_200": pred > 200 if pred is not None else None,
                            "threshold_classification_agrees": (pred > 200) == (reference > 200) if pred is not None and reference is not None else None,
                            "equilibrium_relaxation": prep, "eos": result.to_dict()})
            (output/f"{backend}_{name}.json").write_text(json.dumps(records[-1], indent=2, allow_nan=False)+"\n")
            print(f"{backend} {name}: {result.status}; K={pred}", flush=True)
        try: calc.reset()
        except Exception: pass
        del calc
    summary = {"calibration_scope": "representative fixed ideal crystal structures; validation only, not experimental discovery metrics",
               "records": records,
               "bulk_modulus_threshold_gpa": 200.0,
               "classification_agreement_by_backend": {
                   backend: {"correct": sum(r["threshold_classification_agrees"] is True for r in records if r["backend"] == backend),
                             "total": sum(r["threshold_classification_agrees"] is not None for r in records if r["backend"] == backend)}
                   for backend in ("chgnet","mattersim")},
               "unavailable_count": sum(r["predicted_bulk_modulus_gpa"] is None for r in records)}
    (output/"calibration_v3.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
