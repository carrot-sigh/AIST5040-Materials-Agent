"""Isolated official Chemeleon sampler. Preserve the raw output of each paid draw."""
from pathlib import Path
import sys,json,random,hashlib
import numpy as np
import torch
from chemeleon.modules.chemeleon import Chemeleon
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.core import Composition
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def main(assets,dest):
    inputs=json.loads((dest/"jobs.json").read_text());seed=inputs["seed"]
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    files=[]
    for name in ("chemeleon-composition","clip-composition"):
        ref=json.loads((assets/"weights"/(name+".json")).read_text());p=assets/"weights"/ref["file"]
        if sha(p)!=ref["sha256"]:raise ValueError("weight_hash")
        files.append(str(p))
    text=json.loads((assets/"weights/text-encoder.json").read_text())
    if any(sha(assets/"lfoppiano/MatTPUSciBERT"/n)!=v for n,v in text["files"].items()):raise ValueError("backbone_hash")
    model=Chemeleon.load_from_checkpoint(files[0],path_ckpt_clip=files[1],map_location="cpu").eval().to("cuda:0")
    rows=[]
    for formula,atoms,count in inputs["jobs"]:
        with torch.inference_mode():batch=model.sample(text_input=formula,n_atoms=atoms,n_samples=count)
        if batch is not None and len(batch)!=count:raise ValueError("sample_count_mismatch")
        for sample in batch if batch is not None else [None]*count:
            rec={"actual_seed":seed,"expected_formula":formula,"expected_atoms":atoms}
            try:
                st=AseAtomsAdaptor.get_structure(sample);p=dest/f"raw_{len(rows):03}.cif";st.to(filename=str(p))
                rec.update(path=str(p),expected_sha=sha(p),composition_matches=st.composition.reduced_composition==Composition(formula).reduced_composition,
                           dimension_ok=max(st.lattice.abc)<=60 and len(st)==atoms)
            except Exception as exc:rec["failure"]=str(exc)
            rows.append(rec)
    (dest/"generated.json").write_text(json.dumps(rows))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))

