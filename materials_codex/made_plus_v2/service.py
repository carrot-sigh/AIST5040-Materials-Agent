"""Native MCP entry point with a host-bound episode and six shared tools."""
import os,sys
from pathlib import Path
from pydantic import Field,model_validator
from materials_codex.contracts import Model
from materials_codex.multigenerator.server import SCHEMA,serve
from .study import make

class Screen(Model):
    candidate_id:str|None=None
    candidate_ids:list[str]|None=Field(default=None,min_length=1,max_length=8)

    @model_validator(mode="after")
    def check_choice(self):
        if (self.candidate_id is None)==(self.candidate_ids is None):
            raise ValueError("choose_one_screen_form")
        return self

def main(run,label):
    if label.split("-")[0] not in ("M4","M5"):
        raise ValueError("unknown_native_allocation")
    SCHEMA["screen"]=(Screen,"Buy single-point CHGNet for one candidate_id or a batch of 1–8 explicit candidate_ids. Each costs one slot.")
    os.environ.update(CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",WANDB_MODE="disabled",MPLCONFIGDIR=str(run/"tmp"),TMPDIR=str(run/"tmp"))
    serve(lambda:make(run,label))

