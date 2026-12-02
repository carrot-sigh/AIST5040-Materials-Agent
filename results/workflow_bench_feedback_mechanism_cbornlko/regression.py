"""Run the affected frozen tests with their original fixture and module identity."""
import os
import pytest
from study import BASE, FROZEN, codex_cli
from workflow_bench import contracts
from pathlib import Path
for module in (codex_cli,contracts):
    assert Path(module.__file__).resolve().is_relative_to(FROZEN/"candidate")
    print("tested_module",module.__file__,flush=True)
os.environ["WB_V2_VALIDATED"]=str(FROZEN/"validated")
tests=FROZEN/"candidate/workflow_bench/tests"
raise SystemExit(pytest.main(["-q","--import-mode=importlib","-p","no:cacheprovider","--basetemp="+str(BASE/"frozen-test-tmp"),
                              str(tests/"test_codex_cli.py"),str(tests/"test_report_bindings_v2.py")]))

