"""CLI bootstrap for the existing V2 interpreter and its isolated DSPy dependency."""
import argparse
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from materials_codex.experiment_scheduler_v2_2_terminal.config import DSPY,SCOPE,REVISION,atomic,check_config,plan,read,sha
sys.path.append(str(DSPY))

def main():
    # Keep the inherited key out of ordinary imports, helper processes and logs.
    terminal_key = os.environ.pop("LLM_AGENT_API_KEY", None)
    for name in ("LLM_AGENT_ACTOR_AUTHORIZATION", "LLM_AGENT_MODEL", "LLM_AGENT_BASE_URL"):
        os.environ.pop(name, None)
    if sys.argv[1:] == ["inspect"]:
        from materials_codex.experiment_scheduler_v2_2_terminal.config import MODEL, ORDER, NATIVE_SKILLS, limits
        skills = {"M4": None}
        for method, (_, path, digest) in NATIVE_SKILLS.items():
            if sha(ROOT/path) != digest:
                raise ValueError(f"{method}_SKILL_IDENTITY_MISMATCH")
            skills[method] = str(path)
        print(json.dumps({"model": MODEL, "skills": skills,
                          "phases": {b: {"methods": ms, "limits": limits(b)} for b, ms in ORDER.items()}}, indent=2))
        return 0
    if sys.argv[1:] == ["auth-status"]:
        from materials_codex.experiment_scheduler_v2_2_terminal.channels import private_preflight
        reason = private_preflight(terminal_key)
        print(reason or "READY")
        return int(reason is not None)
    if sys.argv[1:] == ["_auth-status"]:
        from materials_codex.experiment_scheduler_v2_2_terminal.channels import credential_status
        print(credential_status(terminal_key=terminal_key))
        return 0
    if len(sys.argv)>1 and sys.argv[1] in ("_worker","_service","_smoke"):
        from materials_codex.experiment_scheduler_v2_2_terminal.worker import run
        action,folder,b,m,s=sys.argv[1:]
        return run(action,Path(folder),int(b),m,int(s),terminal_key=terminal_key if m=="M7" else None)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","dry-run","status","smoke","start","resume"))
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--approve-config-sha256")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--release-unstarted",action="store_true")
    args=parser.parse_args()
    root=args.run_dir.resolve()
    if root.parent!=SCOPE or not root.is_dir():parser.error("Choose a prepared extension run directory.")
    if args.action=="prepare":
        if not root.name.startswith("prep_"):parser.error("Use a new prep_ directory for this revision.")
        if (root/"scheduler_config.json").exists() and read(root/"scheduler_config.json").get("revision")!=REVISION:
            parser.error("Preparation belongs to another revision.")
        if (root/"authorization.json").exists() or (root/"smoke_authorization.json").exists() or any(root.glob("budget*/*/intent.json")) or (root/"smoke/intent.json").exists():
            parser.error("Preparation is closed after authorization or first reservation")
        for b in (16,50):(root/f"budget{b}").mkdir(exist_ok=True)
        atomic(root/"scheduler_config.json",plan())
        atomic(root/"config_identity.json",{"sha256":sha(root/"scheduler_config.json")})
        from materials_codex.experiment_scheduler_v2_2_terminal.scheduler import publish
        publish(root)
    elif args.action=="dry-run":
        check_config(root)
        if any((root/n).exists() for n in ("authorization.json","smoke_authorization.json")):parser.error("Use a separate preparation directory for new validation after start")
        from materials_codex.experiment_scheduler_v2_2_terminal.tests import dry_run
        result=dry_run(root)
        atomic(root/"config_identity.json",{"sha256":sha(root/"scheduler_config.json"),
              "six_cpu_tests_passed":result==0,"tested_config_sha256":sha(root/"scheduler_config.json"),
              "regression_log_sha256":sha(root/"regression_tests.log")})
        return result
    elif args.action=="smoke":
        from materials_codex.experiment_scheduler_v2_2_terminal.scheduler import smoke_only
        return smoke_only(root,args.approve_config_sha256,terminal_key=terminal_key)
    elif args.action=="status":
        from materials_codex.experiment_scheduler_v2_2_terminal.scheduler import current
        print(json.dumps(current(root),indent=2))
    else:
        from materials_codex.experiment_scheduler_v2_2_terminal.scheduler import start
        start(root,args.action,args.approve_config_sha256,args.gpu_uuid,args.release_unstarted,terminal_key=terminal_key)

if __name__=="__main__":
    sys.exit(main())

