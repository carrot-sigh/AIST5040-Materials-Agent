"""Exact, non-overlapping launch environments for subscription Codex and private Responses."""
import contextlib
import os
import socket
import stat
import subprocess
import time
from pathlib import Path
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from .config import BASE, CLI, MODEL, ROOT

PATH = "/usr/local/bin:/usr/bin:/bin"
DENIED = {"OPENAI_API_KEY","LLM_AGENT_API_KEY","MIXROUTE_API_KEY","OPENAI_BASE_URL","OPENAI_API_BASE",
          "CODEX_API_KEY","LLM_AGENT_MODEL","LLM_AGENT_BASE_URL","LLM_AGENT_ACTOR_AUTHORIZATION"}

def codex_env(source=None):
    source = os.environ if source is None else source
    allow = ("HOME","CODEX_HOME","SSL_CERT_FILE","SSL_CERT_DIR","HTTPS_PROXY","HTTP_PROXY","NO_PROXY",
             "ALL_PROXY","http_proxy","https_proxy","all_proxy","no_proxy","CODEX_CA_CERTIFICATE")
    out = {k:source[k] for k in allow if k in source}
    out.update(PATH=PATH,PYTHONDONTWRITEBYTECODE="1")
    for key in DENIED:
        out.pop(key,None)
    assert not DENIED.intersection(out)
    return out

def codex_gate(room, env=None):
    env = codex_env(env)
    home = Path(env.get("HOME",str(Path.home())))
    conf = Path(env.get("CODEX_HOME",home/".codex"))
    layers = {Path("/etc/codex/config.toml"),Path("/etc/codex/managed_config.toml"),
              Path("/etc/codex/requirements.toml"),conf/"config.toml"}
    layers.update(x/".codex/config.toml" for x in (room,*room.parents,ROOT))
    for p in (conf/".env",room/".env"):
        if p.exists():
            return "CODEX_DOTENV_UNVERIFIED"
    for p in sorted(layers):
        if not p.exists():
            continue
        with p.open("rb") as f:
            parsed = tomllib.load(f)
        if (parsed.get("model_provider","openai")!="openai" or parsed.get("forced_login_method","chatgpt")!="chatgpt"
                or parsed.get("profile") or "openai" in parsed.get("model_providers",{})
                or any("base_url" in k or "api_key" in k for k in parsed)
                or set(parsed.get("mcp_servers",{}))-{"materials"}):
            return "CODEX_PROVIDER_UNVERIFIED"
    try:
        proc = subprocess.run([CLI,"login","status"],cwd=room,env=env,capture_output=True,text=True,timeout=10)
        if proc.returncode==0 and "Logged in using ChatGPT" in (proc.stdout+proc.stderr).splitlines():
            return None
    except (OSError,subprocess.TimeoutExpired):
        pass
    return "CODEX_SUBSCRIPTION_UNVERIFIED"

def private_file(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd) as f:
        st=os.fstat(f.fileno())
        if st.st_uid!=os.getuid() or not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode)!=0o600:
            raise PermissionError("M7_CREDENTIAL_PERMISSIONS")
        return f.read()

def private_settings(root=ROOT, *, terminal_key=None):
    """Invoked only inside a dedicated live M7 process. No inherited provider defaults."""
    from dotenv import dotenv_values
    from io import StringIO
    source=root/".env.llm-agent"
    cfg=dotenv_values(stream=StringIO(private_file(source)),interpolate=False)
    if cfg.get("LLM_AGENT_BASE_URL",BASE)!=BASE or cfg.get("LLM_AGENT_MODEL",MODEL)!=MODEL:
        raise ValueError("M7_ROUTE_MISMATCH")
    secret=root/".secrets/m7_private_api_key"
    if terminal_key and terminal_key.strip():
        key=terminal_key.strip()
    elif secret.exists():
        excluded=subprocess.run(["git","check-ignore","-q","--",".secrets/m7_private_api_key"],cwd=root,timeout=5)
        if excluded.returncode or secret.parent.is_symlink():
            raise ValueError("M7_SECRET_NOT_ISOLATED")
        key=private_file(secret).strip()
    else:
        key=(cfg.get("LLM_AGENT_API_KEY") or "").strip()
    if not key or not cfg.get("LLM_AGENT_ACTOR_AUTHORIZATION"):
        raise ValueError("BLOCKED_AUTH")
    return {"LLM_AGENT_API_KEY":key,"LLM_AGENT_MODEL":MODEL,"LLM_AGENT_BASE_URL":BASE,
            "LLM_AGENT_ACTOR_AUTHORIZATION":cfg["LLM_AGENT_ACTOR_AUTHORIZATION"]}

def credential_status(root=ROOT, *, terminal_key=None):
    """Only the isolated M7 child inspects registered credential inputs."""
    try:
        private_settings(root, terminal_key=terminal_key)
    except FileNotFoundError:
        return "BLOCKED_AUTH"
    except (ValueError, OSError) as exc:
        code = str(exc)
        return code if code in {"BLOCKED_AUTH","M7_ROUTE_MISMATCH","M7_SECRET_NOT_ISOLATED","M7_CREDENTIAL_PERMISSIONS"} else "M7_CREDENTIAL_PERMISSIONS"
    return "READY"


def m7_env(env, terminal_key):
    """Augment a fresh, allowlisted M7 subprocess environment; never modify the host."""
    if terminal_key and terminal_key.strip():
        return {**env, "LLM_AGENT_API_KEY":terminal_key}
    return env


def private_preflight(terminal_key=None):
    from .config import PY, PACKAGE
    # The key travels only to the private checker. The child returns a status code.
    try:
        child = subprocess.run([str(PY), "-B", str(PACKAGE/"entry.py"), "_auth-status"],
                               cwd=ROOT, env=m7_env({"PATH":PATH, "CUDA_VISIBLE_DEVICES":""},terminal_key),
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return "M7_AUTH_PREFLIGHT_ERROR"
    code = child.stdout.strip()
    if child.returncode != 0 or code not in {"READY","BLOCKED_AUTH","M7_ROUTE_MISMATCH",
                                              "M7_SECRET_NOT_ISOLATED","M7_CREDENTIAL_PERMISSIONS"}:
        return "M7_AUTH_PREFLIGHT_ERROR"
    return None if code == "READY" else code


@contextlib.contextmanager
def private_client(*, terminal_key=None):
    from materials_agent.agent.remote_responses import remote_responses_client
    scoped=private_settings(terminal_key=terminal_key)
    try:
        os.environ.update(scoped)
        with remote_responses_client() as client:
            # Client has captured the headers. Physics grandchildren receive no API credentials.
            for key in scoped:
                os.environ.pop(key,None)
            yield client
    finally:
        for key in scoped:
            os.environ.pop(key,None)

def tunnel(connect=socket.create_connection,sleep=time.sleep):
    for i in range(3):
        try:
            with connect(("127.0.0.1",28766),timeout=2):
                return True
        except OSError:
            if i<2:
                sleep(2**i)
    return False

def error_code(exc):
    status=getattr(exc,"status_code",None)
    body=getattr(exc,"body",None)
    code=str(getattr(exc,"code","") or "")
    if isinstance(body,dict):
        nested=body.get("error",body)
        if isinstance(nested,dict):
            code+=" "+str(nested.get("code",""))+" "+str(nested.get("type",""))+" "+str(nested.get("message",""))
    detail=(code+" "+str(exc)).lower()
    if status in (401,403):return "M7_AUTH_"+str(status)
    if any(s in detail for s in ("insufficient_quota","insufficient balance","billing_hard_limit","quota exhausted","credit balance","quota_exceeded")):return "M7_QUOTA"
    if status==429:return "M7_RATE_LIMIT"
    if status==404 or "model_not_found" in detail or "unsupported model" in detail:return "M7_MODEL_UNAVAILABLE"
    if "reasoning" in detail and status in (400,422):return "M7_EFFORT_UNSUPPORTED"
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():return "M7_TIMEOUT"
    if isinstance(exc,ConnectionError) or type(exc).__name__=="APIConnectionError":return "BLOCKED_TUNNEL"
    if status is not None and status>=500:return "M7_GATEWAY_TEMPORARY"
    return "M7_INVALID_TOOL_CALL" if ("tool" in detail or "parse" in type(exc).__name__.lower()) else "M7_API_ERROR"

M7_CIRCUIT={"BLOCKED_AUTH","BLOCKED_TUNNEL","M7_AUTH_401","M7_AUTH_403","M7_QUOTA","M7_MODEL_UNAVAILABLE",
            "M7_EFFORT_UNSUPPORTED","M7_ROUTE_MISMATCH","M7_CREDENTIAL_PERMISSIONS","M7_CREDENTIAL_OR_ACTOR_MISSING","M7_SMOKE_FAILED","M7_SMOKE_UNVERIFIED"}

