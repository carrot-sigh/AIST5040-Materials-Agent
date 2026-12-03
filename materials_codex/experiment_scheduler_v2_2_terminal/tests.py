"""Six focused regressions; only archive reads, temporary journals and simulated processes."""
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import channels, config as c, scheduler as s, worker
from .private_lm import signature
from .recovery import AMBIGUOUS

STATUS = {"status": "completed", "error": None, "outer_decisions": 1,
          "wall_seconds": 0.1, "exit_code": 0, "per_call_grants": 1}


class CPUDriver:
    def __init__(self, gate=None):
        self.sent = []
        self.gate = gate or (lambda *args: None)

    def dispatch(self, out, *job):
        self.sent.append(job)
        c.atomic(out/"intent.json", {"simulated": True})
        # Intentionally end the fixture without producing any physical evidence.
        s.status_set(out, "RUNNING")

    def reconcile(self, out, *job):
        s.record_terminal(out, *job)


class Regressions(unittest.TestCase):
    def setUp(self):
        pins = patch.object(c, "runtime_pins", return_value={})
        pins.start()
        self.addCleanup(pins.stop)
        archived = patch.object(s, "historical_results", return_value=[])
        archived.start()
        self.addCleanup(archived.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = (50, "M5", 79601)
        self.out = c.jobpath(self.root, *self.job)

    def test_01_exact_native_shape_normalizes(self):
        self.out.mkdir(parents=True)
        status = self.out/"status.json"
        c.atomic(status,STATUS)
        witness = status.read_bytes()
        self.assertEqual(set(c.read(status)), {"status","error","outer_decisions","wall_seconds","exit_code","per_call_grants"})
        self.assertEqual(s.current(self.root)["counts"], {"PENDING":len(c.jobs())-1, "RUNNING":1})
        self.assertEqual(status.read_bytes(), witness)
        for malformed in ('{}','null','{"state":[]}', '{"state":"unexpected"}','{"state":'):
            status.write_text(malformed)
            self.assertEqual(s.state(self.out)["reason"], AMBIGUOUS)
        # Neither the malformed legacy receipt nor valid native status is overwritten.
        s.status_set(self.out,"INCOMPLETE",AMBIGUOUS)
        self.assertEqual(status.read_text(),malformed)
        self.assertEqual(s.state(self.out)["state"],"INCOMPLETE")

    def test_02_isolated_skill_attach_and_identity(self):
        from .skill_selection import stage, turn_payload
        room = self.root/"room"
        (room/".git").mkdir(parents=True)
        discovery = {"data": [{"cwd": str(room), "skills": []}]}
        self.assertIsNone(stage(room, "M4"))
        self.assertEqual(turn_payload(room, None, discovery, "task", "medium")[1]["input"],
                         [{"type": "text", "text": "task"}])
        for method, (name, _, digest) in c.NATIVE_SKILLS.items():
            with self.subTest(method=method):
                room = self.root/method
                (room/".git").mkdir(parents=True)
                skill = stage(room, method)
                path = skill[2]
                self.assertEqual(c.sha(path), digest)
                record = {"name": name, "path": str(path), "scope": "repo", "enabled": True}
                discovery = {"data": [{"cwd": str(room), "skills": [record]}]}
                domain, turn = turn_payload(room, skill, discovery, "task", "medium")
                self.assertEqual(domain, [record])
                self.assertEqual([item["type"] for item in turn["input"]], ["skill", "text"])
                path.write_text("tampered")
                with self.assertRaisesRegex(ValueError, f"{method}_SKILL_IDENTITY_MISMATCH"):
                    turn_payload(room, skill, discovery, "task", "medium")

    def test_03_ambiguous_partial_is_retained_queue_continues(self):
        c.atomic(self.out/"status.json", STATUS)
        journal = self.out/"science/state.json"
        c.atomic(journal, {"operations": [{"status": "started"}]})
        before = c.sha(journal)
        driver = CPUDriver()
        for _ in range(2):
            s.iterate(self.root, driver, lambda _:None)
        self.assertEqual(s.state(self.out)["reason"], AMBIGUOUS)
        self.assertEqual(c.sha(journal), before)
        self.assertFalse((self.out/"verified.json").exists())
        self.assertNotIn(self.job, driver.sent)
        self.assertEqual(len(driver.sent), len(c.jobs())-1)
        self.assertEqual(driver.sent[-1], (50,"M7",79605))

    def test_04_medium_signature_request_approval_and_smoke_only(self):
        cfg=c.plan()
        c.atomic(self.root/"scheduler_config.json",cfg)
        fingerprint=c.sha(self.root/"scheduler_config.json")
        c.atomic(self.root/"config_identity.json",{"sha256":fingerprint})
        self.assertEqual(c.check_config(self.root),cfg)
        self.assertEqual((cfg["m7"]["model"],cfg["m7"]["reasoning_effort"]),("gpt-6.2-sol","medium"))
        self.assertEqual(signature()["reasoning_effort"],"medium")
        self.assertEqual(cfg["m7"]["authorization_scope"],c.SMOKE)
        self.assertEqual(cfg["m7"]["campaign_scope"],c.CAMPAIGN)
        self.assertEqual(signature()["lm_sha256"],cfg["config_source_sha256"][str((c.PACKAGE/"private_lm.py").relative_to(c.ROOT))])
        terminal_marker="offline-terminal-marker"
        client=Mock()
        def response(**kw):
            self.assertEqual((kw["model"],kw["reasoning"],kw["store"]),(c.MODEL,{"effort":"medium"},False))
            n=client.responses.create.call_count
            if n<=2:
                tool="capabilities" if n==1 else "finish"
                answer="[[ ## next_thought ## ]]\nInspect the receipt.\n[[ ## next_tool_name ## ]]\n"+tool+"\n[[ ## next_tool_args ## ]]\n{}\n[[ ## completed ## ]]"
            else:
                ref=re.search(r"sha256:[a-f0-9]{64}",json.dumps(kw["input"])).group()
                answer="[[ ## reasoning ## ]]\nRead receipt\n[[ ## answer ## ]]\n"+ref+"\n[[ ## completed ## ]]"
            usage=Mock()
            usage.model_dump.return_value={"input_tokens":9,"output_tokens":3,"total_tokens":12}
            return SimpleNamespace(id="fixture-"+str(n),model=c.MODEL,status="completed",output_text=answer,
                usage=usage,model_extra=None,reasoning=SimpleNamespace(effort="medium"),
                output=[SimpleNamespace(type="message",content=[SimpleNamespace(text=answer)])])
        client.responses.create.side_effect=response
        errors = []
        def fake_process(argv,**kw):
            self.assertEqual(argv[3:],["_smoke",str(self.root),"0","M7","0"])
            self.assertEqual(kw["env"]["CUDA_VISIBLE_DEVICES"],"")
            self.assertEqual(kw["env"].get("LLM_AGENT_API_KEY"), terminal_marker)
            self.assertNotIn(terminal_marker, str(argv))
            with patch.dict(os.environ,kw["env"],clear=True):
                child_key=os.environ.pop("LLM_AGENT_API_KEY")
                out=worker.bind(self.root,0,"M7",0,"_smoke")
                try:
                    reason=worker.private_run(out,self.root,0,"M7",0,True,terminal_key=child_key)
                except (Exception, AssertionError) as exc:
                    errors.append(str(exc))
                    raise
                self.assertIsNone(reason)
                c.atomic(out/"work_exit.json",{"reason":None,"clean_return":True})
            return SimpleNamespace(pid=12345,poll=lambda:0,returncode=0)
        from materials_codex.made_plus_v2 import study
        probe = Mock()
        probe.call.return_value = {"status":"ok","data":{"generators":[]}}
        with patch.object(study,"StudyBuffer",return_value=probe), \
                patch.object(s,"validated_config",return_value=cfg),patch.object(worker,"SCOPE",self.root.parent), \
                patch.object(s,"private_preflight",return_value=None),patch.object(channels,"credential_status",return_value="READY"), \
                patch.object(s,"tunnel",return_value=True),patch.object(channels,"tunnel",return_value=True), \
                patch.object(channels,"private_client",return_value=nullcontext(client)),patch.object(s.subprocess,"Popen",side_effect=fake_process):
            with self.assertRaises(SystemExit):s.smoke_only(self.root,"wrong-hash")
            self.assertEqual(s.smoke_only(self.root,fingerprint,terminal_key=terminal_marker),0, errors)
            self.assertEqual(s.smoke_only(self.root,fingerprint,terminal_key=terminal_marker),0)
        self.assertEqual(client.responses.create.call_count,3)
        self.assertFalse((self.root/"authorization.json").exists())
        self.assertEqual(c.read(self.root/"smoke_authorization.json"),c.approval(c.SMOKE,fingerprint))
        self.assertEqual(s.current(self.root)["counts"],{"PENDING":len(c.jobs())})
        self.assertTrue(worker.verified_smoke(self.root))
        rec=c.read(self.root/"smoke/smoke_receipt.json")
        rec["signature"]["reasoning_effort"]="low"
        c.atomic(self.root/"smoke/smoke_receipt.json",rec)
        self.assertFalse(worker.verified_smoke(self.root))
        cfg["m7"]["reasoning_effort"]="low"
        c.atomic(self.root/"scheduler_config.json",cfg)
        c.atomic(self.root/"config_identity.json",{"sha256":c.sha(self.root/"scheduler_config.json")})
        with self.assertRaisesRegex(ValueError,"RELEASE_CONFIGURATION_DRIFT"):c.check_config(self.root)

    def test_05_blocked_auth_only_affects_m7(self):
        # This fixture contains no credential.
        source=self.root/".env.llm-agent"
        source.write_text("")
        source.chmod(0o600)
        self.assertEqual(channels.credential_status(self.root),"BLOCKED_AUTH")
        cfg=c.plan()
        c.atomic(self.root/"scheduler_config.json",cfg)
        f=c.sha(self.root/"scheduler_config.json")
        with patch.object(s,"validated_config",return_value=cfg),patch.object(s,"private_preflight",return_value="BLOCKED_AUTH"), \
                patch.object(s.Live,"dispatch",side_effect=AssertionError("unexpected process")):
            self.assertEqual(s.smoke_only(self.root,f),1)
            self.assertFalse((self.root/"smoke/intent.json").exists())
            self.assertFalse((self.root/"smoke_authorization.json").exists())
            self.assertEqual(s.state(self.root/"smoke")["reason"],"BLOCKED_AUTH")
            # Run the real campaign entry and gate, substituting only resource checks
            # and the actual external scientific dispatch.
            simulated=CPUDriver()
            with patch.object(s,"reference_check"),patch.object(s,"codex_gate",return_value=None), \
                    patch.object(s,"resource",return_value=True),patch.object(s,"GPU_LEASE_ROOT",self.root), \
                    patch.object(s.Live,"dispatch",lambda _live,out,*j:simulated.dispatch(out,*j)), \
                    patch.object(s.Live,"reconcile",lambda _live,out,*j:s.status_set(out,"COMPLETED")), \
                    patch.object(s,"read",side_effect=lambda path: {"checkpoint_hashes":{}} if path==c.OLD/"gpu_preflight.json" else c.read(path)):
                s.start(self.root,"start",f,"GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        self.assertEqual(simulated.sent,[j for j in c.jobs() if j[1]!="M7"])
        rows=[row for b in (16,50) for row in csv.DictReader((self.root/f"budget{b}/results.csv").read_text().splitlines()) if row["method"]=="M7"]
        self.assertEqual(len(rows),10)
        self.assertEqual({(r["state"],r["reason"],r["sunp"],r["nauc"]) for r in rows},{("SKIPPED","BLOCKED_AUTH","","")})
        self.assertFalse(list(self.root.glob("budget*/M7-*/intent.json")))
        # Auth disappearing after reservation, before model access, has identical accounting.
        detached=self.root/"reserved-m7"
        c.atomic(detached/"work_exit.json",{"clean_return":False,"reason":"BLOCKED_AUTH"})
        s.record_terminal(detached,16,"M7",79601)
        self.assertEqual((s.state(detached)["state"],s.state(detached)["reason"]),("SKIPPED","BLOCKED_AUTH"))
        with patch.object(channels.subprocess,"run",side_effect=OSError):
            self.assertEqual(channels.private_preflight(),"M7_AUTH_PREFLIGHT_ERROR")

    def test_06_queue_order_resume_and_channel_isolation(self):
        all_jobs=c.jobs()
        self.assertEqual(len(set(all_jobs)),65)
        self.assertEqual([b for b,_,_ in all_jobs],[16]*20+[50]*45)
        self.assertEqual(all_jobs[19:21],[(16,"M7",79605),(50,"M1",79601)])
        self.assertEqual(all_jobs[-5:],[(50,"M7",n) for n in c.SEEDS])
        driver=CPUDriver()
        for _ in range(2):s.iterate(self.root,driver,lambda _:None)
        self.assertEqual(driver.sent,all_jobs)
        fields=channels.DENIED|{"MADE_REACT_OPENAI_API_KEY","OPENAI_PROJECT_ID"}
        isolated=channels.codex_env({k:"test-marker" for k in fields})
        self.assertFalse(fields.intersection(isolated))
        self.assertEqual(isolated["PATH"],"/usr/local/bin:/usr/bin:/bin")

        marker="offline-terminal-marker"
        # Real dispatch constructs the child environment; simulate only the spawned process.
        captured=[]
        def process(argv,**kwargs):
            env=kwargs["env"]
            if argv[-2]=="M7":
                self.assertEqual(env.get("LLM_AGENT_API_KEY"),marker)
            else:
                self.assertFalse(fields.intersection(env))
            self.assertNotIn(marker,str(argv))
            captured.append(argv[-2])
            return SimpleNamespace(pid=12345,poll=lambda:0,returncode=0)
        root=self.root/"dispatch-fixture"
        c.atomic(root/"authorization.json",{"fixture":True})
        live=s.Live(root,{"timing":{"trajectory_seconds":7200}},{"gpu_uuid":"fixture"},(),terminal_key=marker)
        with patch.object(s.subprocess,"Popen",side_effect=process):
            for method in c.ORDER[50]:
                live.dispatch(c.jobpath(root,50,method,79601),50,method,79601)
        self.assertEqual(captured,list(c.ORDER[50]))
        self.assertTrue(all(marker.encode() not in p.read_bytes() for p in root.rglob("*") if p.is_file()))

        src=self.root/".env.llm-agent"
        src.write_text("LLM_AGENT_ACTOR_AUTHORIZATION=fixture-actor\n")
        src.chmod(0o600)
        self.assertEqual(channels.credential_status(self.root),"BLOCKED_AUTH")
        settings=channels.private_settings(self.root,terminal_key=marker)
        self.assertEqual(settings["LLM_AGENT_BASE_URL"],c.BASE)
        self.assertEqual(settings["LLM_AGENT_MODEL"],c.MODEL)
        self.assertEqual(settings["LLM_AGENT_API_KEY"],marker)
        self.assertEqual(channels.credential_status(self.root,terminal_key=marker),"READY")
        # Exercise the registered SDK client's real header hook against a local fixture.
        import httpx
        observed=[]
        def local_reply(transport,request):
            self.assertEqual(str(request.url),c.BASE+"/responses")
            self.assertEqual(request.headers["Authorization"],"Bearer "+marker)
            self.assertEqual(request.headers["x-openai-actor-authorization"],"fixture-actor")
            self.assertFalse(set(settings).intersection(os.environ))
            body=json.loads(request.content)
            self.assertEqual((body["model"],body["reasoning"]["effort"],body["store"]),(c.MODEL,c.EFFORT,False))
            observed.append(request.method)
            return httpx.Response(200,json={"id":"offline","object":"response","model":c.MODEL,"status":"completed","output":[]})
        with patch.object(channels,"private_settings",return_value=settings) as reader, \
                patch.object(httpx.HTTPTransport,"handle_request",local_reply), \
                patch("platform.platform",return_value="Linux-offline-fixture"):
            with channels.private_client(terminal_key=marker) as client:
                client.responses.create(model=c.MODEL,reasoning={"effort":c.EFFORT},input="offline fixture")
            reader.assert_called_once_with(terminal_key=marker)
        self.assertEqual(observed,["POST"])
        self.assertFalse(set(settings).intersection(os.environ))


def dry_run(root):
    blocked=[]
    def guard(event,args):
        if event=="subprocess.Popen" and args[1] in (["fc-list","--help"],["fc-list",r"--format=%{file}\n"]):
            return
        if event in {"socket.connect","socket.getaddrinfo","subprocess.Popen","os.system","os.exec","os.posix_spawn"}:
            blocked.append(event)
            raise RuntimeError("offline regression blocked "+event)
    sys.addaudithook(guard)
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Regressions))
    log=stream.getvalue()+"\nBlocked network or experimental process attempts: "+repr(blocked)+"\n"
    sys.stdout.write(log)
    c.atomic(root/"regression_tests.log",log,raw=True)
    return int(not result.wasSuccessful() or bool(blocked))
