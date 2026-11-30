"""Minimal GPT V3 action-pool policy reusing the established Responses client."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from time import perf_counter

from .openai_planner import OpenAIPlanner
from .prompts_v3 import SYSTEM_PROMPT,PROMPT_VERSION

FIELDS=('selected_chemical_system','reasoning','expected_advantage','identified_risks')
SCHEMA={'type':'object','properties':{k:{'type':'string'} for k in FIELDS},
        'required':list(FIELDS),'additionalProperties':False}


def validate_decision(parsed,allowed):
    if not isinstance(parsed,dict) or set(parsed)!=set(FIELDS):raise ValueError('strict decision fields required')
    if any(not isinstance(v,str) or not v.strip() or len(v)>5000 for v in parsed.values()):raise ValueError('bounded nonempty strings required')
    if parsed['selected_chemical_system'] not in allowed:raise ValueError('chemical system outside executable pool')
    return parsed


class ChemicalSystemPlanner(OpenAIPlanner):
    """One select_system call per policy, at most two HTTP requests, no tools."""
    def __init__(self,config,**kwargs):
        if config.max_attempts>2:raise ValueError('Phase 3.0 permits at most one retry per variant')
        super().__init__(config,**kwargs)

    def select_system(self,payload):
        allowed=payload['allowed_action_pool']
        if not allowed or len(set(allowed))!=len(allowed):raise ValueError('nonempty unique action pool required')
        if payload['remaining_generation_budget']<16 or payload['remaining_evaluation_budget']<4:raise ValueError('insufficient round budget; no API call')
        if payload['feedback']['scalar']['source_backend']!='chgnet':raise ValueError('CHGNet-only feedback required')
        serialized=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False)
        if len(serialized.encode())>80000:raise ValueError('bounded context exceeded')
        schema=deepcopy(SCHEMA);schema['properties']['selected_chemical_system']['enum']=allowed
        params={'model':self.config.model,'instructions':SYSTEM_PROMPT,'input':serialized,
            'text':{'format':{'type':'json_schema','name':'chemical_system_action','strict':True,'schema':schema}},
            'max_output_tokens':self.config.max_output_tokens}
        if self.config.temperature is not None:params['temperature']=self.config.temperature
        if self.config.reasoning_effort:params['reasoning']={'effort':self.config.reasoning_effort}
        fingerprint=sha256((SYSTEM_PROMPT+serialized).encode()).hexdigest()
        for attempt in range(1,self.config.max_attempts+1):
            started=perf_counter();response=None
            record={'attempt':attempt,'prompt_version':PROMPT_VERSION,'config':self.config.public_dict(),
                'request_sha256':fingerprint,'request':params,'variant':payload['feedback_variant']}
            try:
                response=self.client.responses.create(**params)
                record.update(response_model=getattr(response,'model',None),response_id=getattr(response,'id',None),
                    request_id=getattr(response,'_request_id',None),response_status=getattr(response,'status',None),
                    raw_output_text=getattr(response,'output_text',None),**self._usage_record(response))
                # Full provider response is audit-only, never fed back into search.
                if hasattr(response,'model_dump'):record['raw_response']=response.model_dump(mode='json')
                if getattr(response,'status',None) not in (None,'completed'):raise ValueError('incomplete or refused response')
                decision=validate_decision(json.loads(response.output_text),allowed)
                record.update(outcome='accepted',decision=decision)
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'
                key=os.getenv('OPENAI_API_KEY')
                if key:error=error.replace(key,'[REDACTED]')
                record.update(outcome='rejected_or_api_error',error=error)
                if response is not None:record.update(self._usage_record(response))
            record['elapsed_seconds']=perf_counter()-started
            self._record(record)
            if record['outcome']=='accepted':return {**decision,'decision_source':'gpt','request_sha256':fingerprint}
        previous=set(payload.get('previous_selected_chemical_systems',[]))
        chosen=next((s for s in sorted(allowed) if s not in previous),sorted(allowed)[0])
        return {'selected_chemical_system':chosen,'reasoning':'Deterministic fallback after bounded API/validation failures.',
            'expected_advantage':'No model-supported advantage is claimed.','identified_risks':'GPT decision unavailable; fallback is not a successful GPT decision.',
            'decision_source':'deterministic_fallback','request_sha256':fingerprint}
