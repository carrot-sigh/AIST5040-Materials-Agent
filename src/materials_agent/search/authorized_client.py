"""Phase3.3R authorized API boundary: durable USD/request reservations.

Does not change planner prompts, outputs, sampling or application retries.
Unknown/in-flight costs retain their full conservative reservation.
"""
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from .journal import Journal, digest, save


class AuthorizationLimit(RuntimeError):
    pass


class BudgetedClient:
    LIMITS={'reliability':20,'oneshot':1,'clean':14}

    def __init__(self, client, path, config, bucket):
        if bucket not in self.LIMITS:raise ValueError('unknown authorization bucket')
        if config.model!='gpt-4.1-mini':raise ValueError('authorized pricing requires pinned configured model')
        self.client=client;self.path=Path(path);self.config=config;self.bucket=bucket
        self.responses=SimpleNamespace(create=self.create)

    def create(self, **params):
        maximum=params.get('max_output_tokens')
        if params.get('model')!=self.config.model or not isinstance(maximum,int) or not 0<maximum<=2600:
            raise AuthorizationLimit('model/output limit differs from authorization')
        # Text-only request: UTF-8 byte count bounds token count conservatively;
        # include JSON schema/instructions plus an additional protocol allowance.
        input_bound=len(json.dumps(params,ensure_ascii=False).encode('utf-8'))+8192
        reserve=(input_bound*.4+maximum*1.6)/1e6
        with Journal(self.path.parent/'api_budget_lock').lock():
            data=json.loads(self.path.read_text()) if self.path.exists() else {
                'limit_usd':1.,'request_limits':self.LIMITS,'requests':[],
                'pricing_source':'https://developers.openai.com/api/docs/models/gpt-4.1-mini',
                'rates_per_million':{'input':.4,'cached_input':.1,'output':1.6},
                'actual_invoice_cost_usd':None}
            records=data['requests']
            if sum(r['bucket']==self.bucket for r in records)>=self.LIMITS[self.bucket]:
                raise AuthorizationLimit('authorized request count exhausted')
            charged=sum(r.get('estimated_cost_usd') if r.get('estimated_cost_usd') is not None else r['reserved_usd'] for r in records)
            if charged+reserve>1.:raise AuthorizationLimit('USD 1 ceiling would be exceeded; unknown costs retain reservations')
            record={'bucket':self.bucket,'request_index':len(records)+1,'request_sha256':digest(params),
                    'model':params['model'],'max_output_tokens':maximum,'input_token_upper_bound':input_bound,
                    'reserved_usd':reserve,'estimated_cost_usd':None,'status':'dispatch_pending_or_unknown'}
            request_path=self.path.parent/'authorized_requests'/f'request-{len(records)+1:02d}.json'
            save(request_path,params)
            record['request_metadata_path']=str(request_path)
            records.append(record);save(self.path,data)
            start=perf_counter()
            try:
                response=self.client.responses.create(**params)
                usage=getattr(response,'usage',None)
                inp=getattr(usage,'input_tokens',None);out=getattr(usage,'output_tokens',None)
                cached=getattr(getattr(usage,'input_tokens_details',None),'cached_tokens',0) or 0
                record.update(status='response_received',response_id=getattr(response,'id',None),response_model=getattr(response,'model',None),
                              input_tokens=inp,output_tokens=out,cached_input_tokens=cached,total_tokens=getattr(usage,'total_tokens',None))
                if inp is not None and out is not None:
                    record['estimated_cost_usd']=((inp-cached)*.4+cached*.1+out*1.6)/1e6
                    if record['estimated_cost_usd']>reserve:
                        record['status']='unexpected_usage_bound_exceeded'
                        raise AuthorizationLimit('provider usage exceeded conservative reservation; stop')
                return response
            except BaseException as exc:
                record['error_type']=type(exc).__name__
                raise
            finally:
                record['elapsed_seconds']=perf_counter()-start
                data['known_estimated_cost_usd']=sum(r['estimated_cost_usd'] or 0 for r in records)
                data['unknown_cost_requests']=sum(r['estimated_cost_usd'] is None for r in records)
                data['committed_upper_bound_usd']=sum(r['estimated_cost_usd'] if r['estimated_cost_usd'] is not None else r['reserved_usd'] for r in records)
                save(self.path,data)
