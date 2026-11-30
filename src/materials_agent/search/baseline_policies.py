"""Phase3.2 policies. Feedback is CHGNet-only; no hidden-oracle inputs."""
import json
import random
import numpy as np
from pymatgen.core import Element
from .journal import save, digest


def system_features(system):
    """Fixed vector: intercept, B/C/N/Ti/V fractions, mean Z/100, mean X/4.

    Fractions are equal element fractions (system descriptors, not compositions).
    Scales are fixed physical constants; no outcome-fitted normalization.
    """
    elements=system.split('-')
    return np.array([1.,*[float(e in elements)/len(elements) for e in ['B','C','N','Ti','V']],
                     sum(Element(e).Z for e in elements)/len(elements)/100.,
                     sum(Element(e).X for e in elements)/len(elements)/4.])


class RandomSystem:
    def __init__(self,seed=46):self.seed=seed
    def select_system(self,payload):
        # Counter-based replay: only pool, seed and round index affect action.
        rng=random.Random(self.seed)
        for _ in range(len(payload['previous_selected_chemical_systems'])+1):
            action=rng.choice(sorted(payload['allowed_action_pool']))
        return {'selected_chemical_system':action,'decision_source':'random_system'}


class LinUCB:
    def __init__(self,alpha=1.,seed=46):
        if not np.isfinite(alpha) or alpha<0:raise ValueError('invalid exploration coefficient')
        self.alpha=alpha;self.seed=seed
    def select_system(self,payload):
        if payload['source_backend']!='chgnet':raise ValueError('CHGNet rewards only')
        actions=sorted(payload['allowed_action_pool']);n=len(system_features(actions[0]))
        a=np.eye(n);b=np.zeros(n)
        for row in payload.get('round_summaries',[]):
            if row['chemical_system'] not in actions:raise ValueError('unknown historical action')
            reward=float(row['mean_reward'])
            if not np.isfinite(reward) or not 0<=reward<=1:raise ValueError('invalid reward')
            x=system_features(row['chemical_system']);a+=np.outer(x,x);b+=reward*x
        inv=np.linalg.inv(a);theta=inv@b
        scores={s:float(system_features(s)@theta+self.alpha*np.sqrt(system_features(s)@inv@system_features(s))) for s in actions}
        tied=[s for s in actions if np.isclose(scores[s],max(scores.values()),rtol=0,atol=1e-12)]
        chosen=random.Random(self.seed+len(payload.get('round_summaries',[]))).choice(tied)
        return {'selected_chemical_system':chosen,'decision_source':'linucb','scores':scores,'alpha':self.alpha}


class MatterGenDirect:
    def select_system(self,payload):
        return {'selected_chemical_system':sorted(payload['allowed_action_pool'])[0],
                'decision_source':'mattergen_direct','system_is_routing_placeholder':True}


class GPTOneShot:
    """One complete sequence, durably persisted before any physical feedback."""
    def __init__(self,client,config,path,rounds=4):
        self.client=client;self.config=config;self.path=path;self.rounds=rounds
    def select_system(self,payload):
        index=len(payload['previous_selected_chemical_systems']);pool=payload['allowed_action_pool']
        identity=digest({'pool':pool,'rounds':self.rounds,'config':self.config.public_dict()})
        if self.path.exists():record=json.loads(self.path.read_text())
        else:
            if index or payload.get('feedback_history'):raise ValueError('One-Shot must precede feedback')
            schema={'type':'object','properties':{'chemical_system_sequence':{'type':'array','minItems':self.rounds,'maxItems':self.rounds,'items':{'type':'string','enum':pool}}},'required':['chemical_system_sequence'],'additionalProperties':False}
            response=self.client.responses.create(model=self.config.model,temperature=self.config.temperature,max_output_tokens=self.config.max_output_tokens,
                instructions='Plan the entire chemical-system sequence before receiving physical feedback. Repeated systems are allowed.',
                input=json.dumps({'objective':payload['objective'],'allowed_action_pool':pool,'rounds':self.rounds},sort_keys=True),
                text={'format':{'type':'json_schema','name':'one_shot_sequence','strict':True,'schema':schema}})
            if getattr(response,'status','completed')!='completed':raise ValueError('incomplete One-Shot response')
            parsed=json.loads(response.output_text);sequence=parsed.get('chemical_system_sequence')
            if set(parsed)!={'chemical_system_sequence'} or not isinstance(sequence,list) or len(sequence)!=self.rounds or any(s not in pool for s in sequence):raise ValueError('invalid One-Shot sequence')
            record={'identity':identity,'sequence':sequence,'raw_response':response.model_dump(mode='json') if hasattr(response,'model_dump') else response.output_text}
            save(self.path,record)
        if record['identity']!=identity:raise ValueError('One-Shot configuration changed')
        return {'selected_chemical_system':record['sequence'][index],'decision_source':'gpt_one_shot'}
