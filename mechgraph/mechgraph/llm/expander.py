"""Compact mathematical expansion prompts. Role traces are never inputs."""
import hashlib
import json
import numpy as np
from .. import core as C
from ..builder import ACTIVE_FUNCTIONS, DORMANT_FUNCTIONS
from ..compression import tokens
from ..fitting import prediction

SEARCH_INSTRUCTIONS = '''You assist symbolic PDE/ODE discovery. Propose missing mechanism terms,
not a final equation or a physical story. Return only compact JSON. At most four
new_mechanism_nodes and two wake_dormant_operators. Use declared anonymous fields,
coordinates, constants, parameters a,b,k,p0,p1,... and PD(expr, spatial_multi_index)
with total spatial order <=4. Powers and Add/Subtract/Multiply/Divide are legal.
Explicit RHS t is forbidden unless allow_explicit_time=true. Locked functions
require explicit awakening in this same response. For spatial dimension >=2,
third- and fourth-order derivative roots are dormant by default. Submit each
specific required high-order expression in new_mechanism_nodes to activate only
that root; high-order derivatives have no category-wide wake switch.
Suggest structural gaps using
the numerical residual. Do not rename variables or request experiments.
Schema: {"wake_dormant_operators":[],"new_mechanism_nodes":[{"expr":"...","math_rationale":"..."}]}.
'''


def pack(case, archives=None, registry=None, initialization=False):
    level = case.get('prior_level', C.SETTINGS['prior_level'])
    packet = dict(task='initialize_mechanisms' if initialization else 'expand_mechanisms',
        task_type='PDE' if case['coordinates'] else 'ODE', fields=case['fields'],
        coordinates=case['coordinates'], prior_level=level,
        domain_context=case.get('prior', 'None (fully anonymous system).'),
        allow_explicit_time=case.get('allow_explicit_time', False),
        active_functions=sorted(ACTIVE_FUNCTIONS),
        dormant_operators=sorted(DORMANT_FUNCTIONS-set(registry.woken_dormant if registry else [])))
    if archives is not None:
        packet['frontier'] = {}
        for field, archive in archives.items():
            rows=[]
            for state in sorted(archive.view(),key=lambda s:s['model']['score'])[:2]:
                model=state['model']; residual=archive.data.y[field]-prediction(archive.data,model)
                rows.append(dict(terms=model['terms'],val_mse=model['val_mse'],score=model['score'],
                    val_nrmse=float(np.sqrt(model['val_mse']/archive.data_val.scale[field])),
                    complexity=model['complexity'],train_residual=dict(
                        relative_l2=float(np.linalg.norm(residual)/max(np.linalg.norm(archive.data.y[field]),1e-30)),
                        mean=float(np.mean(residual)),std=float(np.std(residual)),
                        quantiles=np.quantile(residual,[.05,.5,.95]).tolist())))
            packet['frontier'][field]=rows
    return SEARCH_INSTRUCTIONS+json.dumps(packet,ensure_ascii=False,separators=(',',':'))


def dispatch(prompt, out, stage, number, caller):
    """Separate stateless API ledgers for init/search/role; no retries."""
    folder=out/'llm'/stage
    count=tokens(prompt)
    audit=dict(sent_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        compressed_tokens=count,max_input_tokens=C.SETTINGS['max_input_tokens'])
    if count > audit['max_input_tokens']: raise ValueError('Compact prompt exceeds input token budget')
    C.dump(folder/'inputs'/f'{number:02d}_graph.json',dict(compression_audit=audit))
    return caller(prompt,folder/'api',number)

