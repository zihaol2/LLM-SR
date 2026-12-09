"""Prior-aware fresh graph generation; no reference/data-fitting access."""
from . import core as C
from .builder import build
from .graph import Registry
from .llm.expander import pack, dispatch
from .llm.client import once
from .deduplicate import deduplicate_graph
from .builder import function_operators, DORMANT_FUNCTIONS


def initialize(case, out, caller=None):
    level=case.get('prior_level',C.SETTINGS['prior_level'])
    if level not in ('D0V1','D1V1','D2V2'): raise ValueError('Unknown prior level')
    path=out/'initial_graph.json'
    identity=dict(fields=case['fields'],coordinates=case['coordinates'],prior_level=level,
        prior_sha256=case.get('prior_sha256'),allow_explicit_time=case.get('allow_explicit_time',False),
        rule_sha256={name:C.sha(C.ROOT/name) for name in ('builder.py','constructors.py','grammar.py',
            'profile_rules.py','multivariable_rules.py','deduplicate.py','graph.py')})
    if path.exists():
        if C.read(path).get('initialization_identity')!=identity:
            raise ValueError('Cached graph belongs to a different declaration/prior')
        return path
    C.dump(out/'initialization_progress.json',dict(stage='offline_rule_construction',prior_level=level))
    _,base=build({},case['fields'],case['coordinates'],case.get('allow_explicit_time',False))
    # Include locked roots in symbolic normalization so they remain in the DAG;
    # restore gating before any numerical sampling or initialization prompt.
    for node in base['nodes']:
        node['candidate']=node.get('selectable_root',node['candidate'])
    base['statistics']['candidate_roots']=sum(n['candidate'] for n in base['nodes'])
    C.dump(out/'initialization_progress.json',dict(stage='symbolic_normalization',raw_nodes=len(base['nodes'])))
    base,aliases=deduplicate_graph(base,case)
    if not all(base['checks'].values()):raise RuntimeError('Graph normalization checks failed')
    language=C.Graph(case['fields'],case['coordinates']).language
    for node in base['nodes']:
        node['selectable_root']=node['candidate']
        if function_operators(language.parse(node['expr'])) & DORMANT_FUNCTIONS:
            node['candidate']=False;node['activation_state']='dormant'
    C.dump(out/'graph_normalization_audit.json',dict(checks=base['checks'],aliases=aliases,reference_access=False))
    registry=Registry(case,snapshot=base)
    audit=dict(prior_level=level,initialization_llm_calls=0,initialization_tokens=0,reference_access=False)
    if C.SETTINGS.get('llm_enabled') and level!='D0V1':
        from .hypothesis import register_mechanisms
        C.dump(out/'initialization_progress.json',dict(stage='initialization_API',prior_level=level))
        raw,record=dispatch(pack(case,initialization=True),out,'initialization',0,caller or once)
        if record['status']!='accepted':
            raise RuntimeError('Prior-aware initialization unavailable; no silent offline fallback')
        audit.update(initialization_llm_calls=record['http_attempts'],initialization_tokens=record.get('usage'),
                     registration=register_mechanisms(raw,registry,0))
    graph=registry.export();graph['initialization_audit']=audit;graph['initialization_identity']=identity
    C.dump(path,graph)
    C.dump(out/'initialization_progress.json',dict(stage='complete',nodes=len(graph['nodes']),
        candidates=sum(n['candidate'] for n in graph['nodes'])))
    return path
