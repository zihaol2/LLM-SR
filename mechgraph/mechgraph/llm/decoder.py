"""Isolated, stateless reverse interpretation. No discovery state or mutation."""
import json

ROLE_SCHEMA={
 'canonical_parents_top3':[{'rank':rank,'parent_name':'','discipline':'','confidence':0.0,'why_match':''} for rank in (1,2,3)],
 'variant_deviation':'','variable_roles':{},'term_roles':[],
 'plausibility_check':{'is_physically_plausible':None,'parsimony_assessment':'','suspected_spurious_terms':[]}}


def build_prompt(case,equation,prior_level='D1V1'):
    instructions=('Infer Top-3 canonical parent equations in ranked order, then variant deviations, '
        'variable/term physical roles and a plausibility/parsimony check. Under D0 retain distinct '
        'cross-disciplinary analogies when ambiguous. Under D1/D2 condition on the supplied domain. '
        'Do not modify the equations. Return compact JSON only; one sentence per explanation.\n')
    packet=dict(task='reverse_role_decode',prior_level=prior_level,
        domain=case.get('prior','None (fully anonymous)'),
        fields=case['fields'],coordinates=case['coordinates'],top_candidates=equation,output_schema=ROLE_SCHEMA)
    return instructions+json.dumps(packet,ensure_ascii=False,separators=(',',':'))


def validate_response(value):
    if not isinstance(value,dict):raise ValueError('Expected role object')
    parents=value.get('canonical_parents_top3')
    if not isinstance(parents,list) or len(parents)!=3:raise ValueError('Exactly three canonical parents required')
    for rank,row in enumerate(parents,1):
        if not isinstance(row,dict) or row.get('rank')!=rank:raise ValueError('Ranks must be 1,2,3')
        for names in (('parent_name','name'),('why_match','why')):
            text=row.get(names[0],row.get(names[1]))
            if not isinstance(text,str):raise ValueError('Parent name and explanation required')
        confidence=row.get('confidence')
        if type(confidence) not in (int,float) or not 0<=confidence<=1:raise ValueError('Invalid confidence')
    if not isinstance(value.get('variant_deviation'),str):raise ValueError('Variant deviation required')
    if not isinstance(value.get('variable_roles'),dict):raise ValueError('Variable roles required')
    if not isinstance(value.get('term_roles'),list):raise ValueError('Term roles required')
    if not isinstance(value.get('plausibility_check',value.get('plausibility')),dict):raise ValueError('Plausibility check required')
    return value
