"""Canonicalize frozen ASTs without regenerating LLM hypotheses or using data."""
import copy
from .builder import Graph, canonical, render, DORMANT_FUNCTIONS, function_operators

SCHEMA = 'merged-spatial-PD-v1'


def normalize_snapshot(snapshot, case):
    if snapshot.get('ast_normalization') == SCHEMA:
        return copy.deepcopy(snapshot)
    graph = Graph(case['fields'], case['coordinates'], case.get('allow_explicit_time', False))
    mapping = {}
    for old in snapshot['nodes']:
        expr = canonical(graph.language.parse(old['expr']))
        mid = graph.intern(expr)
        if mid is None:
            mapping[old['id']] = None
            continue
        mapping[old['id']] = mid
        node = graph.nodes[int(mid[1:])]
        node.setdefault('source_node_ids', []).append(old['id'])
        node['candidate'] |= bool(old['candidate'])
        node['selectable_root'] = node.get('selectable_root', False) or old.get('selectable_root', old['candidate'])
        node['explicit_high_order'] = node.get('explicit_high_order', False) or old.get('explicit_high_order', False)
        node['candidate_families'] = sorted(set(node['candidate_families']) | set(old.get('candidate_families', [])))
        node['birth_stage'] = old.get('birth_stage', node['birth_stage'])
        node['birth_round'] = min(node.get('birth_round', old.get('birth_round', 0)), old.get('birth_round', 0))
    woken = (set(snapshot.get('woken_dormant_operators', [])) |
             set(snapshot.get('active_dormant_operators', []))) & DORMANT_FUNCTIONS
    for node in graph.nodes:
        expr = graph.expressions[node['id']]
        high_order = len(case['coordinates']) >= 2 and expr.order >= 3
        locked = (function_operators(expr) & DORMANT_FUNCTIONS) - woken
        if locked or (high_order and not node.get('explicit_high_order')):
            node['candidate'] = False
        node['activation_state'] = 'active' if node['candidate'] else 'dormant'
        if node['candidate']:
            graph.candidates[node['id']] = expr
    result = copy.deepcopy(snapshot)
    result.update(nodes=graph.nodes, edges=list(graph.edges.values()), statistics=graph.stats(),
                  woken_dormant_operators=sorted(woken), active_dormant_operators=sorted(woken),
                  ast_normalization=SCHEMA,
                  ast_normalization_audit=dict(source_nodes=len(snapshot['nodes']),
                      normalized_nodes=len(graph.nodes), old_to_new=mapping,
                      expression_changes=sum(old['expr'] != render(canonical(graph.language.parse(old['expr'])))
                                             for old in snapshot['nodes'])))
    return result
