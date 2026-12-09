"""LLM registers finite mathematical nodes; local queues determine equations."""
from . import core as C, recombine
from .grammar import FUNCTIONS
from .builder import DORMANT_FUNCTIONS


def register_mechanisms(policy, registry, number):
    mapping, temporary, ids, events = {}, {}, [], []
    from .grammar import FUNCTIONS
    wakes = policy.get('wake_dormant_operators', [])
    if not isinstance(wakes, list):
        events.append(dict(rejected='wake_dormant_operators must be a list'));wakes=[]
    normalized=[]
    for operator in wakes:
        canonical = FUNCTIONS.get(operator) if isinstance(operator,str) else None
        if canonical not in DORMANT_FUNCTIONS:
            events.append(dict(rejected='Unknown dormant operator',operator=operator));continue
        if canonical not in normalized: normalized.append(canonical)
    if len(normalized)>2: events.append(dict(rejected='At most two wakes per call',omitted=normalized[2:]))
    ids.extend(registry.wake(normalized[:2],number))
    proposals = policy.get('new_mechanism_nodes',policy.get("new_nodes", []))
    if not isinstance(proposals, list):
        events.append(dict(rejected="new_nodes must be a list", proposal=proposals))
        proposals = []
    for index, item in enumerate(proposals):
        if index >= C.SETTINGS["new_roots_per_call"]:
            events.append(dict(index=index, rejected="declared new-node limit", proposal=item))
            continue
        try:
            mid, novel = registry.propose(item["expr"], number, item, temporary)
            alias = item.get("id", "")
            if isinstance(alias, str):
                mapping[alias] = mid
                temporary[alias] = registry.nodes[mid]["expr"]
            ids.append(mid)
            if novel:
                ids.extend(node_id for node_id in registry.provenance[-1]['added_nodes']
                           if node_id in registry.graph.candidates)
            events.append(dict(index=index, node=mid, novel=novel, proposal=item))
        except (ValueError, TypeError, KeyError, SyntaxError, AttributeError) as error:
            events.append(dict(index=index, rejected=type(error).__name__, reason=str(error), proposal=item))
    return dict(mapping=mapping, ids=list(dict.fromkeys(ids)), events=events,woken_operators=normalized[:2])


def history_candidates(archive, sampled, new_ids, probes):
    queues, info = recombine.queues(archive, sampled, new_ids, probes)
    return queues, info


def next_unseen(queues, archive, eligible=None):
    """Take one eligible proposal per nonempty queue in equal round-robin order."""
    streams = [iter(queue) for queue in queues]
    seen = set()
    while streams:
        remaining = []
        for stream in streams:
            for proposal in stream:
                support = tuple(proposal['support'])
                if support in seen or support in archive.attempted or support in archive.keys:
                    continue
                seen.add(support)
                if eligible is not None and not eligible(proposal):
                    continue
                remaining.append(stream)
                yield proposal
                break
        streams = remaining


