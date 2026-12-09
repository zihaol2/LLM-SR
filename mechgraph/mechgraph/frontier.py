"""Validation Pareto priority followed by score fill to the finite capacity."""
import math


def representatives(states,limit=10):
    unique={s['id']:s for s in states}
    values=[s for s in unique.values() if math.isfinite(s['model']['score']) and s['model']['val_mse']>=0]
    values.sort(key=lambda s:(s['model']['complexity'],s['model']['val_mse'],s['id']))
    front=[];error=float('inf')
    for state in values:
        if state['model']['val_mse']<error:
            front.append(state);error=state['model']['val_mse']
    ranking=lambda s:(s['model']['score'],s['model']['complexity'],s['id'])
    chosen=sorted(front,key=ranking)[:limit];selected={s['id'] for s in chosen}
    fillers=sorted((s for s in values if s['id'] not in selected),key=ranking)
    chosen.extend(fillers[:max(0,limit-len(chosen))])
    return sorted(chosen,key=ranking),dict(input_count=len(values),pareto_count=len(front),
        frontier_count=len(chosen),score_fill_count=max(0,len(chosen)-min(limit,len(front))),
        pareto_overflow_rule='Validation score within Pareto set')


def update(archive,previous_ids,current_ids,limit=10):
    pool=list(dict.fromkeys([*previous_ids,*current_ids]))
    chosen,audit=representatives([archive.states[sid] for sid in pool if sid is not None
        and len(archive.states[sid]['model']['terms'])<=8],limit)
    archive.active_ids=[s['id'] for s in chosen]
    return dict(**audit,input_ids=pool,selected_ids=archive.active_ids)
