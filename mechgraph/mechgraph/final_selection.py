"""Top-five Train refits followed by frozen Val score selection. No API."""
import copy
from . import core as C
from .numerics import fit
from .memory import fit_version


def refine_and_select(archive, number):
    candidates=sorted(archive.view(),key=lambda s:(s['model']['score'],s['id']))[:C.SETTINGS['final_refit_candidates']]
    trials=[]
    for state in candidates:
        initial=copy.deepcopy(state['model']);initial['_final_refit']=True
        model=fit(archive.data_train,archive.field,
            [archive.registry.nodes[t['id']] for t in initial['terms']],archive.registry,
            initial=initial,full=True,data_val=archive.data_val)
        if model is not None:
            model['terminal_refit']=True
            archive.add(model,state['id'],dict(operation='terminal_high_budget_refit'),number)
        trials.append(dict(state=state['id'],valid=model is not None,model=model))
    valid=[row for row in trials if row['valid']]
    if not valid: raise RuntimeError('All final Train refits invalid on Val')
    chosen=min(valid,key=lambda row:(row['model']['score'],row['state']))
    return dict(state=chosen['state'],model_version=fit_version(chosen['model']),model=chosen['model'],
                rule='Top-5 high-budget Train VarPro, frozen Val score minimum',trials=trials)
