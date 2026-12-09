"""Fixed-round mathematical search with isolated graph/role API channels."""
import copy
import hashlib
import json
import time
from . import core as C, bootstrap, hypothesis, feedback, proposal_selection
from .llm.client import once
from .llm.expander import pack, dispatch
from .graph import Registry, signature
from .memory import Archive
from .probes import Probes
from .refinement import FullRefiner
from .frontier import update
from .final_selection import refine_and_select
from .numerics import fit, make_data, final_equation, statistics as numerical_statistics
from .llm.decoder import build_prompt, validate_response


def public(row):
    return {k:v for k,v in row.items() if k not in ('model','initial')}


def skeleton_hash(archives):
    shapes={}
    for field,archive in archives.items():
        shapes[field]=[sorted(archive.registry.analyzer.family(
            archive.registry.info(term['id']).value,archive.registry.info(term['id']).guards)['body_key']
            for term in state['model']['terms']) for state in sorted(archive.view(),key=lambda s:(s['model']['score'],s['id']))[:2]]
    return hashlib.sha256(json.dumps(shapes,sort_keys=True).encode()).hexdigest()


def run(case,out,data_train=None,data_val=None):
    if any(key.startswith('test_') for key in case):
        raise ValueError('Sealed Test paths/hashes must stay outside search')
    if C.SETTINGS.get('early_stop_enabled'): raise ValueError('Numerical early stopping is disabled')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'final_result.json').exists():return C.read(out/'final_result.json')
    if not case.get('graph_path'):
        from .initialization import initialize
        case=dict(case,graph_path=str(initialize(case,out,caller=once)))
    train=data_train or make_data(case,split_name='train');val=data_val or make_data(case,split_name='val')
    if train is val:raise ValueError('Independent Train and Val objects required')
    cp=C.read(out/'checkpoint.json') if (out/'checkpoint.json').exists() else None
    if cp and cp.get('schema')!='final-md-v2':raise ValueError('Old protocol checkpoint is read-only; use a fresh run folder')
    registry=Registry(case,cp['graph'] if cp else None)
    if not cp:C.dump(out/'runtime_initial_graph.json',registry.export())
    archives={field:Archive(train,field,registry,val) for field in case['fields']}
    probes=Probes()
    groups=[]
    history=[];role_trace=[];started=time.time()
    if cp:
        history=cp['history'];role_trace=cp['role_trace'];started=cp['started_unix'];groups=cp['groups']
        for field,archive in archives.items():archive.restore(cp['archives'][field])
        for key,value in cp['counters'].items():setattr(train,key,value)
    else:
        audits={}
        for field,archive in archives.items():
            root=fit(train,field,[],registry,data_val=val)
            root_id=archive.add(root,None,dict(operation='root'),0)
            models,audit=bootstrap.scan(train,field,registry,C.SETTINGS,val)
            chosen={tuple(support) for support in audit.get('selected_supports',[])};selected=[]
            for model in models:
                sid=archive.add(model,root_id,dict(operation='stlsq_bootstrap'),0)
                archive.attempted.add(signature(model))
                if signature(model) in chosen:selected.append(sid)
            archive.active_ids=list(dict.fromkeys(selected))[:C.SETTINGS['bootstrap_frontier_limit']] or [root_id]
            audit['frontier_state_ids']=archive.active_ids;audits[field]=audit
        C.dump(out/'bootstrap.json',dict(audits=audits,llm_calls=0,tokens=0,early_stop_enabled=False))
    phase={}
    def progress(stage,number,field=None):
        phase.update(stage=stage,round=number,field=field)
        C.dump(out/'progress.json',dict(**phase,fit_calls=train.fit_calls,completed_rounds=len(history),
            updated_unix=time.time(),working_set_sizes={f:len(a.active_ids) for f,a in archives.items()}))
    def save():
        C.dump(out/'checkpoint.json',dict(schema='final-md-v2',graph=registry.export(),history=history,
            role_trace=role_trace,started_unix=started,groups=groups,
            counters={key:getattr(train,key) for key in ('fit_calls','fit_nfev','feature_calls')},
            archives={f:a.export() for f,a in archives.items()}))
    if not cp:save()
    for number in range(len(history)+1,C.SETTINGS['rounds']+1):
        progress('graph_expansion',number)
        if C.SETTINGS.get('llm_enabled'):
            raw,record=dispatch(pack(case,archives,registry),out,'search',number,once)
        else:
            raw,record={},dict(status='disabled',http_attempts=0)
        print(case['id'],'SEARCH API',number,'HTTP',record.get('http_status'),record['status'],flush=True)
        registration=hypothesis.register_mechanisms(raw if record['status']=='accepted' else {},registry,number)
        event=dict(round=number,API_status=record['status'],registration=registration,fields={})
        for field,archive in archives.items():
            progress('mathematical_recombination',number,field)
            previous=list(archive.active_ids);current=[];rows=[];linear_fits=0;nonlinear_fits=0;skipped=0;cached=0
            def evaluate(proposal):
                nonlocal linear_fits,nonlinear_fits,skipped,cached
                support=tuple(sorted(proposal['support']))
                if support in archive.keys:
                    cached+=1;sid=archive.keys[support];model=archive.states[sid]['model'];current.append(sid)
                    return dict(**proposal,valid=True,state=sid,model=copy.deepcopy(model),score=model['score'],status='cached_support')
                if support in archive.attempted:
                    cached+=1
                    return dict(**proposal,valid=False,state=None,model=None,score=None,status='previous_failed_support')
                nonlinear=any(registry.nodes[mid]['params'] for mid in proposal['support'])
                if nonlinear and nonlinear_fits>=C.SETTINGS['nonlinear_fits_per_field_round']:
                    skipped+=1
                    return dict(**proposal,valid=False,state=None,model=None,score=None,status='budget_not_attempted')
                if not nonlinear and linear_fits>=C.SETTINGS['linear_fits_per_field_round']:
                    skipped+=1
                    return dict(**proposal,valid=False,state=None,model=None,score=None,status='budget_not_attempted')
                if nonlinear:nonlinear_fits+=1
                else:linear_fits+=1
                model,row=feedback.evaluate(archive,proposal)
                row.update(model=model,state=archive.record(model,proposal,number))
                if row['state'] is not None:current.append(row['state'])
                rows.append(public(row))
                if len(rows)%25==0:progress('fitting',number,field)
                return row
            active_ids=set(registry.graph.candidates)
            queues,probe_audit=hypothesis.history_candidates(archive,active_ids,registration['ids'],probes)
            selected,selection_audit=proposal_selection.select(queues,archive,
                C.SETTINGS['linear_fits_per_field_round'],C.SETTINGS['nonlinear_fits_per_field_round'])
            probe_audit['global_selection']=selection_audit
            skipped=selection_audit['budget_not_selected']
            for proposal in selected:
                if (linear_fits>=C.SETTINGS['linear_fits_per_field_round'] and
                        nonlinear_fits>=C.SETTINGS['nonlinear_fits_per_field_round']):
                    break
                proposal['kind']='history_'+proposal['origin'];evaluate(proposal)
                if (linear_fits>=C.SETTINGS['linear_fits_per_field_round'] and
                        nonlinear_fits>=C.SETTINGS['nonlinear_fits_per_field_round']):
                    break
            update(archive,previous,current,C.SETTINGS['frontier_limit'])
            progress('backward_reduction',number,field)
            reduction_rows=[]
            def evaluate_reduction(proposal):
                model,row=feedback.evaluate(archive,proposal)
                row.update(model=model,state=archive.record(model,proposal,number))
                if row['state'] is not None:current.append(row['state'])
                reduction_rows.append(public(row))
                return row
            refiner=FullRefiner(archive,number,evaluate_reduction,
                budget=C.SETTINGS['reduce_fits_per_field_round'])
            reduction_audit=refiner.run()
            frontier=update(archive,previous,current,C.SETTINGS['frontier_limit'])
            event['fields'][field]=dict(nonlinear_fits=nonlinear_fits,linear_fits=linear_fits,
                budget_not_attempted=skipped,cached_supports=cached,probe=probe_audit,frontier=frontier,
                trials=rows,reduce=dict(fits=refiner.fits,budget=refiner.budget,
                    exhausted=reduction_audit['exhausted'],trials=reduction_rows))
        progress('role_decoding',number)
        digest=skeleton_hash(archives);previous_role=role_trace[-1] if role_trace else None
        if not (C.SETTINGS.get('llm_enabled') and C.SETTINGS.get('decode_roles', True)):
            role=dict(round=number,skeleton_hash=digest,API_calls=0,status='disabled',decoded=None)
        elif previous_role and previous_role['skeleton_hash']==digest:
            role=dict(round=number,skeleton_hash=digest,reused_from=previous_role.get('reused_from',previous_role['round']),
                API_calls=0,status='unchanged',decoded=previous_role.get('decoded'))
        else:
            equations={f:[dict(terms=s['model']['terms'],val_mse=s['model']['val_mse'],complexity=s['model']['complexity'])
                for s in sorted(a.view(),key=lambda s:s['model']['score'])[:2]] for f,a in archives.items()}
            decoded,role_record=dispatch(build_prompt(case,equations,case.get('prior_level',C.SETTINGS['prior_level'])),
                out,'role',number,once)
            try:
                if role_record['status']!='accepted':raise ValueError('Role API unavailable')
                validate_response(decoded);status='accepted'
            except ValueError:decoded=None;status='unavailable_or_invalid'
            role=dict(round=number,skeleton_hash=digest,API_calls=role_record['http_attempts'],status=status,decoded=decoded)
            print(case['id'],'ROLE API',number,'HTTP',role_record.get('http_status'),role_record['status'],
                'decoded',status,flush=True)
        # Role text exists only in this ledger/checkpoint, never in pack or Registry.
        role_trace.append(role);C.dump(out/'role_trace'/f'{number:02d}.json',role)
        history.append(event);C.dump(out/'rounds'/f'{number:02d}.json',event);save()
        print(case['id'],'ROUND COMPLETE',number,{f:len(a.active_ids) for f,a in archives.items()},flush=True)
    progress('terminal_top5_train_refits',len(history))
    selection_path=out/'final_selection.json'
    if selection_path.exists():selected=C.read(selection_path)
    else:
        selected={f:refine_and_select(a,C.SETTINGS['rounds']+1) for f,a in archives.items()}
        C.dump(selection_path,selected);save()
    final_equation_candidates={f:[dict(terms=d['model']['terms'],val_mse=d['model']['val_mse'],
        complexity=d['model']['complexity'])] for f,d in selected.items()}
    progress('final_role_decoding',len(history)+1)
    if C.SETTINGS.get('llm_enabled') and C.SETTINGS.get('decode_roles', True):
        final_prompt=build_prompt(case,final_equation_candidates,case.get('prior_level',C.SETTINGS['prior_level']))
        final_decoded,final_role_record=dispatch(final_prompt,out,'role_final',len(history)+1,once)
    else:
        final_decoded,final_role_record=None,dict(status='disabled',http_attempts=0)
    print(case['id'],'FINAL ROLE API','HTTP',final_role_record.get('http_status'),final_role_record['status'],flush=True)
    try:
        if final_role_record['status']!='accepted':raise ValueError('Final role API unavailable')
        validate_response(final_decoded);final_role_status='accepted'
    except ValueError:
        final_decoded=None;final_role_status=('disabled' if final_role_record['status']=='disabled' else 'unavailable_or_invalid')
    final_skeleton={f:sorted(term['expr'] for term in d['model']['terms']) for f,d in selected.items()}
    final_role_hash=hashlib.sha256(json.dumps(final_skeleton,sort_keys=True).encode()).hexdigest()
    final_role=dict(round=len(history)+1,stage='after_final_selection',skeleton_hash=final_role_hash,
        API_calls=final_role_record['http_attempts'],
        status=final_role_status,decoded=final_decoded,selected_states={f:d['state'] for f,d in selected.items()},
        selected_model_versions={f:d['model_version'] for f,d in selected.items()})
    C.dump(out/'final_role.json',final_role)
    records=[C.read(p) for p in sorted((out/'llm').glob('*/api/*_record.json'))]
    calls=lambda stage:sum(r['http_attempts'] for p in (out/'llm'/stage/'api').glob('*_record.json') for r in [C.read(p)])
    equations={f:final_equation(train,f,d['model']) for f,d in selected.items()}
    result=dict(method=C.SETTINGS['method_name'],anonymous_id=case['id'],completed_rounds=len(history),
        equations=equations,frozen_models={f:d['model'] for f,d in selected.items()},
        selected_states={f:d['state'] for f,d in selected.items()},final_selection_rule='Top-5 Train high-budget VarPro; frozen Val score minimum',
        final_API_calls=0,final_role_API_calls=calls('role_final'),bootstrap_API_calls=0,initialization_API_calls=calls('initialization'),
        search_API_calls=calls('search'),role_API_calls=calls('role')+calls('role_final'),total_API_calls=sum(r['http_attempts'] for r in records),
        final_role=final_role,
        terminal_fit_calls=sum(len(d['trials']) for d in selected.values()),fit_calls=train.fit_calls,loss_evaluations=train.fit_nfev,
        final_working_ids={f:list(a.active_ids) for f,a in archives.items()},
        early_stop_enabled=False,bootstrap_frontier_limit=C.SETTINGS['bootstrap_frontier_limit'],
        reference_access=False,numerical_backend_stats=numerical_statistics(train),seconds=time.time()-started)
    C.dump(out/'final_graph.json',registry.export());C.dump(out/'final_result.json',result)
    progress('complete',len(history));return result


class SearchResult:
    """Frozen selected coefficients, equations and numerical diagnostics.

    Expressions retain all selected terms and their stored floating-point
    coefficients. No symbolic simplification or coefficient pruning is applied.
    """

    def __init__(self, record):
        self._record = copy.deepcopy(record)

    @property
    def models(self):
        return copy.deepcopy(self._record["frozen_models"])

    @property
    def equations(self):
        import re
        equations = {}
        for field, model in self._record["frozen_models"].items():
            terms = []
            for term in model["terms"]:
                expression = re.sub(r"\b[A-Za-z_]\w*\b",
                    lambda match: "("+repr(term["params"][match[0]])+")"
                        if match[0] in term["params"] else match[0], term["expr"])
                terms.append("("+repr(term["coefficient"])+")*("+expression+")")
            equations[field] = " + ".join(terms) or "0"
        return equations

    @property
    def diagnostics(self):
        return copy.deepcopy({key: value for key, value in self._record.items()
                              if key not in ("frozen_models", "equations")})

    def to_dict(self):
        return copy.deepcopy(self._record)


class MechGraphSearcher:
    """Generic observed-data entry point for the complete inner search loop.

    Only independent Train and Val trajectories enter discovery. This API
    accepts no reference equation or test trajectory. Runtime files live in
    a temporary directory unless an empty output directory is supplied.
    """

    def __init__(self, config=None):
        from .config import SearchConfig
        self.config = config if config is not None else SearchConfig()
        if not isinstance(self.config, SearchConfig):
            raise TypeError("config must be a SearchConfig")
        self.result_ = None

    def fit(self, train, val, *, domain_background="", output_dir=None):
        from pathlib import Path
        import tempfile
        from .data import validate_pair
        from .config import configured
        from .llm.client import credentials

        validate_pair(train, val)
        if not isinstance(domain_background, str):
            raise TypeError("domain_background must be a string")
        if output_dir is not None:
            output_dir = Path(output_dir).expanduser().resolve()
            if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
                raise FileExistsError("Choose an empty output directory for a new search")
        with tempfile.TemporaryDirectory(prefix="mechgraph_") as temporary:
            work = Path(temporary)
            with configured(self.config, work/"feature_cache"):
                if output_dir is not None and output_dir.exists() and any(output_dir.iterdir()):
                    raise FileExistsError("Choose an empty output directory for a new search")
                if self.config.use_llm:
                    credentials()  # Fail before any search if live configuration is missing.
                train._save(work/"train.npz")
                val._save(work/"val.npz")
                prior = domain_background.strip() or "None (fully anonymous system)."
                case = dict(id="anonymous", fields=list(train.fields), coordinates=list(train.coordinates),
                    train_npz=str(work/"train.npz"), val_npz=str(work/"val.npz"),
                    noise_sigma=self.config.noise_sigma, allow_explicit_time=self.config.allow_explicit_time,
                    prior=prior, prior_level="D1V1" if domain_background.strip() else "D0V1",
                    prior_sha256=hashlib.sha256(prior.encode("utf-8")).hexdigest())
                result = run(case, output_dir if output_dir is not None else work/"run")
                self.result_ = SearchResult(result)
        return self.result_
