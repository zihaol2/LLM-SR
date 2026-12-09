"""Four proposal queues ranked by Train residual orthogonal projection."""
import copy
import hashlib
import json
import sqlite3
import tempfile
import time
import weakref
import zlib
from collections import deque
import numpy as np
from . import core as C
from .graph import signature
from .probes import MULTIPARAMETER_PROBE_POINTS, parameter_probe_points


def _close_cache(connection, directory):
    try:
        connection.close()
    finally:
        directory.cleanup()


class ProjectionCache:
    """Lossless Train-only scores, scoped to one Archive and fitted parent version."""

    def __init__(self, archive):
        self.context = (id(archive.data_train), archive.field, id(archive.data_train.y[archive.field]))
        directory = tempfile.TemporaryDirectory(prefix='mechgraph_projection_')
        self.connection = sqlite3.connect(directory.name + '/scores.sqlite')
        self.connection.execute('PRAGMA cache_size=-16384')
        self.connection.execute('CREATE TABLE projections (parent TEXT PRIMARY KEY, scores BLOB NOT NULL)')
        self.connection.execute('CREATE TABLE crossovers (parent TEXT PRIMARY KEY, error REAL NOT NULL)')
        self._cleanup = weakref.finalize(self, _close_cache, self.connection, directory)
        self.variants = {}
        self.dropped_terms = {}

    def parent_key(self, model, used, registry):
        terms = {term['id']: term for term in model['terms']}
        # Projection depends on the fitted internal parameters, not outer coefficients.
        body = [(mid, registry.nodes[mid]['expr'],
                 [(name, terms[mid]['params'][name]) for name in registry.nodes[mid]['params']])
                for mid in used]
        return hashlib.sha256(json.dumps(body, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def variant_indices(self, metadata, registry):
        indices = []
        for mid, params in metadata:
            key = (mid, registry.nodes[mid]['expr'], tuple(registry.nodes[mid]['params']), tuple(sorted(params.items())))
            if key not in self.variants:
                self.variants[key] = len(self.variants)
            indices.append(self.variants[key])
        return np.asarray(indices, dtype=np.int64)

    def load(self, parent):
        row = self.connection.execute('SELECT scores FROM projections WHERE parent=?', (parent,)).fetchone()
        if row is None:
            return np.full(len(self.variants), np.nan), False
        scores = np.frombuffer(zlib.decompress(row[0]), dtype=np.float64).copy()
        if len(scores) < len(self.variants):
            scores = np.pad(scores, (0, len(self.variants) - len(scores)), constant_values=np.nan)
        return scores, True

    def save(self, parent, scores):
        self.connection.execute('INSERT OR REPLACE INTO projections VALUES (?, ?)',
                                (parent, zlib.compress(scores.tobytes(), level=1)))


def queues(archive,active_ids,new_ids,probes):
    started=time.perf_counter()
    data=archive.data_train;reg=archive.registry;y=data.y[archive.field]
    context=(id(data),archive.field,id(y))
    cache=getattr(archive,'_projection_cache',None)
    if cache is None or cache.context!=context:
        cache=ProjectionCache(archive);archive._projection_cache=cache
    y=y/max(float(np.linalg.norm(y)),1e-30)
    states=sorted(archive.searchable_states(),key=lambda s:(s['model']['score'],s['id']))
    historical={mid for state in states for mid in signature(state['model'])}
    fresh=sorted((set(active_ids)|set(new_ids)) & reg.graph.candidates.keys())
    needed=set(fresh)|historical
    node_complexity={mid:C.complexity([reg.nodes[mid]],reg) for mid in needed}
    variant_chunks=[];pending_meta=[];pending_vectors=[]
    for mid in fresh:
        for params,vector in probes.variants(data,reg.nodes[mid]):
            pending_meta.append((mid,params));pending_vectors.append(vector)
            if len(pending_vectors)>=256:
                variant_chunks.append((pending_meta,np.asarray(pending_vectors,dtype=np.float64)))
                pending_meta=[];pending_vectors=[]
    if pending_vectors:variant_chunks.append((pending_meta,np.asarray(pending_vectors,dtype=np.float64)))
    variant_count=sum(len(meta) for meta,_ in variant_chunks)
    if not variant_count:
        return [deque() for _ in range(4)],dict(history_mechanisms=len(historical),probe_valid=0)
    indexed_chunks=[(meta,V,cache.variant_indices(meta,reg)) for meta,V in variant_chunks]
    cache_audit=dict(parent_hits=0,parent_misses=0,reused_variants=0,computed_variants=0,
                     crossover_hits=0,crossover_misses=0)
    probe_preparation_seconds=time.perf_counter()-started
    limit=C.SETTINGS['max_terms'];collections=[[],[],[],[]]
    seen=[set() for _ in range(4)]

    def base_matrix(model,used):
        terms={t['id']:t for t in model['terms']};columns=[]
        for mid in used:
            term=terms[mid];names=reg.nodes[mid]['params']
            vector=data.feature(reg.nodes[mid],[term['params'][name] for name in names])
            columns.append(vector/max(float(np.linalg.norm(vector)),1e-30))
        return np.column_stack(columns) if columns else np.empty((len(y),0))

    def extend(state,used,queue,anchor):
        if len(used)>=limit:return
        base_cost=sum(node_complexity[mid] for mid in used)
        parent_key=cache.parent_key(state['model'],used,reg)
        cached_scores,hit=cache.load(parent_key)
        cache_audit['parent_hits' if hit else 'parent_misses']+=1
        B=None;changed=False
        # Each parameter variant competes in this parent's orthogonal residual,
        # not against y globally. The winning parameters warm-start VarPro.
        local=[]
        max_extensions=int(C.SETTINGS.get('parent_extensions_per_queue',10))
        for chunk_meta,V,indices in indexed_chunks:
            scores=cached_scores[indices]
            missing=np.isnan(scores)
            cache_audit['reused_variants']+=int((~missing).sum())
            if np.any(missing):
                if B is None:
                    B=base_matrix(state['model'],used)
                    if used:
                        pinv=np.linalg.pinv(B.T@B,rcond=1e-10);beta=pinv@(B.T@y)
                        residual=y-B@beta
                    else:residual=y;pinv=None
                    error=float(residual@residual)
                vectors=V if np.all(missing) else V[missing]
                if used:
                    cross=vectors@B
                    variance=np.einsum('ij,ij->i',vectors,vectors)-np.einsum('ij,jk,ik->i',cross,pinv,cross)
                else:variance=np.einsum('ij,ij->i',vectors,vectors)
                corr=vectors@residual;computed=np.full(len(vectors),np.inf);valid=variance>1e-12
                computed[valid]=np.maximum(0,error-corr[valid]**2/variance[valid])
                scores[missing]=computed;cached_scores[indices[missing]]=computed
                cache_audit['computed_variants']+=int(missing.sum());changed=True
            if used:
                rank_scores=np.log(np.maximum(scores,C.SETTINGS['probe_rank_floor']))+C.SETTINGS['lambda']*np.fromiter(
                    (base_cost+node_complexity[mid]-1 for mid,_ in chunk_meta),dtype=float,count=len(chunk_meta))
            else:
                rank_scores=np.log(np.maximum(scores,C.SETTINGS['probe_rank_floor']))+C.SETTINGS['lambda']*np.fromiter(
                    (node_complexity[mid] for mid,_ in chunk_meta),dtype=float,count=len(chunk_meta))
            for index in np.argsort(rank_scores):
                if len(local)==max_extensions and rank_scores[index]>local[-1][0]:break
                mid,params=chunk_meta[index];support=tuple(sorted(set(used)|{mid}))
                if mid in used or not np.isfinite(scores[index]):continue
                if support in archive.attempted or support in archive.keys or support in seen[queue]:continue
                if any(row[1]==support for row in local):continue
                support_complexity=node_complexity[mid] if not used else base_cost+node_complexity[mid]-1
                rank_score=float(rank_scores[index])
                local.append((rank_score,support,scores[index],mid,params,support_complexity))
                local.sort(key=lambda row:(row[0],row[1]))
                if len(local)>max_extensions:local.pop()
        if changed:cache.save(parent_key,cached_scores)
        for rank_score,support,probe_error,mid,params,support_complexity in local:
            if support in archive.attempted or support in archive.keys or support in seen[queue]:continue
            initial=copy.deepcopy(state['model'])
            initial['terms']=[t for t in initial['terms'] if t['id'] in used]
            initial['terms'].append(dict(id=mid,expr=reg.nodes[mid]['expr'],params=params,coefficient=0.0))
            proposal=dict(parent=state['id'],support=support,origin=['pair','grow','exchange','crossover'][queue],
                history_anchor=anchor,probe_relative_MSE=float(probe_error),rank_score=rank_score,
                support_complexity=support_complexity,probe_params={mid:params},initial=initial)
            collections[queue].append((rank_score,proposal));seen[queue].add(support)

    anchors=set()
    for state in states:
        used=signature(state['model'])
        try:
            for mid in used:
                if mid not in anchors:
                    extend(state,(mid,),0,mid);anchors.add(mid)
            extend(state,used,1,state['id'])
            if used:
                parent_key=cache.parent_key(state['model'],used,reg)
                if parent_key not in cache.dropped_terms:
                    B=base_matrix(state['model'],used)
                    beta=np.linalg.lstsq(B,y,rcond=1e-9)[0]
                    cache.dropped_terms[parent_key]=used[int(np.argmin(np.abs(beta)))]
                drop=cache.dropped_terms[parent_key]
                extend(state,tuple(mid for mid in used if mid!=drop),2,state['id'])
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):continue
    for recipient in archive.view():
        for donor in states:
            terms={t['id']:t for t in donor['model']['terms']}
            terms.update({t['id']:t for t in recipient['model']['terms']})
            support=tuple(sorted(terms))
            if not support or len(support)>limit or support in seen[3] or support in archive.keys or support in archive.attempted:continue
            try:
                initial=dict(terms=list(terms.values()))
                parent_key=cache.parent_key(initial,support,reg)
                saved=cache.connection.execute('SELECT error FROM crossovers WHERE parent=?',(parent_key,)).fetchone()
                if saved is None:
                    B=base_matrix(initial,support)
                    residual=y-B@np.linalg.lstsq(B,y,rcond=1e-9)[0]
                    error=float(residual@residual)
                    cache.connection.execute('INSERT INTO crossovers VALUES (?, ?)',(parent_key,error))
                    cache_audit['crossover_misses']+=1
                else:
                    error=saved[0];cache_audit['crossover_hits']+=1
                support_complexity=sum(node_complexity[mid] for mid in support)-1
                rank_score=float(np.log(max(error,C.SETTINGS['probe_rank_floor']))+C.SETTINGS['lambda']*support_complexity)
                collections[3].append((rank_score,dict(parent=recipient['id'],donor_state=donor['id'],support=support,
                    origin='crossover',history_anchor=donor['id'],probe_relative_MSE=error,rank_score=rank_score,
                    support_complexity=support_complexity,initial=initial)))
                seen[3].add(support)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):continue
    cache.connection.commit()
    return [deque(p for _,p in sorted(rows,key=lambda row:(row[0],row[1]['support']))) for rows in collections],dict(
        history_mechanisms=len(historical),history_states=len(states),fresh_mechanisms=len(fresh),
        probe_valid=variant_count,probe_chunk_size=256,support_complexity_evaluations=len(node_complexity),
        projection_cache=cache_audit,probe_preparation_seconds=probe_preparation_seconds,
        queue_seconds=time.perf_counter()-started,cache_storage='lossless_compressed_temporary_sqlite',
        parameter_values=C.SETTINGS['probe_parameter_values'],
        multiparameter_probe_values_3d=MULTIPARAMETER_PROBE_POINTS,
        multiparameter_probe_values_2d=parameter_probe_points(2),
        parameter_ranking='Best multiscale parameter variant by parent-specific orthogonal residual improvement; frozen parent parameters',
        queue_ranking='log(max(probe_relative_MSE, 1e-30)) + lambda * support_complexity; within-queue order',
        queue_schedule=C.SETTINGS['queue_schedule'],
        probe_cache_dtype=C.SETTINGS['probe_cache_dtype'],probe_cache_bytes=C.SETTINGS['probe_cache_bytes'],
        parent_extensions_per_queue=int(C.SETTINGS.get('parent_extensions_per_queue',10)),
        queue_sizes={name:len(rows) for name,rows in zip(['pair','grow','exchange','crossover'],collections)})
