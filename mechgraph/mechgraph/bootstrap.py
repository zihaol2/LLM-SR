"""Parameter-free, complexity-prioritized STRidge cold start.

The bootstrap is a proposal stage, not a stopping rule.  It scans only
parameter-free graph nodes with STLSQ and keeps a small set of models with
different support sizes so later rounds retain room for parameterized and
mixed mechanisms.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from . import core as C


def _ridge(X, y, alpha):
    gram = X.T @ X
    gram.flat[::len(gram) + 1] += float(alpha)
    return np.linalg.solve(gram, X.T @ y)


def _stlsq(X, y, threshold, iterations, alpha):
    """Return coefficients in the original feature scale."""
    scale = np.linalg.norm(X, axis=0)
    usable = scale > 1e-14
    if not np.any(usable):
        return np.zeros(X.shape[1]), usable
    Xn = np.zeros_like(X, dtype=float)
    Xn[:, usable] = X[:, usable] / scale[usable]
    active = np.ones(int(usable.sum()), dtype=bool)
    active_indices = np.flatnonzero(usable)
    coef_n = np.zeros(X.shape[1], dtype=float)
    coef_n[usable] = _ridge(Xn[:, usable], y, alpha)
    for _ in range(max(1, int(iterations))):
        keep = (np.abs(coef_n[active_indices]) >= threshold) & active
        if not np.any(keep):
            coef_n[:] = 0.0
            active[:] = False
            break
        active = keep
        coef_n[active_indices[~active]] = 0.0
        coef_n[active_indices[active]] = _ridge(Xn[:, active_indices[active]], y, alpha)
    coef = np.zeros(X.shape[1], dtype=float)
    coef[usable] = coef_n / scale[usable]
    return coef, usable


def _model(nodes, coefficients, y, y_val, registry, max_terms, lambda_value, alpha):
    ranked = sorted(
        ((abs(float(c))*float(np.linalg.norm(node['_feature'])), node, float(c)) for node, c in zip(nodes, coefficients)
         if np.isfinite(c) and abs(float(c)) > 0.0),
        key=lambda item: item[0], reverse=True,
    )[:max_terms]
    if not ranked:
        return None
    if ranked:
        matrix=np.column_stack([node['_feature'] for _,node,_ in ranked])
        scale=np.maximum(np.linalg.norm(matrix,axis=0),1e-20)
        refit=_ridge(matrix/scale,y,alpha)/scale
        ranked=[(abs(float(c)),node,float(c)) for (_,node,_),c in zip(ranked,refit)]
    terms = [
        {
            "id": node["id"],
            "expr": node["expr"],
            "params": {},
            "coefficient": coefficient,
            "fixed_coefficient": bool(node.get("fixed_coefficient", False)),
        }
        for _, node, coefficient in ranked
    ]
    prediction = sum(term["coefficient"] * feature for term, feature in zip(
        terms, [node["_feature"] for _, node, _ in ranked]
    ))
    train_mse = float(np.mean((prediction - y) ** 2))
    val_features = [node["_val_feature"] for _, node, _ in ranked]
    val_prediction = sum(term["coefficient"] * feature for term, feature in zip(terms, val_features))
    val_mse = float(np.mean((val_prediction - y_val) ** 2))
    complexity = C.complexity([node for _, node, _ in ranked], registry)
    score = float(math.log(val_mse + C.SETTINGS['score_eps']) + lambda_value * complexity)
    return {
        "terms": terms,
        "train_mse": train_mse,
        "val_mse": val_mse,
        "fit_mse": train_mse,
        "complexity": complexity,
        "score": score,
        "fully_refined": True,
        "fit_nfev": 0,
        "loss_evaluations": 0,
        "optimizer": {
            "method": "complexity_deduplicated_stridge_bootstrap",
            "nonlinear_parameters": 0,
            "linear_coefficients": len(terms),
            "success": True,
        },
    }


def _choose_distinct_sizes(models, limit):
    """Choose at most ``limit`` best models with distinct support sizes."""
    by_size = OrderedDict()
    for model in sorted(models, key=lambda row: (len(row["terms"]), row["score"])):
        by_size.setdefault(len(model["terms"]), model)
    values = list(by_size.values())
    if len(values) <= limit:
        return values
    positions = np.linspace(0, len(values) - 1, num=limit, dtype=int)
    return [values[int(i)] for i in dict.fromkeys(positions)]


def scan(data, field, registry, settings, data_val=None):
    """Scan parameter-free candidates and return diverse bootstrap models.

    The returned models are not final selections.  They are inserted into the
    archive and only the selected representatives become ``Frontier_0``.
    """
    candidates = [
        dict(node)
        for node in registry.graph.nodes
        if node.get("candidate") and not node.get("params")
    ]
    if not candidates:
        return [], {"candidate_count": 0, "valid_columns": 0, "thresholds": []}
    candidates.sort(key=lambda node: (C.complexity([node], registry), node['id']))
    kept_nodes = []
    kept_blocks = []
    pending_columns = []
    dropped_collinear = []
    if data_val is None:
        raise ValueError('Formal bootstrap requires an independent Val Data object')
    y = np.asarray(data.y[field], dtype=float)
    y_val = np.asarray(data_val.y[field], dtype=float)
    for node in candidates:
        try:
            feature = np.asarray(data.feature(node, []), dtype=float)
        except (ValueError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if feature.shape != y.shape or not np.isfinite(feature).all():
            continue
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-14:
            continue
        normalized = feature / norm
        if kept_blocks or pending_columns:
            correlations = [np.abs(block @ normalized) for block in kept_blocks]
            if pending_columns:
                correlations.append(np.abs(np.asarray(pending_columns) @ normalized))
            best_block = max((float(values.max()) for values in correlations if values.size), default=0.0)
            if best_block > float(settings['bootstrap_collinearity_threshold']):
                match_block = int(np.argmax([float(values.max()) if values.size else -1.0 for values in correlations]))
                match_offset = int(np.argmax(correlations[match_block]))
                retained_index = sum(block.shape[0] for block in kept_blocks[:match_block]) + match_offset
                dropped_collinear.append(dict(id=node['id'], expression=node['expr'],
                    retained_id=kept_nodes[retained_index]['id'], correlation=best_block))
                continue
        kept_nodes.append(node)
        pending_columns.append(normalized)
        if len(pending_columns) >= 64:
            kept_blocks.append(np.asarray(pending_columns))
            pending_columns = []
    columns = []
    usable_nodes = []
    for node in kept_nodes:
        try:
            feature = np.asarray(data.feature(node, []), dtype=float)
        except (ValueError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if feature.shape != y.shape or not np.isfinite(feature).all():
            continue
        node["_feature"] = feature
        try:
            val_feature = np.asarray(data_val.feature(node, []), dtype=float)
            if val_feature.shape != y_val.shape or not np.isfinite(val_feature).all():
                continue
        except (ValueError, ArithmeticError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(val_feature).all():
            continue
        columns.append(feature)
        node["_val_feature"] = val_feature
        usable_nodes.append(node)
    if not columns:
        return [], {"candidate_count": len(candidates), "valid_columns": 0, "thresholds": []}
    X = np.column_stack(columns)
    models = []
    for threshold in settings["bootstrap_stlsq_thresholds"]:
        coefficients, usable = _stlsq(
            X, y, float(threshold), int(settings["bootstrap_stlsq_iterations"]),
            float(settings['bootstrap_ridge_alpha'])
        )
        model = _model(
            usable_nodes, coefficients, y, y_val, registry,
            int(settings["bootstrap_max_terms"]), float(settings["lambda"]),
            float(settings['bootstrap_ridge_alpha'])
        )
        if model is not None:
            model["bootstrap_threshold"] = float(threshold)
            models.append(model)
    unique = {}
    for model in models:
        signature = tuple(sorted(term["id"] for term in model["terms"]))
        if signature not in unique or model['score']<unique[signature]['score']:
            unique[signature]=model
    chosen = _choose_distinct_sizes(
        list(unique.values()), int(settings["bootstrap_frontier_limit"])
    )
    for node in usable_nodes:
        node.pop("_feature", None)
        node.pop("_val_feature", None)
    audit = {
        "candidate_count": len(candidates),
        "collinearity_threshold": float(settings['bootstrap_collinearity_threshold']),
        "ridge_alpha": float(settings['bootstrap_ridge_alpha']),
        "columns_dropped_as_collinear": len(dropped_collinear),
        "collinear_representatives": dropped_collinear,
        "valid_columns": len(usable_nodes),
        "thresholds": [float(v) for v in settings["bootstrap_stlsq_thresholds"]],
        "unique_models": len(unique),
        "selected_models": len(chosen),
        "selected_term_counts": [len(model["terms"]) for model in chosen],
        "selected_supports": [sorted(term['id'] for term in model['terms']) for model in chosen],
        "frontier_policy": "At most four distinct-term-count representatives; all candidates archived",
    }
    return list(unique.values()), audit

