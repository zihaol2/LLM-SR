"""Multi-start variable projection with parameter inheritance and optimizer status."""

import numpy as np
from scipy.optimize import least_squares
from . import core as C
from .core import SETTINGS, complexity


def fit(data_train, field, nodes, registry, initial=None, full=True, shared=False, data_val=None):
    """Fit on Train, freeze parameters, and score only on Val."""
    data = data_train
    if data_val is None:
        if not C.SETTINGS.get('allow_nonformal_single_split', False):
            raise ValueError('Formal fitting requires an independent Val Data object')
        validation = data_train
    else:
        validation = data_val
    data.fit_calls += 1
    y = data.y[field]
    eps = float(SETTINGS['score_eps'])
    complexity_value = complexity(nodes, registry, shared)
    if not nodes:
        train_mse = float(np.mean(y**2))
        val_mse = float(np.mean(validation.y[field]**2))
        return {
            "terms": [],
            "train_mse": train_mse,
            "val_mse": val_mse,
            "fit_mse": train_mse,
            "complexity": 0,
            "score": float(np.log(val_mse + eps)),
            "fully_refined": True,
            "fit_nfev": 0,
            "optimizer": {
                "method": "variable_projection",
                "success": True,
                "nonlinear_parameters": 0,
                "linear_coefficients": 0,
            },
        }
    names = [n["params"] for n in nodes]
    slots = {}
    indices = []
    for i, ps in enumerate(names):
        ix = []
        for p in ps:
            key = p if shared else (i, p)
            if key not in slots:
                slots[key] = len(slots)
            ix.append(slots[key])
        indices.append(ix)
    count = len(slots)
    old = {t["id"]: t for t in (initial or {}).get("terms", [])}
    inherited = np.ones(count)
    for i, n in enumerate(nodes):
        if n["id"] in old:
            inherited[indices[i]] = [old[n["id"]]["params"].get(p, 1.0) for p in names[i]]
    starts = [inherited] + [np.full(count, p) for p in SETTINGS["coarse_parameters"]]
    newslots = [j for i, n in enumerate(nodes) if n["id"] not in old for j in indices[i]]
    for p in SETTINGS["coarse_parameters"]:
        q = inherited.copy()
        q[newslots] = p
        starts.append(q)
    starts = list({tuple(v): v for v in starts}.values())
    model_complexity = complexity_value
    fixed = np.array([n.get("fixed_coefficient", False) for n in nodes])
    free = ~fixed

    def compute(p):
        A = np.column_stack([data.feature(n, p[indices[i]]) for i, n in enumerate(nodes)])
        c = np.ones(len(nodes))
        target = y - A[:, fixed] @ c[fixed]
        if np.any(free):
            norm = np.maximum(np.linalg.norm(A[:, free], axis=0), 1e-20)
            c[free] = np.linalg.lstsq(A[:, free] / norm, target, rcond=1e-09)[0] / norm
        return (A, c)

    evaluations = 0

    def loss(p):
        nonlocal evaluations
        evaluations += 1
        try:
            A, c = compute(p)
            return (A @ c - y) / np.sqrt(data.scale[field])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return np.full(len(y), 1000000.0)

    starts = sorted(starts, key=lambda p: float(np.mean(loss(p) ** 2)))[: 4 if count else 1]
    models = []
    nfev = 0
    statuses = []
    for p in starts:
        p = p.copy()
        if count:
            try:
                bounds = SETTINGS.get("nonlinear_parameter_bounds", [-8.0, 8.0])
                opt = least_squares(
                    loss,
                    p,
                    bounds=(float(bounds[0]), float(bounds[1])),
                    max_nfev=int(SETTINGS.get("final_refit_max_nfev", 200)) if initial and initial.get("_final_refit") else (45 if full else 12),
                    ftol=1e-08,
                    xtol=1e-08,
                    gtol=1e-08,
                    diff_step=0.0001,
                )
                p = opt.x
                nfev += int(opt.nfev)
                statuses.append(
                    {
                        "success": bool(opt.success),
                        "status": int(opt.status),
                        "nfev": int(opt.nfev),
                        "message": str(opt.message),
                    }
                )
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as err:
                statuses.append({"success": False, "error": type(err).__name__})
        try:
            A, c = compute(p)
            pred = A @ c
            train_mse = float(np.mean((pred - y) ** 2))
            terms = [
                {
                    "id": n["id"],
                    "expr": n["expr"],
                    "params": dict(zip(names[i], map(float, p[indices[i]]))),
                    "coefficient": float(c[i]),
                    "fixed_coefficient": bool(fixed[i]),
                }
                for i, n in enumerate(nodes)
            ]
            models.append(
                {
                    "terms": terms,
                    "train_mse": train_mse,
                    "fit_mse": train_mse,
                    "complexity": model_complexity,
                    "fully_refined": bool(full or not count),
                    "fit_nfev": nfev,
                    "loss_evaluations": evaluations,
                    "optimizer": {
                        "method": "variable_projection",
                        "nonlinear_parameters": count,
                        "linear_coefficients": int(np.sum(free)),
                        "starts": statuses,
                        "success": bool(not count or (statuses and statuses[-1]["success"])),
                    },
                }
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            pass
    data.fit_nfev += evaluations
    # Nonlinear restart selection belongs to fitting and uses Train only.
    if not models:return None
    model=min(models,key=lambda m:m['train_mse'])
    model.update(fit_nfev=nfev,loss_evaluations=evaluations)
    try:
        B=np.column_stack([validation.feature(n,[term['params'][name] for name in n['params']])
            for n,term in zip(nodes,model['terms'])])
        coefficients=np.array([term['coefficient'] for term in model['terms']])
        val_mse=float(np.mean((B@coefficients-validation.y[field])**2))
        if not np.isfinite(val_mse):return None
        model.update(val_mse=val_mse,score=float(np.log(val_mse+eps)+SETTINGS['lambda']*model_complexity))
        model['optimizer']['restart_selection']='Train MSE only; one frozen Val evaluation after fitting'
        return model
    except (ValueError,ArithmeticError,np.linalg.LinAlgError):return None


def prediction(data, model):
    if not model["terms"]:
        return np.zeros_like(next(iter(data.y.values())))
    columns = []
    for term in model["terms"]:
        names = sorted(term["params"])
        columns.append(
            data.feature(
                {"expr": term["expr"], "params": names}, [term["params"][p] for p in names]
            )
        )
    return np.column_stack(columns) @ np.array([t["coefficient"] for t in model["terms"]])


def final_equation(data, field, model):
    train_mse = float(np.mean((prediction(data, model) - data.y[field]) ** 2))
    val_mse = float(model.get('val_mse', train_mse))
    return dict(
        terms=model["terms"],
        MSE=val_mse,
        train_mse=train_mse,
        val_mse=val_mse,
        score=model["score"],
        complexity=model["complexity"],
        optimizer=model["optimizer"],
        MSE_definition="Frozen-parameter validation trajectory, spatial-window residual",
        final_refit=bool(model.get('terminal_refit', False)),
    )


C.prediction = prediction
