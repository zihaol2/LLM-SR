"""Train-only nondominated proposal selection with independent fit budgets."""
from bisect import bisect_left
from collections import Counter
import math
import time


def front_ranks(objectives):
    """Exact two-objective NSGA-II front ranks in O(n log n), including ties."""
    costs = sorted({cost for _, cost in objectives})
    tree = [0] * (len(costs) + 1)
    ranks = [0] * len(objectives)
    ordered = sorted(range(len(objectives)), key=lambda i: objectives[i])
    start = 0
    while start < len(ordered):
        stop = start + 1
        point = objectives[ordered[start]]
        while stop < len(ordered) and objectives[ordered[stop]] == point:
            stop += 1
        position = bisect_left(costs, point[1]) + 1
        index, depth = position, 0
        while index:
            depth = max(depth, tree[index])
            index -= index & -index
        rank = depth + 1
        for offset in range(start, stop):
            ranks[ordered[offset]] = rank
        # Identical objective pairs do not dominate one another.
        index = position
        while index < len(tree):
            tree[index] = max(tree[index], rank)
            index += index & -index
        start = stop
    return ranks


def select(queues, archive, linear_budget, nonlinear_budget):
    started = time.perf_counter()
    unique = {}
    duplicates = excluded = invalid = 0
    for queue in queues:
        for proposal in queue:
            support = tuple(sorted(proposal['support']))
            if support in archive.attempted or support in archive.keys:
                excluded += 1
                continue
            error = float(proposal['probe_relative_MSE'])
            cost = float(proposal['support_complexity'])
            if not math.isfinite(error) or not math.isfinite(cost) or error < 0:
                invalid += 1
                continue
            key = (error, cost, proposal['parent'], proposal['origin'])
            if support in unique:
                duplicates += 1
                if key >= unique[support][0]:
                    continue
            unique[support] = (key, dict(proposal, support=support))
    pools = {'linear': [], 'nonlinear': []}
    for _, proposal in unique.values():
        kind = 'nonlinear' if any(archive.registry.nodes[mid]['params']
                                  for mid in proposal['support']) else 'linear'
        pools[kind].append(proposal)
    chosen = {}
    audit = dict(method='two-objective nondominated fronts; boundary complexity then MSE',
                 objectives=['probe_relative_MSE', 'support_complexity'],
                 duplicates_merged=duplicates, previously_attempted_or_cached=excluded,
                 invalid_objectives=invalid, pools={})
    for kind, budget in [('linear', linear_budget), ('nonlinear', nonlinear_budget)]:
        pool = pools[kind]
        ranks = front_ranks([(p['probe_relative_MSE'], p['support_complexity']) for p in pool])
        ranked = [dict(p, pareto_front=rank, fit_pool=kind) for p, rank in zip(pool, ranks)]
        ranked.sort(key=lambda p: (p['pareto_front'], p['support_complexity'],
                                   p['probe_relative_MSE'], p['support']))
        chosen[kind] = ranked[:budget]
        audit['pools'][kind] = dict(candidates=len(pool), budget=budget,
            selected=len(chosen[kind]), front_sizes=dict(sorted(Counter(ranks).items())),
            selected_front_sizes=dict(sorted(Counter(p['pareto_front'] for p in chosen[kind]).items())))
    # Interleave the two independently selected lists without changing either order.
    selected = []
    for index in range(max((len(pool) for pool in chosen.values()), default=0)):
        for kind in ('linear', 'nonlinear'):
            if index < len(chosen[kind]):
                selected.append(chosen[kind][index])
    audit.update(seconds=time.perf_counter()-started,
                 budget_not_selected=sum(len(pool) for pool in pools.values())-len(selected))
    return selected, audit
