"""Finite, field-count-gated coupling rules shared by PDE and ODE graphs."""

import itertools


def monomials(fields, max_degree, include_one=False):
    result = ["1"] if include_one else []
    for degree in range(1, max_degree + 1):
        for powers in itertools.product(range(degree + 1), repeat=len(fields)):
            if sum(powers) == degree:
                result.append("*".join(f"({field}**{power})" for field, power in zip(fields, powers) if power))
    return result


def add_multivariable_rules(graph, functions):
    fields = list(graph.fields)
    if len(fields) < 2:
        return {"enabled": False, "reason": "single-field compatibility path", "attempted_roots": 0}
    previous_stage = graph.stage
    counts = {}

    def stage(name):
        graph.stage = name
        counts[name] = {"attempted": 0, "new_candidate_roots": 0, "rejected": 0}

    def add(expr):
        row = counts[graph.stage]
        row["attempted"] += 1
        before = len(graph.candidates)
        mid = graph.add(expr, graph.stage)
        row["new_candidate_roots"] += len(graph.candidates) - before
        row["rejected"] += int(mid is None)

    stage("multi_polynomial_coupling")
    for expr in monomials(fields, 4):
        add(expr)

    stage("multi_rational_coupling")
    numerators = monomials(fields, 2, include_one=True)
    denominators = []
    for field in fields:
        for power in (1, 2, 3, 4):
            denominators.extend((f"a+{field}**{power}", f"1+a*{field}**{power}"))
        denominators.extend((field, f"{field}**2"))
    for left, right in itertools.combinations(fields, 2):
        denominators.append(f"a*{left}+b*{right}+k")
        for p, q in itertools.product((1, 2), repeat=2):
            denominators.append(f"(a+{left}**{p})*(b+{right}**{q})")
    for size in range(2, len(fields) + 1):
        for subset in itertools.combinations(fields, size):
            denominators.append("a+" + "+".join(subset))
    for numerator in numerators:
        for denominator in denominators:
            add(f"({numerator})/({denominator})")

    stage("multi_nonlinear_coupling")
    funcs = [name for name in functions if name not in {"Sinc"}]
    for left, right in itertools.combinations(fields, 2):
        inputs = (f"{left}+{right}", f"{left}-{right}", f"{right}-{left}", f"{left}*{right}",
                  f"a*{left}+b*{right}+k", f"a*{left}*{right}+b")
        for fun in funcs:
            for arg in inputs:
                add(f"{fun}({arg})")
    for left, right in itertools.product(fields, repeat=2):
        for fun in funcs:
            for arg in (left, f"a*{left}+b"):
                for power in (1, 2):
                    add(f"{fun}({arg})/({right}**{power})")
    unary = [f"{fun}({field})" for field in fields for fun in funcs]
    for left, right in itertools.combinations_with_replacement(unary, 2):
        add(f"({left})*({right})")

    graph.stage = previous_stage
    return {"enabled": True, "state_count": len(fields), "families": counts,
            "attempted_roots": sum(row["attempted"] for row in counts.values()),
            "new_candidate_roots": sum(row["new_candidate_roots"] for row in counts.values()),
            "recursive": False, "source": "declared fields; finite total-degree and rational templates"}
