"""Finite, task-independent graph construction under the normative grammar.

No benchmark labels, reference equations, solution generator or fitting imports.
"""

from collections import Counter
import copy
from dataclasses import replace
import itertools
from pathlib import Path
import networkx as nx

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT
from .grammar import Grammar, Expr, SPEC, multi_indices
from .profile_rules import Profile

from .operators import RECIPE
ACTIVE_FUNCTIONS = {"Exp", "Log", "Sin", "Cos", "Tanh", "Sqrt"}
DORMANT_FUNCTIONS = {"Tan", "ArcSin", "ArcCos", "ArcTan", "Sinh", "Cosh", "ArcSinh",
                     "ArcCosh", "ArcTanh", "CubeRoot", "Abs"}
DORMANT_HIGH_ORDER_DERIVATIVES = "SpatialDerivativesOrder3Plus"


def function_operators(expression):
    found = set()
    def visit(node):
        if node.op in SPEC["functions"]:
            found.add(node.op)
        for child in node.args:
            visit(child)
    visit(expression)
    return found


def render(e):
    if e.op in {"Field", "Coordinate", "Parameter", "Constant"}:
        return str(e.value)
    if e.op == "PD":
        return "PD(" + render(e.args[0]) + "," + repr(tuple(e.value)) + ")"
    if e.op == "Negate":
        return "(-" + render(e.args[0]) + ")"
    signs = {"Add": "+", "Subtract": "-", "Multiply": "*", "Divide": "/", "Power": "**"}
    if e.op in signs:
        return "(" + render(e.args[0]) + signs[e.op] + render(e.args[1]) + ")"
    return e.op + "(" + render(e.args[0]) + ")"


def operations(e):
    return int(bool(e.args)) + sum((operations(a) for a in e.args))


def depends(e):
    if e.op in {"Field", "Coordinate"}:
        return True
    return any((depends(a) for a in e.args))


def meaningful_derivative(e, alpha, coordinates):

    def axes(z):
        if z.op == "Field":
            return set(range(len(coordinates)))
        if z.op == "Coordinate":
            return {coordinates.index(z.value)} if z.value in coordinates else set()
        return set().union(*(axes(a) for a in z.args)) if z.args else set()

    active = axes(e)
    return all((not count or j in active for j, count in enumerate(alpha)))


def canonical(e):
    args = tuple((canonical(a) for a in e.args))
    if e.op == "PD" and args[0].op == "PD":
        inner = args[0]
        return replace(e, args=(inner.args[0],),
                       value=tuple(a + b for a, b in zip(e.value, inner.value)))
    if e.op == "Power" and args[1].op == "Constant" and (float(args[1].value) == 1):
        return args[0]
    if e.op == "Multiply":
        for j in (0, 1):
            if args[j].op == "Constant" and float(args[j].value) == 1:
                return args[1 - j]
    if e.op == "Negate" and args[0].op == "Negate":
        return args[0].args[0]
    return replace(e, args=args)


class Graph:

    def __init__(self, fields, coordinates, allow_explicit_time=False):
        self.fields = list(fields)
        self.coordinates = list(coordinates)
        self.language = Grammar(fields, coordinates, RECIPE["max_spatial_order"])
        self.nodes = []
        self.lookup = {}
        self.expressions = {}
        self.edges = {}
        self.events = []
        self.rejected = []
        self.stage = "initial"
        self.candidates = {}
        self.active_dormant = set()
        self.allow_explicit_time = allow_explicit_time
        self.profile = Profile(fields, coordinates)

    def conditions(self, e):
        found = set()

        def visit(z):
            if z.op in SPEC["functions"]:
                found.add(z.op + ": " + SPEC["functions"][z.op]["real_domain"])
            if z.op == "Divide":
                found.add("Divide: denominator != 0")
            if z.op == "Power":
                found.add("Power: real-valued branch and required differentiability")
            for a in z.args:
                visit(a)

        visit(e)
        if e.order:
            found.add(
                "PD: operand must have the required spatial smoothness on the evaluated domain"
            )
        return sorted(found)

    def intern(self, e):
        if not depends(e) and (not (e.op == "Constant" and str(e.value) == "1")):
            return None
        if e in self.lookup:
            return self.lookup[e]
        children = [self.intern(a) for a in e.args]
        mid = "N" + str(len(self.nodes)).zfill(6)
        depth = max((self.nodes[int(c[1:])]["depth"] for c in children if c), default=-1) + 1
        parameters = set()

        def collect(z):
            if z.op == "Parameter":
                parameters.add(z.value)
            for a in z.args:
                collect(a)

        collect(e)
        entry = {
            "id": mid,
            "expr": render(e),
            "operator": e.op,
            "order": e.order,
            "operations": operations(e),
            "depth": depth,
            "birth_stage": self.stage,
            "candidate": False,
            "activation_state": "dormant" if function_operators(e) & DORMANT_FUNCTIONS else "active",
            "candidate_families": [],
            "params": sorted(parameters),
            "domain_conditions": self.conditions(e),
            "numeric_status": "not_checked",
            "operands": [
                {"node_id": c} if c else {"literal_expression": render(a)}
                for c, a in zip(children, e.args)
            ],
        }
        self.lookup[e] = mid
        self.expressions[mid] = e
        self.nodes.append(entry)
        for position, parent in enumerate(children):
            if parent:
                edge = self.edges.setdefault(
                    (parent, mid), {"parent": parent, "child": mid, "operand_positions": []}
                )
                edge["operand_positions"].append(position)
        return mid

    def add_expr(self, e, family, active=True):
        def contains_time(node):
            return (node.op == 'Coordinate' and node.value == 't') or any(contains_time(a) for a in node.args)
        if not self.allow_explicit_time and contains_time(e):
            self.rejected.append(dict(expr=render(e), family=family, reason='Explicit RHS time is disabled'))
            return None
        reason = self.profile.rejection(e)
        if reason:
            self.rejected.append(
                dict(stage=self.stage, family=family, expr=render(e), reason=reason)
            )
            return None
        e = canonical(e)
        text = render(e)
        if (
            e.order > RECIPE["max_spatial_order"]
            or operations(e) > RECIPE["max_expression_operations"]
            or len(text) > RECIPE["max_expression_characters"]
        ):
            self.rejected.append(
                {
                    "stage": self.stage,
                    "family": family,
                    "expr": text,
                    "reason": "uniform expression budget",
                }
            )
            return None
        if not depends(e) and (not (e.op == "Constant" and str(e.value) == "1")):
            return None
        mid = self.intern(e)
        node = self.nodes[int(mid[1:])]
        dormant = function_operators(e) & DORMANT_FUNCTIONS
        high_order = len(self.coordinates) >= 2 and e.order >= 3
        if high_order:
            node.setdefault("dormant_categories", [])
            if DORMANT_HIGH_ORDER_DERIVATIVES not in node["dormant_categories"]:
                node["dormant_categories"].append(DORMANT_HIGH_ORDER_DERIVATIVES)
        enabled = bool(active and dormant <= self.active_dormant and not high_order)
        node['selectable_root'] = True
        if family not in node['candidate_families']:
            node['candidate_families'].append(family)
        node["activation_state"] = "active" if enabled or (node['candidate'] and not high_order) else "dormant"
        if enabled:
            node["candidate"] = True
            if family not in node["candidate_families"]:
                node["candidate_families"].append(family)
            self.candidates[mid] = e
        elif high_order:
            node["candidate"] = False
            self.candidates.pop(mid, None)
        self.events.append({"node": mid, "family": family, "stage": self.stage})
        return mid

    def wake_dormant(self, operators):
        requested = set(operators)
        unknown = requested - DORMANT_FUNCTIONS
        if unknown:
            raise ValueError("Unknown dormant operators: " + ", ".join(sorted(unknown)))
        self.active_dormant |= requested

    def add(self, expr, group, parents=(), layer=None):
        try:
            return self.add_expr(self.language.parse(expr), group)
        except Exception as exc:
            self.rejected.append(
                {"stage": self.stage, "family": group, "expr": expr, "reason": str(exc)}
            )
            return None

    def stats(self):
        g = nx.DiGraph()
        g.add_nodes_from((n["id"] for n in self.nodes))
        g.add_edges_from(self.edges)
        sizes = sorted(map(len, nx.weakly_connected_components(g)), reverse=True)
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "candidate_roots": len(self.candidates),
            "support_only_nodes": len(self.nodes) - len(self.candidates),
            "construction_events": len(self.events),
            "weak_components": len(sizes),
            "isolates": len(list(nx.isolates(g))),
            "largest_component_nodes": sizes[0] if sizes else 0,
            "acyclic": nx.is_directed_acyclic_graph(g),
            "operator_counts": dict(Counter((n["operator"] for n in self.nodes))),
            "birth_stage_counts": dict(Counter((n["birth_stage"] for n in self.nodes))),
        }

    def export(self):
        return {
            "nodes": self.nodes,
            "edges": list(self.edges.values()),
            "construction_events": self.events,
            "rejected": self.rejected,
            "active_dormant_operators": sorted(self.active_dormant),
            "statistics": self.stats(),
            "numeric_validation": "not performed",
            "reference_access": False,
            "recipe_version": RECIPE["version"],
        }


def original_constructor(graph):
    from .constructors import grow_1d, grow_2d, grow_3d, grow_ode

    if not graph.coordinates:
        grow_ode(graph)
    elif len(graph.coordinates) in (1,2,3):
        # Axis-generic construction shares the same rules across dimensions
        # and across single- and multiple-field declarations.
        grow_3d(graph)
    else:
        raise ValueError('Only spatial dimensions 0..3 supported')


def build(payload, fields, coordinates, allow_explicit_time=False):
    g = Graph(fields, coordinates, allow_explicit_time)
    g.wake_dormant(payload.get("wake_dormant_operators", []))
    language = g.language
    stage_stats = []

    def snapshot():
        stage_stats.append({"stage": g.stage, **g.stats()})

    initial = []
    mapping = {}
    for layer in ("L0", "G0"):
        for item in payload.get(layer, []):
            mid = g.add(item["expr"], "LLM_" + layer)
            if mid:
                initial.append(mid)
                mapping[item.get("id")] = mid
    suggestions = [
        {
            "child": mapping.get(n.get("id")),
            "proposed_parents": [mapping[p] for p in n.get("parents", []) if p in mapping],
        }
        for layer in ("L0", "G0")
        for n in payload.get(layer, [])
        if n.get("id") in mapping
    ]
    snapshot()
    initial_graph = copy.deepcopy(g.export())
    initial_graph["accepted_seed_roots"] = len(set(initial))
    initial_graph["llm_parent_suggestions"] = suggestions
    g.stage = "base_and_compatibility"
    time_symbol = ["t"] if allow_explicit_time else []
    for text in [*fields, *coordinates, *time_symbol, "1"]:
        g.add(text, "declared_base")
    original_constructor(g)
    for field in fields:
        g.add(f'{field}**2/(a+{field}**2)', 'hill_square_saturation')
    snapshot()
    atoms = [language.parse(text) for text in [*fields, *coordinates, *time_symbol]]
    field_expr = [language.parse(f) for f in fields]
    field_powers = [language.parse(f + "**" + str(p)) for f in fields for p in (2, 3)]
    g.stage = "powers"
    for e in atoms:
        for p in RECIPE["power_exponents"]:
            g.add_expr(language.parse("(" + render(e) + ")**(" + str(p) + ")"), "power")
    snapshot()
    g.stage = "elementary"
    zero_order_seeds = [
        g.expressions[mid]
        for mid in set(initial)
        if g.expressions[mid].order == 0 and operations(g.expressions[mid]) <= 6
    ]
    coordinate_squares = [language.parse(c+'**2') for c in coordinates]
    elementary_base = sorted(set(atoms + field_powers + coordinate_squares + zero_order_seeds), key=render)
    for e in elementary_base:
        affine = language.parse("a*(" + render(e) + ")+b")
        for fun in sorted(ACTIVE_FUNCTIONS):
            g.add_expr(language.node(fun, e), "elementary_direct")
            g.add_expr(language.node(fun, affine), "elementary_affine")
    g.stage = "dormant_functions"
    dormant_bases = elementary_base
    for e in dormant_bases:
        affine = language.parse("a*(" + render(e) + ")+b")
        for fun in sorted(DORMANT_FUNCTIONS):
            g.add_expr(language.node(fun, e), "dormant_elementary_direct", active=False)
            g.add_expr(language.node(fun, affine), "dormant_elementary_affine", active=False)
    snapshot()
    g.stage = "binary"
    gradients = [language.axis(e, j, 1) for e in field_expr for j in range(len(coordinates))]
    binary_base = sorted(set(field_expr + field_powers), key=render)
    for i, e in enumerate(binary_base):
        for j, f in enumerate(binary_base):
            if i <= j:
                for op in ("Add", "Multiply"):
                    g.add_expr(language.node(op, e, f), "binary_" + op)
            if i != j:
                for op in ("Subtract", "Divide"):
                    g.add_expr(language.node(op, e, f), "binary_" + op)
    snapshot()
    g.stage = 'state_function_products'
    for field in fields:
        for power in (1, 2, 3):
            for argument in [*fields, *coordinates, *[c+'**2' for c in coordinates]]:
                for fun in sorted(ACTIVE_FUNCTIONS):
                    for inner in (argument, 'a*('+argument+')+b'):
                        g.add(f'({field}**{power})*{fun}({inner})', 'state_function_product')
    snapshot()
    from .multivariable_rules import add_multivariable_rules
    multivariable_audit = add_multivariable_rules(g, ACTIVE_FUNCTIONS)
    snapshot()
    g.stage = "pde_macros"
    coefficients = (
        atoms + [language.parse("1")] + [language.parse(f + "/(a+" + f + ")") for f in fields]
    )
    for e in field_expr:
        for text in (["Lap(" + render(e) + ")", "Lap(Lap(" + render(e) + "))"] if coordinates else []):
            g.add(text, "laplacian_macro")
        for h in coefficients:
            for j in range(len(coordinates)):
                transport = language.node("Multiply", h, language.axis(e, j, 1))
                g.add_expr(transport, "transport_component")
                for i in range(len(coordinates)):
                    g.add_expr(language.axis(transport, i, 1), "anisotropic_flux_component")
        if len(coordinates) == 2:
            text = (
                "PD("
                + render(e)
                + ",(2,0))*PD("
                + render(e)
                + ",(0,2))-PD("
                + render(e)
                + ",(1,1))**2"
            )
            g.add(text, "hessian_determinant")
        for f in field_expr:
            if not coordinates:
                continue
            pieces = [
                language.node("Multiply", language.axis(e, j, 1), language.axis(f, j, 1))
                for j in range(len(coordinates))
            ]
            dot = pieces[0]
            for piece in pieces[1:]:
                dot = language.node("Add", dot, piece)
            g.add_expr(dot, "gradient_inner_product")
    snapshot()
    g.stage = "all_spatial_partials"
    derivative_inputs = list(g.candidates.values())
    for e in derivative_inputs:
        for alpha in multi_indices(len(coordinates), RECIPE["max_spatial_order"] - e.order):
            if meaningful_derivative(e, alpha, coordinates):
                derivative = language.derivative(e, alpha)
                family = "all_partial_derivatives_order_3plus_dormant" if (
                    len(coordinates) >= 2 and derivative.order >= 3) else "all_partial_derivatives"
                g.add_expr(derivative, family)
    snapshot()
    expanded = g.export()
    expanded["stage_statistics"] = stage_stats
    expanded["accepted_seed_roots"] = len(set(initial))
    expanded["llm_parent_suggestions"] = suggestions
    expanded["recipe_inputs"] = {
        "elementary_bases": len(elementary_base),
        "binary_bases": len(binary_base),
        "derivative_bases": len(derivative_inputs),
    }
    expanded["multivariable_rule_audit"] = multivariable_audit
    expanded["task_profile"] = dict(autonomous=not allow_explicit_time,
                                     spatial_dimension=len(coordinates),
                                     state_dimension=len(fields),
                                     PDE_spatial_rules_enabled=bool(coordinates))
    return (initial_graph, expanded)
