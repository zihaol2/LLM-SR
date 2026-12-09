"""Val-ranked, independently budgeted backward mechanism deletion."""
import copy
from . import core as C
from .graph import signature


def select_routes(archive):
    states = [state for state in archive.view() if state['model']['terms']]
    states.sort(key=lambda state: (state['model']['score'], state['id']))
    return [dict(label=f'R{i+1:02d}', state=state['id'], model=copy.deepcopy(state['model']))
            for i, state in enumerate(states)]


class FullRefiner:
    def __init__(self, archive, number, evaluate, budget=40):
        self.archive, self.registry, self.number = archive, archive.registry, number
        self.evaluate = evaluate
        self.budget = max(0, int(budget))
        self.fits = 0

    def trial(self, parent, ids, kind, initial=None, **extra):
        return self.evaluate(dict(parent=parent['state'], support=tuple(sorted(set(ids))),
                                  kind=kind, initial=copy.deepcopy(initial or parent['model']), **extra))

    def deletions(self, parent):
        model = parent['model']
        for index, term in enumerate(model['terms']):
            rest = [other for i, other in enumerate(model['terms']) if i != index]
            ids = tuple(sorted(other['id'] for other in rest))
            if ids == signature(model):
                continue
            if C.complexity([self.registry.nodes[mid] for mid in ids], self.registry) >= model['complexity']:
                continue
            yield ids, dict(removed_or_simplified=term['id'], before_expression=term['expr'])

    def reduce(self, original):
        trials, fitted = [], []
        for ids, extra in self.deletions(original):
            if self.fits >= self.budget:
                break
            self.fits += 1
            row = self.trial(original, ids, 'online_delete_mechanism', **extra)
            trials.append(row)
            if row.get('model'):
                fitted.append(row)
        better = [row for row in fitted if row['model']['score'] < original['model']['score']]
        chosen = min(better, key=lambda row: (row['model']['score'], row['model']['complexity'],
                                               row['model']['fit_mse'])) if better else original
        return dict(original=original, pruned=chosen, trials=trials,
                    accepted=[chosen] if chosen is not original else [])

    def run(self):
        routes = select_routes(self.archive)
        families = []
        for route in routes:
            if self.fits >= self.budget:
                break
            families.append(dict(label=route['label'], original=route,
                                 deletion=self.reduce(route)))
        return dict(routes=routes, families=families, fits=self.fits,
                    budget=self.budget, exhausted=self.fits >= self.budget)
