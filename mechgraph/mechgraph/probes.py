"""Signed, multiscale feature probes. Ranking and caching are Train-only."""
from collections import OrderedDict
import numpy as np
from .core import SETTINGS


MULTIPARAMETER_PROBE_POINTS = (
    (0.5, 0.5, -0.5),
    (0.5, -0.5, 0.5),
    (-0.5, 0.5, 0.5),
    (0.5, 0.5, 0.5),
    (-0.5, -0.5, 0.5),
    (1.0, -0.5, -1.0),
)


def parameter_probe_points(count):
    if count <= 0:
        return [()]
    if count == 1:
        return [(float(value),) for value in SETTINGS['probe_parameter_values']]
    if count == 2:
        return [(0.5, 0.5), (0.5, -0.5), (-0.5, 0.5),
                (-0.5, -0.5), (1.0, -0.5), (-0.5, 1.0)]
    return [tuple(float(row[index % len(row)]) for index in range(count))
            for row in MULTIPARAMETER_PROBE_POINTS]


class Probes:
    def __init__(self):
        self.cache=OrderedDict();self.bytes=0

    def variants(self, data, node):
        key=(id(data),node['expr'],tuple(node['params']))
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        values=parameter_probe_points(len(node['params']))
        vectors=[]
        for point in values:
            params=dict(zip(node['params'], point))
            try:
                vector=np.asarray(data.feature(node,list(params.values())),dtype=float)
                norm=float(np.linalg.norm(vector))
                if not np.isfinite(vector).all() or norm<1e-15:continue
                vectors.append((params,np.asarray(vector/norm,dtype=np.float32)))
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):continue
        self.cache[key]=vectors;self.bytes+=sum(v.nbytes for _,v in vectors)
        while self.bytes>SETTINGS.get('probe_cache_bytes',2*1024**3) and self.cache:
            _,old=self.cache.popitem(last=False);self.bytes-=sum(v.nbytes for _,v in old)
        return vectors

    def get(self,data,node,target=None):
        variants=self.variants(data,node)
        y=next(iter(data.y.values())) if target is None else target
        return max(variants,key=lambda item:float(item[1]@y)**2)[1] if variants else None
