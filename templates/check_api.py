import pprint
from pysimverse import Drone
import inspect

methods = inspect.getmembers(Drone, predicate=inspect.isfunction)
for m in methods:
    if not m[0].startswith('_'):
        print(m[0], inspect.signature(m[1]))
