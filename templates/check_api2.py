import inspect
from pysimverse import Drone

with open("api_dump.txt", "w") as f:
    methods = inspect.getmembers(Drone, predicate=inspect.isfunction)
    for m in methods:
        if not m[0].startswith('_'):
            f.write(f"{m[0]}: {inspect.signature(m[1])}\n")
