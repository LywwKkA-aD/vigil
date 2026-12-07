import sys, types, traceback
sys.path.insert(0, "/path/to/vigil")

# minimal pytest shim (the sandbox has no network to install pytest)
pytest = types.ModuleType("pytest")


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        if t is None:
            raise AssertionError(f"expected {self.exc}")
        return issubclass(t, self.exc)


class _Mark:
    @staticmethod
    def parametrize(argname, values):
        def deco(fn):
            fn.parametrize_values = values
            return fn

        return deco


pytest.raises = lambda exc: _Raises(exc)
pytest.mark = _Mark()
sys.modules["pytest"] = pytest

import test_cidr_merge as m

fails = 0
for name in sorted(n for n in dir(m) if n.startswith("test_")):
    fn = getattr(m, name)
    vals = getattr(fn, "parametrize_values", None)
    cases = [(v,) for v in vals] if vals else [()]
    for args in cases:
        try:
            fn(*args)
            print("PASS", name, args)
        except Exception:
            fails += 1
            print("FAIL", name, args)
            traceback.print_exc()
print("failures:", fails)