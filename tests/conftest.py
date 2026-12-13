import importlib.util, os, sys, types
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

class _Box:
    def __init__(self, low, high, shape, dtype):
        import numpy as np
        self.shape, self.dtype = shape, np.dtype(dtype)

class _Discrete:
    def __init__(self, n): self.n = n

@pytest.fixture(scope="session")
def upstream():
    """The vendored released modules, with gym / osmnx / SB3 imports stubbed (only environment logic is used)."""
    gym, sp = types.ModuleType("gym"), types.ModuleType("gym.spaces")
    sp.Box, sp.Discrete, gym.spaces, gym.Env = _Box, _Discrete, sp, object
    ck = types.ModuleType("stable_baselines3.common.env_checker"); ck.check_env = None
    stubs = {"gym": gym, "gym.spaces": sp, "osmnx": types.ModuleType("osmnx"), "stable_baselines3": types.ModuleType("stable_baselines3"),
             "stable_baselines3.common": types.ModuleType("stable_baselines3.common"), "stable_baselines3.common.env_checker": ck}
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    out = []
    for name in ("evaluation_framework", "env_plus"):
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "reference", "pcrl_upstream", name + ".py"))
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); out.append(mod)
    for k, v in saved.items():
        if v is None: sys.modules.pop(k, None)
        else: sys.modules[k] = v
    return out
