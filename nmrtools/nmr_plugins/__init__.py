# nmr_plugins/__init__.py
import os, importlib.util, types

class NMRPlugin:
    def __init__(self, name:str, mod:types.ModuleType):
        self.name = name
        self.mod = mod
        # required
        assert hasattr(mod, "compute_vector"), f"{name}: missing compute_vector(mol)"
        assert hasattr(mod, "similarity_matrix"), f"{name}: missing similarity_matrix(X)"
        # optional
        self.vector_size = getattr(mod, "VECTOR_SIZE", None)

def load_plugins(dirpath: str):
    """Return dict name->NMRPlugin for modules in dirpath (exclude __init__.py/_*)."""
    plugs = {}
    if not os.path.isdir(dirpath):
        return plugs
    for fn in os.listdir(dirpath):
        if not fn.endswith(".py"): continue
        if fn.startswith("_") or fn == "__init__.py": continue
        modname = fn[:-3]
        p = os.path.join(dirpath, fn)
        spec = importlib.util.spec_from_file_location(f"nmr_plugins.{modname}", p)
        if not spec or not spec.loader: continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)  # type: ignore
        except Exception as e:
            print(f"[plugin] failed to import {fn}: {e}")
            continue
        name = getattr(mod, "NAME", modname)
        try:
            plugs[name] = NMRPlugin(name, mod)
            print(f"[plugin] loaded {name} from {fn}")
        except AssertionError as e:
            print(f"[plugin] skipped {fn}: {e}")
    return plugs

