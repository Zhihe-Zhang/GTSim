"""Re-export coverage fixtures using the pinned compiler; never execute kernels."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tile_export import export


def main():
    import tilelang
    from tilelang import tvm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--manifest", type=Path, default=HERE / "cases.json")
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    compiler = Path(tilelang.__file__).resolve().parent.parent
    for name in args.case or cases:
        spec = cases[name]
        if spec["source"] == "probe":
            source = HERE / "probes.py"
        else:
            authority, path = spec["source"].split(":", 1)
            source = (ROOT if authority == "repo" else compiler) / path
        sys.path.insert(0, str(source.parent))
        module_spec = importlib.util.spec_from_file_location("coverage_" + name, source)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        factory = getattr(module, spec["factory"])
        factory = getattr(factory, "jit_impl", factory)
        with ExitStack() as stack, tvm.target.Target({"kind": "ppu", "arch": "ppu_15"}):
            if spec.get("bindings"):
                stack.enter_context(
                    patch.object(module.T, spec["binding_api"], side_effect=spec["bindings"].__getitem__)
                )
            if "const" in spec:
                stack.enter_context(patch.object(module.T, "const", return_value=tuple(spec["const"])))
            getter = getattr(factory, "get_tir", factory)
            prim = getter(*spec["args"], **spec["kwargs"])
            configs = getattr(factory, "pass_configs", None) or getattr(module, "pass_configs", {})
            export(prim, args.output / (name + ".json"), pass_configs=dict(configs), bindings=spec)
        print(name, "exported", flush=True)


if __name__ == "__main__":
    main()
