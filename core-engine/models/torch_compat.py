"""Runtime compatibility hooks for PyTorch packaging edge cases (no eager `torch` import).

In frozen Windows binaries with PyTorch 2.9.x, importing `torch._dynamo` (triggered by
`diffusers.utils.torch_utils`) executes `torch._numpy._ufuncs` inside PyInstaller's
`pyimod02_importers.exec_module`, which can raise `NameError: name 'name' is not defined`
at the dynamic `vars()[name] = deco_binary_ufunc(ufunc)` registration loops.

This module installs a thread-safe `sys.meta_path` hook using only the Python standard
library so startup latency stays zero and unaffected environments pass straight through
to the standard loader, while recovering seamlessly on affected frozen builds.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
from pathlib import Path
import re
import sys
import threading
import types
from typing import Any, Callable

logger = logging.getLogger("shardai.models.torch_compat")

TARGET_MODULE_NAME: str = "torch._numpy._ufuncs"

_BINARY_LOOP_PATTERN = re.compile(
    r"(?P<indent>^[ \t]*)for\s+(?P<loop_var>[A-Za-z_]\w*)\s+in\s+_binary\s*:\s*\r?\n"
    r"(?P=indent)(?P<body_indent>[ \t]+)ufunc\s*=\s*getattr\(\s*_binary_ufuncs_impl\s*,\s*[A-Za-z_]\w*\s*\)\s*\r?\n"
    r"(?P=indent)(?P=body_indent)(?:vars|globals)\(\)\[[A-Za-z_]\w*\]\s*=\s*deco_binary_ufunc\(\s*ufunc\s*\)",
    re.MULTILINE,
)

_UNARY_LOOP_PATTERN = re.compile(
    r"(?P<indent>^[ \t]*)for\s+(?P<loop_var>[A-Za-z_]\w*)\s+in\s+_unary\s*:\s*\r?\n"
    r"(?P=indent)(?P<body_indent>[ \t]+)ufunc\s*=\s*getattr\(\s*_unary_ufuncs_impl\s*,\s*[A-Za-z_]\w*\s*\)\s*\r?\n"
    r"(?P=indent)(?P=body_indent)(?:vars|globals)\(\)\[[A-Za-z_]\w*\]\s*=\s*deco_unary_ufunc\(\s*ufunc\s*\)",
    re.MULTILINE,
)

_PRESERVED_MODULE_ATTRS: tuple[str, ...] = (
    "__name__",
    "__loader__",
    "__package__",
    "__spec__",
    "__path__",
    "__file__",
    "__cached__",
)

_FP_UNARY_NAMES: list[str] = [
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctanh",
    "cbrt",
    "cos",
    "cosh",
    "deg2rad",
    "degrees",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log10",
    "log1p",
    "log2",
    "rad2deg",
    "radians",
    "reciprocal",
    "sin",
    "sinh",
    "sqrt",
    "square",
    "tan",
    "tanh",
    "trunc",
]


def patch_torch_numpy_ufuncs_source(source: str) -> str:
    """Rewrite dynamic `vars()[name]` ufunc registration loops in `torch/_numpy/_ufuncs.py`."""

    def _rewrite_loop(match: re.Match[str], target_list: str, deco_fn: str) -> str:
        indent = match.group("indent")
        body_indent = match.group("body_indent")
        return (
            f"{indent}for _ufunc_name in {target_list}:\n"
            f"{indent}{body_indent}ufunc = getattr({target_list}_ufuncs_impl, _ufunc_name)\n"
            f"{indent}{body_indent}globals()[_ufunc_name] = {deco_fn}(ufunc)"
        )

    patched = _BINARY_LOOP_PATTERN.sub(
        lambda m: _rewrite_loop(m, "_binary", "deco_binary_ufunc"),
        source,
    )
    patched = _UNARY_LOOP_PATTERN.sub(
        lambda m: _rewrite_loop(m, "_unary", "deco_unary_ufunc"),
        patched,
    )
    return patched


def _ensure_ufunc_support_symbols(ns: dict[str, Any]) -> None:
    """Populate missing pre-loop helpers if `torch._numpy._ufuncs` failed early."""
    if "_binary_ufuncs_impl" not in ns:
        ns["_binary_ufuncs_impl"] = importlib.import_module(
            "torch._numpy._binary_ufuncs_impl"
        )
    if "_unary_ufuncs_impl" not in ns:
        ns["_unary_ufuncs_impl"] = importlib.import_module(
            "torch._numpy._unary_ufuncs_impl"
        )
    if "_util" not in ns:
        ns["_util"] = importlib.import_module("torch._numpy._util")
    if "normalizer" not in ns:
        norms = importlib.import_module("torch._numpy._normalizations")
        ns["normalizer"] = norms.normalizer
    if "_ufunc_postprocess" not in ns:
        util_mod = ns["_util"]

        def _ufunc_postprocess(result: Any, out: Any, casting: Any) -> Any:
            if out is not None:
                import torch

                result = util_mod.typecast_tensor(result, out.dtype.torch_dtype, casting)
                result = torch.broadcast_to(result, out.shape)
            return result

        ns["_ufunc_postprocess"] = _ufunc_postprocess
    if "_binary" not in ns:
        binary_impl = ns["_binary_ufuncs_impl"]
        ns["_binary"] = [
            attr_name
            for attr_name in dir(binary_impl)
            if not attr_name.startswith("_")
            and attr_name not in ("torch", "matmul", "divmod", "ldexp")
        ]


def _complete_ufuncs_module_in_memory(module: types.ModuleType) -> None:
    """Finish registering binary & unary ufuncs into `module.__dict__` without reading `.py` source."""
    ns = module.__dict__
    _ensure_ufunc_support_symbols(ns)

    binary_names: list[str] = list(ns["_binary"])
    binary_impl = ns["_binary_ufuncs_impl"]
    deco_binary = ns.get("deco_binary_ufunc")
    if callable(deco_binary):
        for ufunc_name in binary_names:
            if ufunc_name not in ns:
                ufunc = getattr(binary_impl, ufunc_name)
                ns[ufunc_name] = deco_binary(ufunc)

    if "modf" not in ns and "divmod" in ns:
        divmod_fn = ns["divmod"]

        def modf(x: object, /, *args: object, **kwds: object) -> tuple[Any, Any]:
            quot, rem = divmod_fn(x, 1, *args, **kwds)
            return rem, quot

        ns["modf"] = modf

    for extra_binary in ("divmod", "modf", "matmul", "ldexp"):
        if extra_binary not in binary_names:
            binary_names.append(extra_binary)
    ns["_binary"] = binary_names

    unary_impl = ns["_unary_ufuncs_impl"]
    unary_names: list[str] = list(
        ns.get("_unary")
        or [
            attr_name
            for attr_name in dir(unary_impl)
            if not attr_name.startswith("_") and attr_name != "torch"
        ]
    )
    ns["_unary"] = unary_names
    fp_unary: set[str] = set(ns.get("_fp_unary") or _FP_UNARY_NAMES)
    if "_fp_unary" not in ns:
        ns["_fp_unary"] = list(_FP_UNARY_NAMES)

    deco_unary = ns.get("deco_unary_ufunc")
    if not callable(deco_unary):
        normalizer_fn = ns["normalizer"]
        util_mod = ns["_util"]
        postprocess_fn = ns["_ufunc_postprocess"]

        def _fallback_deco_unary_ufunc(
            torch_func: Callable[..., Any],
        ) -> Callable[..., Any]:
            @normalizer_fn
            def wrapped(
                x: ArrayLike,  # type: ignore[name-defined]  # noqa: F821
                /,
                out: OutArray | None = None,  # type: ignore[name-defined]  # noqa: F821
                *,
                where: bool = True,
                casting: CastingModes = "same_kind",  # type: ignore[name-defined]  # noqa: F821
                order: str = "K",
                dtype: DTypeLike | None = None,  # type: ignore[name-defined]  # noqa: F821
                subok: NotImplementedType = False,  # type: ignore[name-defined]  # noqa: F821
                signature: object = None,
                extobj: object = None,
            ) -> Any:
                if dtype is not None:
                    x = util_mod.typecast_tensor(x, dtype, casting)
                if torch_func.__name__ in fp_unary:
                    x = util_mod.cast_int_to_float(x)
                result = torch_func(x)
                return postprocess_fn(result, out, casting)

            wrapped.__qualname__ = torch_func.__name__
            wrapped.__name__ = torch_func.__name__
            return wrapped

        deco_unary = _fallback_deco_unary_ufunc
        ns["deco_unary_ufunc"] = deco_unary

    for ufunc_name in unary_names:
        if ufunc_name not in ns:
            ufunc = getattr(unary_impl, ufunc_name)
            ns[ufunc_name] = deco_unary(ufunc)

    ns["__all__"] = list(ns["_binary"]) + list(ns["_unary"])


def _read_ufuncs_source(
    orig_loader: importlib.abc.Loader,
    module: types.ModuleType,
) -> str | None:
    """Attempt to read `torch/_numpy/_ufuncs.py` source text for Strategy A recovery."""
    get_source = getattr(orig_loader, "get_source", None)
    if callable(get_source):
        try:
            src = get_source(TARGET_MODULE_NAME)
            if isinstance(src, str) and src.strip():
                return src
        except Exception:
            pass

    candidate_paths: list[Path] = []
    origin = getattr(getattr(module, "__spec__", None), "origin", None) or getattr(
        module, "__file__", None
    )
    if isinstance(origin, str) and origin.strip():
        candidate_paths.append(Path(origin))

    meipass = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass.strip():
        candidate_paths.append(Path(meipass) / "torch" / "_numpy" / "_ufuncs.py")

    for cand in candidate_paths:
        try:
            if cand.is_file():
                src = cand.read_text(encoding="utf-8")
                if src.strip():
                    return src
        except OSError:
            pass
    return None


class _TorchNumpyUfuncsCompatLoader(importlib.abc.Loader):
    """Loader wrapper recovering from PyInstaller `NameError` in `torch._numpy._ufuncs`."""

    def __init__(self, orig_loader: importlib.abc.Loader) -> None:
        self._orig_loader = orig_loader

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> types.ModuleType | None:
        create_fn = getattr(self._orig_loader, "create_module", None)
        if callable(create_fn):
            return create_fn(spec)
        return None

    def get_source(self, fullname: str) -> str | None:
        get_src = getattr(self._orig_loader, "get_source", None)
        if callable(get_src):
            return get_src(fullname)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        exec_fn = getattr(self._orig_loader, "exec_module", None)
        if not callable(exec_fn):
            raise ImportError(
                f"Original loader {self._orig_loader!r} does not define exec_module"
            )

        try:
            exec_fn(module)
            return
        except NameError as exc:
            logger.warning(
                "Detected NameError while loading %s (%s); applying frozen compat recovery.",
                TARGET_MODULE_NAME,
                exc,
            )

        partial_snapshot = dict(module.__dict__)
        raw_source = _read_ufuncs_source(self._orig_loader, module)
        if raw_source is not None:
            patched_source = patch_torch_numpy_ufuncs_source(raw_source)
            if patched_source != raw_source:
                preserved = {
                    k: partial_snapshot[k]
                    for k in _PRESERVED_MODULE_ATTRS
                    if k in partial_snapshot
                }
                module.__dict__.clear()
                module.__dict__.update(preserved)
                try:
                    code = compile(
                        patched_source,
                        getattr(module, "__file__", TARGET_MODULE_NAME),
                        "exec",
                    )
                    exec(code, module.__dict__)
                    logger.info(
                        "Recovered %s using patched source execution.",
                        TARGET_MODULE_NAME,
                    )
                    return
                except Exception as source_exc:
                    logger.warning(
                        "Source recovery for %s failed (%s); falling back to in-memory completion.",
                        TARGET_MODULE_NAME,
                        source_exc,
                    )
                    module.__dict__.clear()
                    module.__dict__.update(partial_snapshot)

        _complete_ufuncs_module_in_memory(module)
        logger.info(
            "Recovered %s via pure-Python ufunc registration completion.",
            TARGET_MODULE_NAME,
        )


class _TorchNumpyUfuncsCompatFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder intercepting `torch._numpy._ufuncs` with zero overhead on all other modules."""

    def __init__(self) -> None:
        self._tls = threading.local()

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != TARGET_MODULE_NAME:
            return None
        if getattr(self._tls, "active", False):
            return None

        self._tls.active = True
        try:
            for finder in list(sys.meta_path):
                if finder is self or isinstance(finder, _TorchNumpyUfuncsCompatFinder):
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if not callable(find_spec_fn):
                    continue
                spec = find_spec_fn(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    if not isinstance(spec.loader, _TorchNumpyUfuncsCompatLoader):
                        spec.loader = _TorchNumpyUfuncsCompatLoader(spec.loader)
                    return spec
            return None
        finally:
            self._tls.active = False


def install_torch_numpy_ufuncs_compat_hook() -> bool:
    """Idempotently register `_TorchNumpyUfuncsCompatFinder` at `sys.meta_path[0]`."""
    for finder in sys.meta_path:
        if isinstance(finder, _TorchNumpyUfuncsCompatFinder):
            return False
    sys.meta_path.insert(0, _TorchNumpyUfuncsCompatFinder())
    return True
