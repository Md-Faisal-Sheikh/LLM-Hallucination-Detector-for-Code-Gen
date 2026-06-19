"""The ground-truth oracle.

Two independent sources of truth:
  1. PyPI  -- "does this distribution exist at all?"  (package hallucinations)
  2. The local Python environment -- introspection of *installed, trusted*
     libraries to resolve dotted symbols and signatures (API / reference
     hallucinations).

Hard rule (precision-first): when neither source can give a definitive answer
(network down, package real-but-not-installed, dynamic attribute access we
cannot follow), we return an *unknown* result. The engine turns unknowns into
UNVERIFIED notes, never into hallucination flags.

Note on the "no execution" wedge: we never import or run the analysed snippet.
We do import trusted third-party libraries to read their public API surface --
that is a deliberate, scoped trust boundary, not execution of model output.
"""
from __future__ import annotations

import difflib
import importlib
import importlib.metadata as _md
import importlib.util
import inspect
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests  # used for PyPI lookups
except Exception:  # pragma: no cover
    requests = None  # type: ignore

_STDLIB = set(sys.stdlib_module_names) | {"__future__"}

# import-name -> candidate PyPI distribution names, for packages that are NOT
# installed (installed ones are resolved dynamically via packages_distributions).
_ALIAS: Dict[str, List[str]] = {
    "cv2": ["opencv-python"],
    "sklearn": ["scikit-learn"],
    "skimage": ["scikit-image"],
    "PIL": ["Pillow"],
    "yaml": ["PyYAML"],
    "bs4": ["beautifulsoup4"],
    "Crypto": ["pycryptodome"],
    "dotenv": ["python-dotenv"],
    "jwt": ["PyJWT"],
    "dateutil": ["python-dateutil"],
    "OpenSSL": ["pyOpenSSL"],
    "serial": ["pyserial"],
    "usb": ["pyusb"],
    "google": ["google-api-python-client", "protobuf"],
    "torch": ["torch"],
    "tensorflow": ["tensorflow"],
    "transformers": ["transformers"],
    "diffusers": ["diffusers"],
}


@dataclass
class PkgVerdict:
    name: str
    exists: Optional[bool]      # True/False, or None if undetermined (no network)
    installed: bool
    stdlib: bool
    via: str                    # how we know: "stdlib" | "installed" | "pypi" | "pypi-404" | "unknown"
    dist_candidates: List[str]


@dataclass
class Resolution:
    status: str                 # "ok" | "missing_attr" | "no_base" | "error"
    obj: Any = None
    parent: Any = None          # object on which a missing attr was looked up
    parent_dotted: str = ""
    missing_attr: str = ""
    reached: int = 0            # number of attrs successfully walked


class Oracle:
    def __init__(self, allow_network: bool = True, pypi_timeout: float = 4.0) -> None:
        self.allow_network = allow_network
        self.pypi_timeout = pypi_timeout
        self._pypi_cache: Dict[str, Optional[bool]] = {}
        self._import_cache: Dict[str, Any] = {}        # dotted module -> module | False (failed)
        self._pkgdist: Dict[str, List[str]] = {}
        try:
            # py3.10+: import-name -> [dist names] for installed packages
            self._pkgdist = dict(_md.packages_distributions())  # type: ignore[attr-defined]
        except Exception:
            self._pkgdist = {}

    # ------------------------------ PyPI -----------------------------
    def pypi_exists(self, dist: str) -> Optional[bool]:
        key = dist.lower().replace("_", "-")
        if key in self._pypi_cache:
            return self._pypi_cache[key]
        if not self.allow_network or requests is None:
            self._pypi_cache[key] = None
            return None
        try:
            r = requests.get(f"https://pypi.org/pypi/{dist}/json", timeout=self.pypi_timeout)
            ok: Optional[bool] = True if r.status_code == 200 else (False if r.status_code == 404 else None)
        except Exception:
            ok = None
        self._pypi_cache[key] = ok
        return ok

    def _candidate_dists(self, top: str) -> List[str]:
        if top in self._pkgdist:
            return list(self._pkgdist[top])
        if top in _ALIAS:
            return list(_ALIAS[top])
        return [top]

    def is_installed(self, top: str) -> bool:
        if top in self._pkgdist:
            return True
        try:
            return importlib.util.find_spec(top) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
        except Exception:
            return False

    def verify_package(self, top: str) -> PkgVerdict:
        if top in _STDLIB:
            return PkgVerdict(top, True, False, True, "stdlib", [])
        installed = self.is_installed(top)
        if installed:
            return PkgVerdict(top, True, True, False, "installed", self._candidate_dists(top))
        cands = self._candidate_dists(top)
        result: Optional[bool] = None
        for d in cands:
            ex = self.pypi_exists(d)
            if ex is True:
                return PkgVerdict(top, True, False, False, "pypi", cands)
            if ex is False and result is None:
                result = False
            if ex is None:
                result = None  # undetermined dominates a single 404 if any candidate is unknown
        if result is False:
            return PkgVerdict(top, False, False, False, "pypi-404", cands)
        return PkgVerdict(top, None, False, False, "unknown", cands)

    # --------------------------- resolution --------------------------
    def _try_import(self, dotted: str) -> Any:
        if dotted in self._import_cache:
            return self._import_cache[dotted]
        try:
            mod = importlib.import_module(dotted)
        except Exception:
            mod = False
        self._import_cache[dotted] = mod
        return mod

    def resolve_dotted(self, dotted: str) -> Resolution:
        """Import the longest importable module prefix, then getattr the rest."""
        parts = dotted.split(".")
        base_mod = None
        base_len = 0
        for k in range(len(parts), 0, -1):
            cand = ".".join(parts[:k])
            mod = self._try_import(cand)
            if mod is not False:
                base_mod, base_len = mod, k
                break
        if base_mod is None:
            return Resolution(status="no_base", parent_dotted=parts[0], reached=0)
        cur = base_mod
        rest = parts[base_len:]
        for i, attr in enumerate(rest):
            if _safe_hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                return Resolution(
                    status="missing_attr",
                    parent=cur,
                    parent_dotted=".".join(parts[: base_len + i]),
                    missing_attr=attr,
                    reached=base_len + i,
                )
        return Resolution(status="ok", obj=cur, reached=len(parts))

    # ------------------------- signatures ----------------------------
    @staticmethod
    def signature_of(obj: Any) -> Optional[inspect.Signature]:
        # inspect.signature handles functions, bound/unbound methods and classes
        # (returning the constructor signature with `self` already dropped).
        try:
            return inspect.signature(obj)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def public_names(obj: Any) -> List[str]:
        try:
            return [n for n in dir(obj) if not n.startswith("__")]
        except Exception:
            return []

    def near_matches(self, name: str, container: Any, n: int = 3) -> List[str]:
        names = self.public_names(container)
        return difflib.get_close_matches(name, names, n=n, cutoff=0.6)

    # --------------------- return-type inference ---------------------
    def _class_dotted(self, cls: Any) -> Optional[str]:
        modname = getattr(cls, "__module__", None)
        name = getattr(cls, "__name__", None)
        qual = getattr(cls, "__qualname__", name)
        if not modname or not qual:
            return None
        # prefer the short public path `top.Name` if it points at the same class
        top = modname.split(".")[0]
        topmod = self._try_import(top)
        if topmod is not False and name and getattr(topmod, name, None) is cls:
            return f"{top}.{name}"
        return f"{modname}.{qual}"

    def _resolve_class_name_in(self, name: str, module: Any) -> Optional[str]:
        cand = name.strip().split("[")[0].strip()
        if cand in ("None", "NoneType"):
            return "None"
        cand = cand.split(".")[-1]
        if module is not None and hasattr(module, cand) and inspect.isclass(getattr(module, cand)):
            return self._class_dotted(getattr(module, cand))
        return None

    def return_types(self, callee_obj: Any) -> Optional[List[str]]:
        """Best-effort list of candidate result-class dotted paths.

        Returns None (=> 'unknown, do not use for flagging') unless we can
        resolve EVERY arm of the return type to a concrete class. A `None`
        arm in the union makes the result unknown (the value may be None, on
        which member access is meaningless), preserving precision.
        """
        # constructor call -> instance of the class itself
        if inspect.isclass(callee_obj):
            d = self._class_dotted(callee_obj)
            return [d] if d else None

        sig = self.signature_of(callee_obj)
        if sig is None or sig.return_annotation is inspect.Signature.empty:
            return None
        ann = sig.return_annotation
        mod = inspect.getmodule(callee_obj)

        if inspect.isclass(ann):
            d = self._class_dotted(ann)
            return [d] if d else None

        if isinstance(ann, str):
            arms = [a for a in ann.replace("Optional[", "").rstrip("]").split("|")]
            out: List[str] = []
            for arm in arms:
                r = self._resolve_class_name_in(arm, mod)
                if r is None:
                    return None         # an arm we cannot resolve -> bail (precision)
                if r == "None":
                    return None         # may be None -> bail
                out.append(r)
            return out or None

        # runtime union object (e.g. X | Y) or typing.Union
        try:
            import typing
            args = typing.get_args(ann)
        except Exception:
            args = ()
        if args:
            out2: List[str] = []
            for a in args:
                if a is type(None):
                    return None
                if inspect.isclass(a):
                    d = self._class_dotted(a)
                    if d is None:
                        return None
                    out2.append(d)
                else:
                    return None
            return out2 or None
        return None


def _safe_hasattr(obj: Any, attr: str) -> bool:
    try:
        return hasattr(obj, attr)
    except Exception:
        return False
