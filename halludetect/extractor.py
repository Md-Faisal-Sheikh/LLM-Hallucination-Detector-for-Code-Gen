"""Static extraction of symbol usage from Python source via the `ast` module.

This module NEVER imports or executes the analysed code. It only parses it into
an AST and walks the tree to collect:

  * imports          -> a mapping {local_alias: base_dotted_path}
  * usages           -> attribute-access chains rooted at a Name, with the
                        call-argument shape if the chain is the callee of a call
  * assignments      -> `target = <callee>(...)` records, used by the engine for
                        best-effort return-type tracking (so `df.foo` can be
                        checked when `df = pd.read_json(...)`)
  * package tops     -> the distinct top-level imported names + a position

Resolution of these structures against real packages happens in `knowledge.py`
and is orchestrated by `engine.py`. The split keeps this file side-effect free.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class CallInfo:
    n_pos: int = 0
    has_star_args: bool = False
    has_star_kwargs: bool = False
    kwargs: List[str] = field(default_factory=list)


@dataclass
class Usage:
    root: str                       # the root Name id, e.g. "pd"
    attrs: List[str]                # chain after the root, e.g. ["read_json"]
    line: int
    col: int
    end_line: int
    end_col: int
    call: Optional[CallInfo] = None
    # precise span of the *last* attribute in the chain (best effort)
    attr_col: int = 0
    attr_end_col: int = 0


@dataclass
class ImportInfo:
    alias: str
    base_dotted: Optional[str]      # None => relative/local import, do not resolve
    line: int
    col: int
    full_module: Optional[str] = None  # full dotted module for `import a.b.c` (submodule check)


@dataclass
class Extraction:
    imports: Dict[str, str]                         # alias -> base_dotted (resolvable only)
    import_records: List[ImportInfo]
    usages: List[Usage]
    assignments: List[Tuple[str, Usage]]            # (target_var, rhs_usage_that_is_a_call)
    assigned_names: set                             # every name that is an assignment target
    package_tops: List[Tuple[str, int, int]]        # (top_level_name, line, col)


def _call_info(node: ast.Call) -> CallInfo:
    n_pos = sum(0 if isinstance(a, ast.Starred) else 1 for a in node.args)
    has_star_args = any(isinstance(a, ast.Starred) for a in node.args)
    kwargs = [k.arg for k in node.keywords if k.arg is not None]
    has_star_kwargs = any(k.arg is None for k in node.keywords)
    return CallInfo(n_pos=n_pos, has_star_args=has_star_args,
                    has_star_kwargs=has_star_kwargs, kwargs=kwargs)


def _unwind_attribute(node: ast.AST) -> Optional[Tuple[str, List[str], ast.Attribute]]:
    """Given the *top* Attribute of a chain, return (root_name, attrs, top_node).

    `pd.DataFrame.from_records` -> ("pd", ["DataFrame", "from_records"], <top>)
    Returns None if the chain is not rooted at a bare Name.
    """
    attrs: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    attrs.reverse()
    return cur.id, attrs, node  # type: ignore[return-value]


class _Visitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.imports: Dict[str, str] = {}
        self.import_records: List[ImportInfo] = []
        self.usages: List[Usage] = []
        self.assignments: List[Tuple[str, Usage]] = []
        self.assigned_names: set = set()
        self.package_tops: List[Tuple[str, int, int]] = []
        self._inner_attr_nodes: set = set()       # Attribute nodes that are .value of another Attribute
        self._seen_tops: set = set()

    # ---- precompute which Attribute nodes are "inner" (not chain tops) ----
    def mark_inner(self, tree: ast.AST) -> None:
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute):
                self._inner_attr_nodes.add(id(n.value))

    # ---------------------------- imports ----------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            dotted = alias.name
            full_mod = None
            if alias.asname:
                # `import a.b.c as x` -> alias x binds the full dotted module
                self.imports[alias.asname] = dotted
                rec_alias = alias.asname
            else:
                # `import a.b.c` -> binds top name `a`, but the submodule a.b.c
                # is still imported and must be verified (fake submodule check).
                top = dotted.split(".")[0]
                self.imports[top] = top
                rec_alias = top
                if "." in dotted:
                    full_mod = dotted
            self.import_records.append(ImportInfo(rec_alias, self.imports.get(rec_alias),
                                                  node.lineno, node.col_offset,
                                                  full_module=full_mod))
            self._add_top(dotted.split(".")[0], node.lineno, node.col_offset)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level and node.level > 0:
            # relative import -> local package, do not resolve against PyPI
            for alias in node.names:
                name = alias.asname or alias.name
                self.imports[name] = None  # type: ignore[assignment]
                self.import_records.append(ImportInfo(name, None, node.lineno, node.col_offset))
            self.generic_visit(node)
            return
        mod = node.module or ""
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            base = f"{mod}.{alias.name}" if mod else alias.name
            self.imports[bound] = base
            self.import_records.append(ImportInfo(bound, base, node.lineno, node.col_offset))
        if mod:
            self._add_top(mod.split(".")[0], node.lineno, node.col_offset)
        self.generic_visit(node)

    def _add_top(self, top: str, line: int, col: int) -> None:
        if top and top not in self._seen_tops:
            self._seen_tops.add(top)
            self.package_tops.append((top, line, col))

    # --------------------------- assignments -------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        # record every simple Name target as "assigned"
        for tgt in node.targets:
            for nm in _name_targets(tgt):
                self.assigned_names.add(nm)
        # track `single_name = <callee>(...)` for return-type inference
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)):
            rhs = self._usage_from_call(node.value)
            if rhs is not None:
                self.assignments.append((node.targets[0].id, rhs))
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name):
            self.assigned_names.add(node.target.id)
            if isinstance(node.value, ast.Call):
                rhs = self._usage_from_call(node.value)
                if rhs is not None:
                    self.assignments.append((node.target.id, rhs))
        self.generic_visit(node)

    # ------------------------------ calls ----------------------------
    def visit_Call(self, node: ast.Call) -> None:
        # attach call info to the callee chain (Attribute or bare Name alias)
        u = self._usage_from_call(node)
        if u is not None:
            self.usages.append(u)
            # do NOT generic_visit the callee chain again (avoid dup), but DO
            # visit the arguments (they may contain their own calls/usages).
            for a in node.args:
                self.visit(a)
            for k in node.keywords:
                self.visit(k.value)
            return
        self.generic_visit(node)

    def _usage_from_call(self, node: ast.Call) -> Optional[Usage]:
        func = node.func
        ci = _call_info(node)
        if isinstance(func, ast.Attribute):
            unwound = _unwind_attribute(func)
            if unwound is None:
                return None
            root, attrs, top = unwound
            u = _mk_usage(root, attrs, top)
            u.call = ci
            return u
        if isinstance(func, ast.Name):
            u = Usage(root=func.id, attrs=[], line=func.lineno, col=func.col_offset,
                      end_line=getattr(func, "end_lineno", func.lineno),
                      end_col=getattr(func, "end_col_offset", func.col_offset))
            u.call = ci
            return u
        return None

    # ------------------------- attribute chains ----------------------
    def visit_Attribute(self, node: ast.Attribute) -> None:
        # only handle chain tops that are NOT a call callee (calls handled above)
        if id(node) in self._inner_attr_nodes:
            self.generic_visit(node)
            return
        unwound = _unwind_attribute(node)
        if unwound is not None:
            root, attrs, top = unwound
            self.usages.append(_mk_usage(root, attrs, top))
        self.generic_visit(node)


def _name_targets(tgt: ast.AST) -> List[str]:
    out: List[str] = []
    if isinstance(tgt, ast.Name):
        out.append(tgt.id)
    elif isinstance(tgt, (ast.Tuple, ast.List)):
        for e in tgt.elts:
            out.extend(_name_targets(e))
    return out


def _mk_usage(root: str, attrs: List[str], top: ast.Attribute) -> Usage:
    end_col = getattr(top, "end_col_offset", 0) or 0
    last = attrs[-1] if attrs else ""
    return Usage(
        root=root,
        attrs=attrs,
        line=top.lineno,
        col=top.col_offset,
        end_line=getattr(top, "end_lineno", top.lineno),
        end_col=end_col,
        attr_col=max(end_col - len(last), 0),
        attr_end_col=end_col,
    )


def extract(source: str) -> Tuple[Optional[Extraction], Optional[SyntaxError]]:
    """Parse `source`; return (Extraction, None) or (None, SyntaxError)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return None, e
    v = _Visitor()
    v.mark_inner(tree)
    v.visit(tree)
    # de-dup usages by (root, tuple(attrs), line, col)
    seen = set()
    uniq: List[Usage] = []
    for u in v.usages:
        key = (u.root, tuple(u.attrs), u.line, u.col, u.call is not None)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(u)
    ext = Extraction(
        imports={k: val for k, val in v.imports.items()},
        import_records=v.import_records,
        usages=uniq,
        assignments=v.assignments,
        assigned_names=v.assigned_names,
        package_tops=v.package_tops,
    )
    return ext, None
