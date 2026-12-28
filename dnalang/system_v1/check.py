"""Static checks for system-v1: names, types, bindings, step inputs, dependencies, capabilities, grants."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..ast import Pos
from . import syntax as S

ORDERED = ("Int", "Duration")


@dataclass(frozen=True)
class Diagnostic:
    code: str
    pos: Pos
    message: str

    def __str__(self) -> str:
        return f"{self.pos}: {self.code}: {self.message}"


@dataclass(frozen=True)
class StepRef:
    """A step input that is the output of an earlier step, or a field inside it."""
    step: str
    path: Tuple[str, ...]


@dataclass
class TypedSystem:
    """A system that passed every check, with its references resolved. Only check_system makes one."""
    ast: S.System
    refs: Dict[Tuple[str, str, str], StepRef] = field(default_factory=dict)      # (workflow, step, input)
    input_types: Dict[Tuple[str, str, str], str] = field(default_factory=dict)
    resources: Dict[Tuple[str, str], str] = field(default_factory=dict)          # (component, capability)
    fact_types: Dict[str, Optional[str]] = field(default_factory=dict)           # None: not fixed by the text
    checked: bool = False


@dataclass(frozen=True)
class CheckResult:
    typed: Optional[TypedSystem]
    diagnostics: Tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return self.typed is not None


def check_system(system: S.System) -> CheckResult:
    c = _Checker(system)
    c.run()
    found = tuple(sorted(c.found, key=lambda d: (d.pos.line, d.pos.col, d.code, d.message)))
    if found:
        return CheckResult(None, found)
    c.typed.checked = True
    return CheckResult(c.typed, ())


class _Checker:
    def __init__(self, system: S.System):
        self.s, self.typed, self.found = system, TypedSystem(system), []
        self.types = {t.name: t for t in system.types}
        self.components = {c.name: c for c in system.components}
        self.ports, self.operations, self.capabilities = {}, {}, {}
        for c in system.components:
            self.ports.update({f"{c.name}.{p.name}": p for p in c.ports})
            self.operations.update({f"{c.name}.{o.name}": o for o in c.operations})
            self.capabilities.update({f"{c.name}.{k.name}": (c, k) for k in c.capabilities})

    def err(self, code: str, pos: Pos, message: str) -> None:
        self.found.append(Diagnostic(code, pos, message))

    def unique(self, what: str, items: Iterable) -> None:
        first: Dict[str, Pos] = {}
        for x in items:
            if x.name in first:
                self.err("DUPLICATE_NAME", x.pos, f"{what} '{x.name}' is already declared at {first[x.name]}")
            first.setdefault(x.name, x.pos)

    def lookup(self, table: dict, name: S.Name, what: str):
        """The declaration a qualified name refers to, or None after a diagnostic."""
        hit = table.get(str(name))
        if hit is None:
            other = next((w for w, t in (("a port", self.ports), ("an operation", self.operations),
                                         ("a capability", self.capabilities)) if str(name) in t), None)
            self.err("UNKNOWN_REFERENCE", name.pos,
                     f"'{name}' is {other}, not {what}" if other else f"'{name}' does not name {what}")
        return hit

    def run(self) -> None:
        s = self.s
        for what, items in (("type", s.types), ("component", s.components), ("binding", s.bindings),
                            ("workflow", s.workflows), ("grant", s.grants), ("invariant", s.invariants)):
            self.unique(what, items)
        self.check_types()
        for c in s.components:
            self.check_component(c)
        for b in s.bindings:
            self.check_binding(b)
        for w in s.workflows:
            self.check_workflow(w)
        for g in s.grants:
            self.check_grant(g)
        for i in s.invariants:
            self.check_predicate(i.predicate)

    # types ----------------------------------------------------------------------
    def check_ref(self, t: S.TypeRef) -> None:
        while t.item:
            t = t.item
        if t.name not in S.BUILTINS and t.name not in self.types:
            near = next((b for b in S.BUILTINS if b.lower() == t.name.lower()), None)
            self.err("UNKNOWN_TYPE", t.pos, f"unknown type '{t.name}'" + (f"; did you mean '{near}'?" if near else ""))

    def check_types(self) -> None:
        for t in self.s.types:
            if t.name.lower() in {b.lower() for b in S.BUILTINS} | {"list"}:
                self.err("RESERVED_NAME", t.pos, f"'{t.name}' is a built-in type")
            self.unique(f"field of '{t.name}'", t.fields)
            for f in t.fields:
                self.check_ref(f.type)
        # a record that directly holds itself has no finite value; through a list it does
        state: Dict[str, int] = {}
        for root in self.s.types:
            stack: List[Tuple[str, Iterable]] = []
            if state.get(root.name):
                continue
            state[root.name] = 1
            stack.append((root.name, iter(root.fields)))
            while stack:
                name, fields = stack[-1]
                f = next(fields, None)
                if f is None:
                    state[name] = 2
                    stack.pop()
                elif f.type.item is None and f.type.name in self.types:
                    to = f.type.name
                    if state.get(to) == 1:
                        path = [n for n, _ in stack]
                        self.err("RECURSIVE_TYPE", f.pos, "record holds itself: " + " -> ".join(path[path.index(to):] + [to]))
                    elif not state.get(to):
                        state[to] = 1
                        stack.append((to, iter(self.types[to].fields)))

    # components, bindings, grants -------------------------------------------------
    def check_component(self, c: S.Component) -> None:
        if len(c.kinds) != 1:
            self.err("MEMBER_COUNT", c.pos, f"component '{c.name}' needs exactly one 'kind', got {len(c.kinds)}")
        if "" in c.kinds:
            self.err("EMPTY_STRING", c.pos, f"component '{c.name}' has an empty kind")
        self.unique(f"member of '{c.name}'", sorted((*c.ports, *c.operations, *c.capabilities),
                                                    key=lambda m: (m.pos.line, m.pos.col)))
        for p in c.ports:
            self.check_ref(p.type)
        for o in c.operations:
            self.unique(f"parameter of '{c.name}.{o.name}'", o.params)
            for t in (*(p.type for p in o.params), o.returns):
                self.check_ref(t)
        own = {m.name for m in (*c.ports, *c.operations)}
        for k in c.capabilities:
            parts = k.resource.parts
            member = parts[-1] if len(parts) == 1 or parts[:-1] == (c.name,) else None
            if member not in own:
                self.err("UNKNOWN_REFERENCE", k.resource.pos,
                         f"capability '{c.name}.{k.name}' is on '{k.resource}', which is not a port or operation of '{c.name}'")
            else:
                self.typed.resources[(c.name, k.name)] = f"{c.name}.{member}"

    def check_binding(self, b: S.Binding) -> None:
        source, target = self.lookup(self.ports, b.source, "a port"), self.lookup(self.ports, b.target, "a port")
        for name, port, want in ((b.source, source, "output"), (b.target, target, "input")):
            if port and port.direction != want:
                self.err("DIRECTION_MISMATCH", name.pos, f"'{name}' is an {port.direction} port; binding '{b.name}' needs an {want} port here")
        if source and target and str(source.type) != str(target.type):
            self.err("TYPE_MISMATCH", b.pos, f"binding '{b.name}' connects {source.type} to {target.type}")
        if not b.contract:
            self.err("EMPTY_STRING", b.pos, f"binding '{b.name}' has an empty contract")

    def check_grant(self, g: S.Grant) -> None:
        if not g.principal:
            self.err("EMPTY_STRING", g.pos, f"grant '{g.name}' has an empty principal")
        hit = self.lookup(self.capabilities, g.resource, "a capability")
        if hit and hit[1].effect != g.action:       # such a grant could never match, and a deny would look effective
            self.err("GRANT_ACTION_MISMATCH", g.pos,
                     f"grant '{g.name}' is for '{g.action}', but '{g.resource}' is a '{hit[1].effect}' capability")

    # workflows ------------------------------------------------------------------
    def check_workflow(self, w: S.Workflow) -> None:
        self.unique(f"step of '{w.name}'", w.steps)
        steps = {s.name: s for s in w.steps}
        after: Dict[str, Set[str]] = {}
        for s in w.steps:
            for word, seen in (("call", s.calls), ("requires", s.requires), ("after", s.after), ("on_failure", s.on_failure)):
                if len(seen) != 1:
                    self.err("MEMBER_COUNT", s.pos, f"step '{w.name}.{s.name}' needs exactly one '{word}', got {len(seen)}")
            for n in (n for names in s.after for n in names):
                if str(n) not in steps:
                    self.err("UNKNOWN_REFERENCE", n.pos, f"'{n}' is not a step of '{w.name}'")
            after[s.name] = {str(n) for names in s.after for n in names if str(n) in steps}
        for cycle in _cycles(after):
            self.err("DEPENDENCY_CYCLE", steps[cycle[0]].pos, f"steps of '{w.name}' wait for each other: {' -> '.join(cycle)}")
        before = _reachable(after)
        for s in w.steps:
            self.check_step(w, s, steps, before[s.name])

    def check_step(self, w: S.Workflow, s: S.Step, steps: Dict[str, S.Step], before: Set[str]) -> None:
        required = {str(n) for names in s.requires for n in names if self.lookup(self.capabilities, n, "a capability")}
        op = self.lookup(self.operations, s.calls[0], "an operation") if s.calls else None
        if op is None:
            return
        call = str(s.calls[0])
        for (comp, cap), resource in sorted(self.typed.resources.items()):
            if resource == call and f"{comp}.{cap}" not in required:
                self.err("CAPABILITY_NOT_REQUIRED", s.pos,
                         f"step '{w.name}.{s.name}' calls '{call}' without requiring '{comp}.{cap}', which is declared on it")
        params = {p.name: p for p in op.params}
        self.unique(f"input of '{w.name}.{s.name}'", s.inputs)
        for i in s.inputs:
            if i.name not in params:
                self.err("INPUT_UNKNOWN", i.pos, f"'{call}' has no parameter '{i.name}'")
                continue
            want = str(params[i.name].type)
            got = i.value.type if isinstance(i.value, S.Literal) else self.step_output(w, s, i, steps, before)
            if got is not None and got != want:
                self.err("TYPE_MISMATCH", i.pos, f"input '{i.name}' of '{call}' is {want}, got {got}")
            self.typed.input_types[(w.name, s.name, i.name)] = want
        for name in params:
            if name not in {i.name for i in s.inputs}:
                self.err("INPUT_MISSING", s.pos, f"step '{w.name}.{s.name}' does not give '{call}' its input '{name}'")

    def step_output(self, w: S.Workflow, s: S.Step, i: S.Input, steps: Dict[str, S.Step], before: Set[str]) -> Optional[str]:
        """The type of `step` or `step.field...`, or None after a diagnostic."""
        name = i.value
        source, *path = name.parts
        if source not in steps:
            self.err("UNKNOWN_REFERENCE", name.pos, f"'{source}' is not a step of '{w.name}'")
            return None
        if source not in before:
            self.err("UNSCHEDULED_REFERENCE", name.pos,
                     f"step '{w.name}.{s.name}' uses the output of '{source}' but does not run after it")
            return None
        op = self.operations.get(str(steps[source].calls[0])) if steps[source].calls else None
        if op is None:
            return None                              # already reported on that step
        t = op.returns
        for part in path:
            record = self.types.get(t.name) if t.item is None else None
            f = next((f for f in record.fields if f.name == part), None) if record else None
            if f is None:
                self.err("UNKNOWN_REFERENCE", name.pos, f"{t} has no field '{part}'")
                return None
            t = f.type
        self.typed.refs[(w.name, s.name, i.name)] = StepRef(source, tuple(path))
        return str(t)

    # invariants -----------------------------------------------------------------
    def check_predicate(self, p: S.Predicate) -> None:
        if isinstance(p, S.Logic):
            for q in p.of:
                self.check_predicate(q)
            return
        known = [x.type for x in (p.left, p.right) if isinstance(x, S.Literal)]
        if len(set(known)) > 1:
            self.err("TYPE_MISMATCH", p.pos, f"'{p.op}' compares {known[0]} with {known[1]}")
        elif known and p.op not in ("==", "!=") and known[0] not in ORDERED:
            self.err("TYPE_MISMATCH", p.pos, f"'{p.op}' is defined for Int and Duration, not {known[0]}")
        for x in (p.left, p.right):
            if isinstance(x, S.Name):
                want, had = known[0] if known else None, self.typed.fact_types.get(str(x))
                if want and had and want != had:
                    self.err("TYPE_MISMATCH", x.pos, f"fact '{x}' is compared with {want} here and with {had} elsewhere")
                self.typed.fact_types[str(x)] = had or want


def _cycles(after: Dict[str, Set[str]]) -> List[List[str]]:
    """One cycle for each group of steps that wait for each other, found without recursion."""
    state: Dict[str, int] = {}
    out = []
    for root in sorted(after):
        if state.get(root):
            continue
        state[root] = 1
        stack = [(root, iter(sorted(after[root])))]
        while stack:
            name, rest = stack[-1]
            to = next(rest, None)
            if to is None:
                state[name] = 2
                stack.pop()
            elif state.get(to) == 1:
                path = [n for n, _ in stack]
                out.append(path[path.index(to):] + [to])
            elif not state.get(to):
                state[to] = 1
                stack.append((to, iter(sorted(after[to]))))
    return out


def _reachable(after: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    """Every step that has finished before each step starts."""
    out = {}
    for name in after:
        seen: Set[str] = set()
        todo = list(after[name])
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo.extend(after[n])
        out[name] = seen
    return out
