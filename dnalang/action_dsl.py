"""The closed action DSL of dna::}{::lang (s-expressions).

Statements:  (emit SYM) (set VAR EXPR) (send TARGET SYM) (sever TARGET) (route TARGET)
             (adjust PARAM DELTA) (if EXPR THEN [ELSE]) (seq S ...)
Expressions: literals, (reg I) (var NAME) (last) (not E) (eq A B) (and ...) (or ...) (add ...)

The op set is closed and so are the operand shapes: ``validate`` checks the operator, the
number of operands, and whether each one is a statement, an expression, a name or a number,
so every learned or evolved program is enumerable and inspectable, and a program that
validates cannot fail for a missing operand. ``Interpreter`` is a tree walker under a hard
step budget with no side effects beyond the ``Context`` it is handed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

Node = Union[int, float, str, list]
OPS = ("emit", "set", "send", "sever", "route", "adjust", "if", "seq")
EXPR_OPS = ("reg", "var", "last", "not", "eq", "and", "or", "add")
_TOK = re.compile(r"\(|\)|[^\s()]+")

# op -> (operand kinds, kind of any further operands or None, minimum operand count).
# Kinds: "stmt" a statement; "expr" an expression or literal; "name" a bare atom (a symbol,
# or a number read as one); "num" a number literal; "index" a whole-number literal;
# "addend" an expression that is not a bare symbol, since a symbol is never a number.
STATEMENTS = {
    "emit": (("expr",), None, 1),
    "set": (("name", "expr"), None, 2),
    "send": (("name", "expr"), None, 2),
    "sever": (("name",), None, 1),
    "route": (("name",), None, 1),
    "adjust": (("name", "num"), None, 2),
    "if": (("expr", "stmt", "stmt"), None, 2),
    "seq": ((), "stmt", 0),
}
EXPRESSIONS = {
    "reg": (("index",), None, 1),
    "var": (("name",), None, 1),
    "last": ((), None, 0),
    "not": (("expr",), None, 1),
    "eq": (("expr", "expr"), None, 2),
    "and": ((), "expr", 0),
    "or": ((), "expr", 0),
    "add": ((), "addend", 0),
}


class DSLError(ValueError):
    """``offset`` is the 0-based position in the action's text of the operation at fault, or
    None for a program that was built as lists and never had a text."""

    def __init__(self, message: str, offset: Optional[int] = None):
        self.offset = offset
        super().__init__(message if offset is None else f"{message} (at column {offset + 1} of the action)")


class BudgetExceeded(RuntimeError):
    pass


class SExpr(list):
    """A parsed ``( ... )``: an ordinary list that also knows where it opened in the text."""

    __slots__ = ("offset",)


def parse_sexpr(text: str) -> Node:
    found = list(_TOK.finditer(text))
    toks = [m.group() for m in found]
    if not toks:
        raise DSLError("empty action")
    pos = 0

    def read() -> Node:
        nonlocal pos
        if pos >= len(toks):
            raise DSLError("unexpected end of action")
        t = toks[pos]
        pos += 1
        if t == "(":
            out = SExpr()
            out.offset = found[pos - 1].start()
            while pos < len(toks) and toks[pos] != ")":
                out.append(read())
            if pos >= len(toks):
                raise DSLError("missing ')'")
            pos += 1
            return out
        if t == ")":
            raise DSLError("unexpected ')'")
        for cast in (int, float):
            try:
                return cast(t)
            except ValueError:
                pass
        return t

    node = read()
    if pos != len(toks):
        raise DSLError("trailing tokens")
    return node


def to_sexpr(node: Node) -> str:
    if isinstance(node, list):
        return "(" + " ".join(to_sexpr(n) for n in node) + ")"
    return str(node)


def _is_number(node: Node) -> bool:
    return isinstance(node, (int, float)) and not isinstance(node, bool)


def _describe(node: Node) -> str:
    return to_sexpr(node) if not isinstance(node, list) or node else "()"


def _check_operand(op: str, i: int, kind: str, node: Node, offset: Optional[int]) -> None:
    def bad(want: str) -> DSLError:
        return DSLError(f"'{op}' operand {i} must be {want}, got {_describe(node)}", offset)

    if kind == "stmt":
        _check(node, STATEMENTS, offset)
    elif isinstance(node, list) and kind in ("expr", "addend"):
        _check(node, EXPRESSIONS, offset)
    elif isinstance(node, list):
        raise bad({"name": "a name", "num": "a number", "index": "a whole number"}[kind])
    elif kind == "num" and not _is_number(node):
        raise bad("a number")
    elif kind == "index" and not (_is_number(node) and math.isfinite(node) and node == int(node)):
        raise bad("a whole number")
    elif kind == "addend" and not _is_number(node):
        raise bad("a number or an expression")


def _check(node: Node, table: Dict[str, tuple], offset: Optional[int]) -> None:
    what = "a statement" if table is STATEMENTS else "an expression"
    if not isinstance(node, list):
        raise DSLError(f"expected {what}, got {_describe(node)}", offset)
    offset = getattr(node, "offset", offset)
    if not node:
        raise DSLError("empty node", offset)
    op, args = node[0], node[1:]
    if not isinstance(op, str) or op not in table:
        known = isinstance(op, str) and (op in STATEMENTS or op in EXPRESSIONS)
        raise DSLError(f"'{op}' is not {what}" if known else f"unknown op {op!r}", offset)
    kinds, rest, least = table[op]
    if len(args) < least or (rest is None and len(args) > len(kinds)):
        want = str(least) if least == len(kinds) else f"{least} to {len(kinds)}"
        raise DSLError(f"'{op}' takes {want} operand(s), got {len(args)}", offset)
    for i, a in enumerate(args):
        _check_operand(op, i + 1, kinds[i] if i < len(kinds) else rest, a, offset)


def validate(node: Node) -> None:
    """Raise DSLError unless *node* is a complete statement: known operators, the right number
    of operands, each of the right kind, all the way down."""
    _check(node, STATEMENTS, None)


def action_key(src_or_node: Union[str, Node]) -> str:
    node = parse_sexpr(src_or_node) if isinstance(src_or_node, str) else src_or_node
    return to_sexpr(node)


@dataclass
class Context:
    register: str = ""
    last: str = ""
    vars: Dict[str, Any] = field(default_factory=dict)
    emits: List[str] = field(default_factory=list)
    sends: List[Tuple[str, str]] = field(default_factory=list)
    severs: List[str] = field(default_factory=list)
    routes: List[str] = field(default_factory=list)
    adjusts: Dict[str, float] = field(default_factory=dict)
    steps: int = 0


class Interpreter:
    def __init__(self, step_budget: int = 64):
        self.step_budget = step_budget

    def run(self, node: Node, ctx: Context) -> Context:
        ctx.steps = 0
        self._exec(node, ctx)
        return ctx

    def _tick(self, ctx: Context) -> None:
        ctx.steps += 1
        if ctx.steps > self.step_budget:
            raise BudgetExceeded(f"action exceeded {self.step_budget} steps")

    def _exec(self, node: Node, ctx: Context) -> None:
        self._tick(ctx)
        if not isinstance(node, list) or not node:
            raise DSLError(f"not a statement: {node!r}")
        op, args = node[0], node[1:]
        if op == "emit":
            ctx.emits.append(str(self._eval(args[0], ctx)))
        elif op == "set":
            ctx.vars[str(args[0])] = self._eval(args[1], ctx)
        elif op == "send":
            ctx.sends.append((str(args[0]), str(self._eval(args[1], ctx))))
        elif op == "sever":
            ctx.severs.append(str(args[0]))
        elif op == "route":
            ctx.routes.append(str(args[0]))
        elif op == "adjust":
            ctx.adjusts[str(args[0])] = ctx.adjusts.get(str(args[0]), 0.0) + float(args[1])
        elif op == "if":
            if self._truthy(self._eval(args[0], ctx)):
                self._exec(args[1], ctx)
            elif len(args) > 2:
                self._exec(args[2], ctx)
        elif op == "seq":
            for a in args:
                self._exec(a, ctx)
        else:
            raise DSLError(f"unknown op {op!r}")

    def _eval(self, node: Node, ctx: Context) -> Any:
        self._tick(ctx)
        if not isinstance(node, list):
            return node
        if not node:
            raise DSLError("empty expression")
        op, args = node[0], node[1:]
        if op == "reg":
            i = int(args[0])
            return int(ctx.register[i]) if 0 <= i < len(ctx.register) and ctx.register[i] in "01" else 0
        if op == "var":
            return ctx.vars.get(str(args[0]), 0)
        if op == "last":
            return ctx.last
        if op == "not":
            return 0 if self._truthy(self._eval(args[0], ctx)) else 1
        if op == "eq":
            return 1 if self._eval(args[0], ctx) == self._eval(args[1], ctx) else 0
        if op == "and":
            return 1 if all(self._truthy(self._eval(a, ctx)) for a in args) else 0
        if op == "or":
            return 1 if any(self._truthy(self._eval(a, ctx)) for a in args) else 0
        if op == "add":
            return sum(float(self._eval(a, ctx)) for a in args)
        raise DSLError(f"unknown expression op {op!r}")

    @staticmethod
    def _truthy(v: Any) -> bool:
        return v not in (0, 0.0, "", "0", None, False)


def emitted_symbols(node: Node) -> List[str]:
    out: List[str] = []
    if isinstance(node, list) and node:
        if node[0] == "emit" and not isinstance(node[1], list):
            out.append(str(node[1]))
        elif node[0] == "send" and not isinstance(node[2], list):
            out.append(f"{node[1]}:{node[2]}")
        for a in node[1:]:
            out.extend(emitted_symbols(a))
    return out


def run_action(src: str, register: str, last: str = "", budget: int = 64) -> Context:
    node = parse_sexpr(src)
    validate(node)
    return Interpreter(budget).run(node, Context(register=register, last=last))


def matches(condition: str, register: str) -> bool:
    if len(condition) != len(register):
        return False
    return all(c == "#" or c == r for c, r in zip(condition, register))


def subsumes(general: str, specific: str) -> bool:
    if len(general) != len(specific) or general == specific:
        return False
    return all(g == "#" or g == s for g, s in zip(general, specific))


def specificity(condition: str) -> int:
    return sum(1 for c in condition if c != "#")


__all__ = ["Node", "SExpr", "OPS", "EXPR_OPS", "STATEMENTS", "EXPRESSIONS", "DSLError", "BudgetExceeded", "parse_sexpr", "to_sexpr",
           "validate", "action_key", "Context", "Interpreter", "emitted_symbols", "run_action",
           "matches", "subsumes", "specificity"]
