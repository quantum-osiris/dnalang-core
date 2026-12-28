"""Lexer, syntax tree and parser for system-v1. The grammar is GRAMMAR, below."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, List, Optional, Tuple, Union

from ..ast import Pos
from ..timing import UNIT_FACTORS_S

GRAMMAR = r'''
specification    = "system" , IDENT , "version" , "v1" , "{" , { declaration } , "}" , EOF ;
declaration      = type_decl | component | binding | workflow | grant | invariant ;

type_decl        = "type" , IDENT , "=" , "{" , { field } , "}" , ";" ;
field            = IDENT , ":" , type_ref , ";" ;
type_ref         = BUILTIN | IDENT | "list" , "[" , type_ref , "]" ;
BUILTIN          = "String" | "Bytes" | "Bool" | "Int" | "Duration" | "Json" ;

component        = "component" , IDENT , "{" , { component_member } , "}" ;
component_member = "kind" , ":" , STRING , ";"
                 | "port" , IDENT , ":" , direction , type_ref , ";"
                 | "operation" , IDENT , "(" , [ params ] , ")" , "->" , type_ref , ";"
                 | "capability" , IDENT , ":" , effect , "on" , qualified_name , ";" ;
direction        = "input" | "output" ;
params           = param , { "," , param } ;
param            = IDENT , ":" , type_ref ;
effect           = "read" | "write" | "execute" | "admin" ;

binding          = "binding" , IDENT , "{" , "from" , ":" , qualified_name , ";" ,
                   "to" , ":" , qualified_name , ";" , "contract" , ":" , STRING , ";" , "}" ;

workflow         = "workflow" , IDENT , "{" , step , { step } , "}" ;
step             = "step" , IDENT , "{" , { step_member } , "}" ;
step_member      = "call" , ":" , qualified_name , ";"
                 | "input" , IDENT , ":" , operand , ";"
                 | "requires" , ":" , "[" , [ qualified_list ] , "]" , ";"
                 | "after" , ":" , "[" , [ identifier_list ] , "]" , ";"
                 | "on_failure" , ":" , "abort" , ";" ;

grant            = "grant" , IDENT , "{" , "principal" , ":" , STRING , ";" , "action" , ":" , effect , ";" ,
                   "resource" , ":" , qualified_name , ";" , "effect" , ":" , grant_effect , ";" , "}" ;
grant_effect     = "allow" | "deny" ;

invariant        = "invariant" , IDENT , "{" , "assert" , ":" , predicate , ";" , "}" ;
predicate        = operand , comparison , operand
                 | "not" , "(" , predicate , ")"
                 | "all" , "(" , predicate_list , ")"
                 | "any" , "(" , predicate_list , ")" ;
comparison       = "==" | "!=" | "<" | "<=" | ">" | ">=" ;
operand          = literal | qualified_name ;
literal          = STRING | INTEGER | DURATION | "true" | "false" ;

qualified_name   = IDENT , { "." , IDENT } ;
qualified_list   = qualified_name , { "," , qualified_name } ;
identifier_list  = IDENT , { "," , IDENT } ;
predicate_list   = predicate , { "," , predicate } ;

IDENT            = ( LETTER | "_" ) , { LETTER | DIGIT | "_" } ;
INTEGER          = [ "-" ] , DIGIT , { DIGIT } ;
DURATION         = INTEGER , ( "ns" | "us" | "ms" | "s" ) ;
STRING           = '"' , { CHARACTER | ESCAPE } , '"' ;
ESCAPE           = "\" , ( '"' | "\" | "n" | "r" | "t" | "u" , HEX , HEX , HEX , HEX ) ;
'''.strip() + "\n"

LANGUAGE = "dnalang.system.v1"
LANGUAGE_SHA256 = hashlib.sha256(GRAMMAR.encode("utf-8")).hexdigest()
BUILTINS = ("String", "Bytes", "Bool", "Int", "Duration", "Json")
EFFECTS = ("read", "write", "execute", "admin")
COMPARISONS = ("==", "!=", "<", "<=", ">", ">=")
MAX_NESTING = 64
_SYMBOLS = ("->", "==", "!=", "<=", ">=", "<", ">", "=", "{", "}", "(", ")", "[", "]", ",", ":", ";", ".")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}


class SystemSyntaxError(ValueError):
    def __init__(self, pos: Pos, message: str):
        self.pos, self.message = pos, message
        super().__init__(f"{pos}: {message}")


# ── tree ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Name:
    parts: Tuple[str, ...]
    pos: Pos

    def __str__(self) -> str:
        return ".".join(self.parts)


@dataclass(frozen=True)
class TypeRef:
    name: str                         # a builtin, a declared type, or "list"
    item: Optional["TypeRef"]         # the element type of a list
    pos: Pos

    def __str__(self) -> str:
        return f"list[{self.item}]" if self.item else self.name


@dataclass(frozen=True)
class Typed:                          # a record field or an operation parameter
    name: str
    type: TypeRef
    pos: Pos


@dataclass(frozen=True)
class TypeDecl:
    name: str
    fields: Tuple[Typed, ...]
    pos: Pos


@dataclass(frozen=True)
class Port:
    name: str
    direction: str
    type: TypeRef
    pos: Pos


@dataclass(frozen=True)
class Operation:
    name: str
    params: Tuple[Typed, ...]
    returns: TypeRef
    pos: Pos


@dataclass(frozen=True)
class Capability:
    name: str
    effect: str
    resource: Name
    pos: Pos


@dataclass(frozen=True)
class Component:
    name: str
    kinds: Tuple[str, ...]            # exactly one, which check_system enforces
    ports: Tuple[Port, ...]
    operations: Tuple[Operation, ...]
    capabilities: Tuple[Capability, ...]
    pos: Pos


@dataclass(frozen=True)
class Binding:
    name: str
    source: Name
    target: Name
    contract: str
    pos: Pos


@dataclass(frozen=True)
class Literal:
    type: str                         # String | Int | Duration | Bool
    value: Union[str, int, Fraction, bool]
    pos: Pos


Operand = Union[Literal, Name]


@dataclass(frozen=True)
class Input:
    name: str
    value: Operand
    pos: Pos


@dataclass(frozen=True)
class Step:
    name: str
    calls: Tuple[Name, ...]           # each of these four must occur once, which check_system enforces
    requires: Tuple[Tuple[Name, ...], ...]
    after: Tuple[Tuple[Name, ...], ...]
    on_failure: Tuple[str, ...]
    inputs: Tuple[Input, ...]
    pos: Pos


@dataclass(frozen=True)
class Workflow:
    name: str
    steps: Tuple[Step, ...]
    pos: Pos


@dataclass(frozen=True)
class Grant:
    name: str
    principal: str
    action: str
    resource: Name
    effect: str
    pos: Pos


@dataclass(frozen=True)
class Compare:
    op: str
    left: Operand
    right: Operand
    pos: Pos


@dataclass(frozen=True)
class Logic:
    op: str                           # not | all | any
    of: Tuple["Predicate", ...]
    pos: Pos


Predicate = Union[Compare, Logic]


@dataclass(frozen=True)
class Invariant:
    name: str
    predicate: Predicate
    pos: Pos


@dataclass(frozen=True)
class System:
    name: str
    types: Tuple[TypeDecl, ...]
    components: Tuple[Component, ...]
    bindings: Tuple[Binding, ...]
    workflows: Tuple[Workflow, ...]
    grants: Tuple[Grant, ...]
    invariants: Tuple[Invariant, ...]
    source_sha256: str                # of the text as given; it is not part of the plan
    pos: Pos


# ── lexer ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Token:
    kind: str                         # IDENT INTEGER DURATION STRING SYM EOF
    text: str
    pos: Pos
    value: Union[str, int, Fraction, None] = None


def _is_ident(ch: str, first: bool = False) -> bool:
    return ch.isascii() and (ch.isalpha() or ch == "_" or (not first and ch.isdigit()))


def _is_digit(ch: str) -> bool:
    return ch.isascii() and ch.isdigit()


def tokenize(src: str) -> List[Token]:
    out: List[Token] = []
    i, line, start, n = 0, 1, 0, len(src)       # `start` is the index of the current line's first character
    while i < n:
        ch, pos = src[i], Pos(line, i - start + 1)
        if ch == "\n":
            i += 1
            line, start = line + 1, i
        elif ch in " \t\r":
            i += 1
        elif src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
        elif src.startswith("/*", i):
            end = src.find("*/", i + 2)
            if end < 0:
                raise SystemSyntaxError(pos, "unterminated block comment")
            if "\n" in src[i:end]:
                line, start = line + src.count("\n", i, end), src.rfind("\n", i, end) + 1
            i = end + 2
        elif ch == '"':
            text, i = _string(src, i, pos)
            out.append(Token("STRING", text, pos, text))
        elif _is_ident(ch, first=True):
            j = i
            while j < n and _is_ident(src[j]):
                j += 1
            out.append(Token("IDENT", src[i:j], pos))
            i = j
        elif _is_digit(ch) or (ch == "-" and i + 1 < n and _is_digit(src[i + 1])):
            j = i + 1
            while j < n and _is_digit(src[j]):
                j += 1
            k = j
            while k < n and _is_ident(src[k]):
                k += 1
            if src[j:j + 1] == "." and _is_digit(src[j + 1:j + 2] or " "):
                raise SystemSyntaxError(pos, "decimal literals are not part of system-v1; write a whole number of a "
                                             "smaller unit, for example 1500ms")
            if j - i > 4000:
                raise SystemSyntaxError(pos, "integer literal is too long")
            unit = src[j:k]
            if not unit:
                out.append(Token("INTEGER", src[i:j], pos, int(src[i:j])))
            elif unit in UNIT_FACTORS_S:
                out.append(Token("DURATION", src[i:k], pos, int(src[i:j]) * UNIT_FACTORS_S[unit]))
            else:
                raise SystemSyntaxError(pos, f"unknown unit '{unit}'; use ns, us, ms or s")
            i = k
        else:
            sym = next((s for s in _SYMBOLS if src.startswith(s, i)), None)
            if sym is None:
                raise SystemSyntaxError(pos, f"unexpected character {ch!r}")
            out.append(Token("SYM", sym, pos))
            i += len(sym)
    out.append(Token("EOF", "", Pos(line, n - start + 1)))
    return out


def _string(src: str, i: int, pos: Pos) -> Tuple[str, int]:
    out: List[str] = []
    i += 1
    while True:
        ch = src[i:i + 1]
        if ch in ("", "\n"):
            raise SystemSyntaxError(pos, "unterminated string")
        if ch == '"':
            break
        if ch != "\\":
            out.append(ch)
            i += 1
        elif src[i + 1:i + 2] in _ESCAPES and src[i + 1:i + 2]:
            out.append(_ESCAPES[src[i + 1]])
            i += 2
        else:
            digits = src[i + 2:i + 6]
            if src[i + 1:i + 2] != "u" or len(digits) != 4 or any(d not in "0123456789abcdefABCDEF" for d in digits):
                raise SystemSyntaxError(pos, f"unknown escape in string: {src[i:i + 2]!r}")
            out.append(chr(int(digits, 16)))
            i += 6
    # two \u escapes may spell one character outside the BMP; half of such a pair is not a character
    text = "".join(out)
    try:
        return text.encode("utf-16", "surrogatepass").decode("utf-16"), i + 1
    except UnicodeDecodeError:
        raise SystemSyntaxError(pos, "string holds half of a surrogate pair") from None


# ── parser ────────────────────────────────────────────────────────────────────

class _Parser:
    """Keywords are matched where the grammar expects one, without regard to case. They are not reserved, so
    a port may be called `input`; only `true` and `false` can never be names."""

    def __init__(self, toks: List[Token]):
        self.toks, self.i, self.depth = toks, 0, 0

    @property
    def cur(self) -> Token:
        return self.toks[self.i]

    def fail(self, want: str) -> SystemSyntaxError:
        t = self.cur
        return SystemSyntaxError(t.pos, f"expected {want}, got {'end of file' if t.kind == 'EOF' else repr(t.text)}")

    def take(self) -> Token:
        self.i += 1
        return self.toks[self.i - 1]

    def at(self, sym: str) -> bool:
        return self.cur.kind == "SYM" and self.cur.text == sym

    def sym(self, *syms: str) -> Token:
        for s in syms:
            if not self.at(s):
                raise self.fail(f"'{s}'")
            t = self.take()
        return t

    def word(self, *words: str) -> str:
        """One of the given keywords, in its canonical spelling."""
        if self.cur.kind != "IDENT" or self.cur.text.lower() not in words:
            raise self.fail(" or ".join(f"'{w}'" for w in words))
        return self.take().text.lower()

    def name(self, what: str = "a name") -> Token:
        if self.cur.kind != "IDENT":
            raise self.fail(what)
        if self.cur.text.lower() in ("true", "false"):
            raise SystemSyntaxError(self.cur.pos, f"'{self.cur.text}' is a value and cannot be a name")
        return self.take()

    def string(self) -> str:
        if self.cur.kind != "STRING":
            raise self.fail("a string")
        return self.take().text

    def nested(self, parse: Callable):
        self.depth += 1
        if self.depth > MAX_NESTING:
            raise SystemSyntaxError(self.cur.pos, f"nested more than {MAX_NESTING} deep")
        try:
            return parse()
        finally:
            self.depth -= 1

    def listed(self, item: Callable) -> tuple:
        out = [item()]
        while self.at(","):
            self.take()
            out.append(item())
        return tuple(out)

    def block(self, item: Callable) -> list:
        self.sym("{")
        out = []
        while not self.at("}"):
            out.append(item())
        self.take()
        return out

    # names, types, operands ---------------------------------------------------
    def qualified(self) -> Name:
        t = self.name()
        parts = [t.text]
        while self.at("."):
            self.take()
            parts.append(self.name().text)
        return Name(tuple(parts), t.pos)

    def simple(self) -> Name:
        t = self.name()
        return Name((t.text,), t.pos)

    def type(self) -> TypeRef:
        t = self.name("a type")
        if t.text.lower() == "list" and self.at("["):
            self.take()
            item = self.nested(self.type)
            self.sym("]")
            return TypeRef("list", item, t.pos)
        return TypeRef(t.text, None, t.pos)

    def typed(self) -> Typed:
        t = self.name()
        self.sym(":")
        return Typed(t.text, self.type(), t.pos)

    def field(self) -> Typed:
        f = self.typed()
        self.sym(";")
        return f

    def operand(self) -> Operand:
        t = self.cur
        if t.kind in ("STRING", "INTEGER", "DURATION"):
            self.take()
            return Literal({"STRING": "String", "INTEGER": "Int", "DURATION": "Duration"}[t.kind], t.value, t.pos)
        if t.kind == "IDENT" and t.text.lower() in ("true", "false"):
            self.take()
            return Literal("Bool", t.text.lower() == "true", t.pos)
        if t.kind != "IDENT":
            raise self.fail("a value or a name")
        return self.qualified()

    def predicate(self) -> Predicate:
        t, after = self.cur, self.toks[min(self.i + 1, len(self.toks) - 1)]
        if t.kind == "IDENT" and t.text.lower() in ("not", "all", "any") and after.kind == "SYM" and after.text == "(":
            op = self.take().text.lower()
            self.take()
            of = self.nested((lambda: (self.predicate(),)) if op == "not" else (lambda: self.listed(self.predicate)))
            self.sym(")")
            return Logic(op, of, t.pos)
        left = self.operand()
        if self.cur.kind != "SYM" or self.cur.text not in COMPARISONS:
            raise self.fail("a comparison")
        op = self.take().text
        return Compare(op, left, self.operand(), t.pos)

    # declarations -------------------------------------------------------------
    def type_decl(self, t: Token) -> TypeDecl:
        self.sym("=")
        fields = self.block(self.field)
        self.sym(";")
        return TypeDecl(t.text, tuple(fields), t.pos)

    def component(self, t: Token) -> Component:
        kinds, ports, operations, capabilities = [], [], [], []

        def member():
            word = self.word("kind", "port", "operation", "capability")
            if word == "kind":
                self.sym(":")
                kinds.append(self.string())
            else:
                m = self.name()
                if word == "port":
                    self.sym(":")
                    ports.append(Port(m.text, self.word("input", "output"), self.type(), m.pos))
                elif word == "operation":
                    self.sym("(")
                    params = () if self.at(")") else self.listed(self.typed)
                    self.sym(")", "->")
                    operations.append(Operation(m.text, params, self.type(), m.pos))
                else:
                    self.sym(":")
                    effect = self.word(*EFFECTS)
                    self.word("on")
                    capabilities.append(Capability(m.text, effect, self.qualified(), m.pos))
            self.sym(";")
        self.block(member)
        return Component(t.text, tuple(kinds), tuple(ports), tuple(operations), tuple(capabilities), t.pos)

    def entry(self, key: str, value: Callable):
        """`key: value;` at the place where the grammar fixes the order of the entries."""
        self.word(key)
        self.sym(":")
        v = value()
        self.sym(";")
        return v

    def binding(self, t: Token) -> Binding:
        self.sym("{")
        b = Binding(t.text, self.entry("from", self.qualified), self.entry("to", self.qualified),
                    self.entry("contract", self.string), t.pos)
        self.sym("}")
        return b

    def grant(self, t: Token) -> Grant:
        self.sym("{")
        g = Grant(t.text, self.entry("principal", self.string), self.entry("action", lambda: self.word(*EFFECTS)),
                  self.entry("resource", self.qualified), self.entry("effect", lambda: self.word("allow", "deny")), t.pos)
        self.sym("}")
        return g

    def invariant(self, t: Token) -> Invariant:
        self.sym("{")
        inv = Invariant(t.text, self.entry("assert", self.predicate), t.pos)
        self.sym("}")
        return inv

    def names(self, item: Callable) -> tuple:
        self.sym("[")
        out = () if self.at("]") else self.listed(item)
        self.sym("]")
        return out

    def step(self) -> Step:
        self.word("step")
        t = self.name()
        calls, requires, after, on_failure, inputs = [], [], [], [], []

        def member():
            word = self.word("call", "input", "requires", "after", "on_failure")
            m = self.name() if word == "input" else None
            self.sym(":")
            if word == "call":
                calls.append(self.qualified())
            elif word == "input":
                inputs.append(Input(m.text, self.operand(), m.pos))
            elif word == "requires":
                requires.append(self.names(self.qualified))
            elif word == "after":
                after.append(self.names(self.simple))
            else:
                on_failure.append(self.word("abort"))
            self.sym(";")
        self.block(member)
        return Step(t.text, tuple(calls), tuple(requires), tuple(after), tuple(on_failure), tuple(inputs), t.pos)

    def workflow(self, t: Token) -> Workflow:
        steps = self.block(self.step)
        if not steps:
            raise SystemSyntaxError(t.pos, f"workflow '{t.text}' has no step")
        return Workflow(t.text, tuple(steps), t.pos)

    def specification(self, source_sha256: str) -> System:
        self.word("system")
        t = self.name()
        self.word("version")
        self.word("v1")
        found: dict = {k: [] for k in ("type", "component", "binding", "workflow", "grant", "invariant")}

        def declaration():
            word = self.word(*found)
            found[word].append((self.type_decl if word == "type" else getattr(self, word))(self.name()))
        self.block(declaration)
        if self.cur.kind != "EOF":
            raise self.fail("end of file")
        return System(t.text, *(tuple(v) for v in found.values()), source_sha256, t.pos)


def parse_system(source: str) -> System:
    try:
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        raise SystemSyntaxError(Pos(1, 1), "source holds half of a surrogate pair") from None
    return _Parser(tokenize(source)).specification(digest)
