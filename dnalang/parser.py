"""Recursive-descent parser for dnalang.

The normative grammar is docs/grammar/dnalang.ebnf; tests/test_grammar_conformance.py holds this
parser and the lexer to it. The summary below is informal.

  organism   := "organism" IDENT "{" (meta | section | gene | kvgene | genome | fitness)* "}"
  meta       := "meta" "{" kv* "}"              section := ("dna" | "metrics") "{" kv* "}"
  kv         := IDENT ":" value ","?            value := STRING | NUMBER | true | false | "[" (value ("," value)*)? "]"
  gene       := "gene" IDENT "(" params? ")" "on" ports "{" stmt* "}"      (circuit gene)
  kvgene     := "gene" IDENT "{" kv* "}"                                    (rule / regulator gene)
                 rule      ⇔ has "condition" (ternary 0/1/#) and "action" (closed DSL)
                 regulator ⇔ has "trigger" and "action", optional "dependencies", "outputs"
  genome     := "genome" "{" (instance | kvgene)* "}"   (kv genes allowed inside for the 2025 dialect)
  params     := param ("," param)*          param := IDENT ":" ("angle"|"duration"|"int")
  ports      := IDENT ("," IDENT)*
  stmt       := gateop args? qubits ";"
              | "wait" "(" expr ")" qubits ";"
              | "echo" "(" IDENT ")" qubits ";"
              | "cleave" IDENT "->" IDENT ";"
              | "barrier" qubits ";"
  args       := "(" expr ("," expr)* ")"
  qubits     := IDENT ("," IDENT)*
  instance   := IDENT args? "@" "[" NUMBER ("," NUMBER)* "]" ";"
  fitness    := "fitness" IDENT ";"?
  expr       := term (("+"|"-") term)*      term := unary (("*"|"/") unary)*
  unary      := "-" unary | primary
  primary    := NUMBER | IDENT | IDENT "(" (expr ("," expr)*)? ")" | "(" expr ")"
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import List, Optional

from . import ast as A
from .lexer import GATE_ALIASES, LexError, Token, tokenize
from .timing import TimingError, parse_number_token_exact

_UNIT = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}

# Language versions a `lang dna X.Y;` pragma may name. A file without a pragma is DEFAULT_VERSION and
# parses exactly as before the pragma existed. Under STRICT_VERSIONS, input that the default version
# accepts with a warning (repeated blocks, keys or fitness; list elements without commas) is an error.
DEFAULT_VERSION = "0.4"
SUPPORTED_VERSIONS = ("0.4", "0.5")
STRICT_VERSIONS = ("0.5",)


class ParseError(Exception):
    pass


class Parser:
    def __init__(self, tokens: List[Token]):
        self.toks = tokens
        self.i = 0
        self.warnings: List[str] = []
        self.version = DEFAULT_VERSION

    def warn(self, tok: Token, code: str, msg: str) -> None:
        if self.version in STRICT_VERSIONS:
            raise ParseError(f"{tok.pos}: {code}: {msg} (an error under 'lang dna {self.version}')")
        self.warnings.append(f"{tok.pos}: {code}: {msg}")

    def pragma(self) -> None:
        """Optional leading `lang dna X.Y;`. `lang` is matched contextually, not as a keyword, so it
        stays usable as an identifier everywhere else."""
        t = self.cur
        if not (t.kind == "IDENT" and t.text.lower() == "lang"):
            return
        self.i += 1
        if not self.kw("dna"):
            self.err("expected 'dna' after 'lang'")
        v = self.cur
        if v.kind != "NUMBER" or not re.fullmatch(r"\d+\.\d+", v.text):
            self.err("expected a language version such as 0.5")
        if v.text not in SUPPORTED_VERSIONS:
            self.err(f"unsupported language version {v.text}; supported: {', '.join(SUPPORTED_VERSIONS)}", v)
        self.i += 1
        self.expect("SYM", ";")
        self.version = v.text

    # --- helpers ----------------------------------------------------------
    @property
    def cur(self) -> Token:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> Token:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def err(self, msg: str, tok: Optional[Token] = None):
        tok = tok or self.cur
        raise ParseError(f"{tok.pos}: {msg} (got {tok.kind} {tok.text!r})")

    def accept(self, kind: str, text: Optional[str] = None) -> Optional[Token]:
        t = self.cur
        if t.kind == kind and (text is None or t.text == text):
            self.i += 1
            return t
        return None

    def expect(self, kind: str, text: Optional[str] = None) -> Token:
        t = self.accept(kind, text)
        if t is None:
            self.err(f"expected {text or kind}")
        return t

    def kw(self, word: str) -> Optional[Token]:
        return self.accept("KEYWORD", word)

    # --- grammar ------------------------------------------------------------
    def organism(self) -> A.Organism:
        self.pragma()
        start = self.cur
        if not self.kw("organism"):
            self.err("expected 'organism'")
        name = self.expect("IDENT").text
        self.expect("SYM", "{")
        meta = {}
        sections = {}
        genes: List[A.Gene] = []
        kv_genes: List[A.KVGene] = []
        genome: List[A.GeneInstance] = []
        plans: List[A.PlanDecl] = []
        fitness = None
        fitness_tok: Optional[Token] = None
        seen_genome = False
        seen_meta = False
        while not self.accept("SYM", "}"):
            if self.cur.kind == "KEYWORD" and self.cur.text == "meta":
                tok = self.cur
                self.i += 1
                if seen_meta:
                    self.warn(tok, "duplicate-meta", "a second 'meta' block replaces the first; "
                                                     "merge them into one block")
                meta = self.meta("'meta' block"); seen_meta = True
            elif self.cur.kind == "KEYWORD" and self.cur.text in ("dna", "metrics"):
                tok = self.cur
                key = self.cur.text
                self.i += 1
                if key in sections:
                    self.warn(tok, "duplicate-section", f"a second '{key}' block replaces the first; "
                                                        "merge them into one block")
                sections[key] = self.meta(f"'{key}' block")
            elif self.kw("gene"):
                if self.peek().kind == "SYM" and self.peek().text == "{":
                    kv_genes.append(self.kvgene())
                else:
                    genes.append(self.gene())
            elif self.kw("genome"):
                if seen_genome:
                    self.err("duplicate genome block")
                genome = self.genome(kv_genes); seen_genome = True
            elif self.kw("fitness"):
                tok = self.expect("IDENT")
                if fitness_tok is not None:
                    self.warn(tok, "duplicate-fitness", f"'fitness {tok.text}' replaces 'fitness "
                                                        f"{fitness_tok.text}' declared at {fitness_tok.pos}")
                fitness, fitness_tok = tok.text, tok
                self.accept("SYM", ";")
            elif self.cur.kind == "IDENT" and self.cur.text.lower() == "plan":
                plans.append(self.plan_decl())
            else:
                self.err("expected meta, gene, genome or fitness")
        if not seen_genome and not kv_genes and not plans:
            raise ParseError(f"{start.pos}: organism '{name}' has no genome block")
        self.expect("EOF")
        return A.Organism(name=name, meta=meta, genes=genes, genome=genome, fitness=fitness,
                          pos=start.pos, kv_genes=kv_genes, sections=sections, plans=plans,
                          parse_warnings=list(self.warnings), lang_version=self.version)

    def plan_decl(self) -> A.PlanDecl:
        """Stage S5 contextual `plan <Name> { step <id> { ... } ... }` declaration."""
        start = self.expect("IDENT")
        name = self.expect("IDENT").text
        self.expect("SYM", "{")
        steps: List[A.PlanStepDecl] = []
        while not self.accept("SYM", "}"):
            if not (self.cur.kind == "IDENT" and self.cur.text.lower() == "step"):
                self.err("expected 'step <id> { ... }' inside plan block")
            stok = self.expect("IDENT")
            step_name_tok = self.accept("IDENT") or self.accept("KEYWORD")
            if step_name_tok is None:
                self.err("expected step identifier after 'step'")
            fields = self.meta(f"step '{step_name_tok.text}'")
            self.accept("SYM", ";")
            steps.append(A.PlanStepDecl(step_name_tok.text, fields, stok.pos))
        return A.PlanDecl(name=name, steps=steps, pos=start.pos)

    def key(self) -> str:
        """A key in a kv block: identifiers and keywords are both allowed (``metrics: [...]``)."""
        t = self.accept("IDENT") or self.accept("KEYWORD")
        if t is None:
            self.err("expected a key")
        return t.text

    def value(self):
        t = self.accept("STRING") or self.accept("NUMBER")
        if t is not None:
            return t.text if t.kind == "STRING" else self._number(t)
        if self.kw("true"):
            return True
        if self.kw("false"):
            return False
        if self.accept("SYM", "["):
            out = []
            while not self.accept("SYM", "]"):
                out.append(self.value())
                if not self.accept("SYM", ",") and not (self.cur.kind == "SYM" and self.cur.text == "]"):
                    self.warn(self.cur, "list-missing-comma",
                              "list elements are not separated by ','; write a comma between them")
            return out
        if self.cur.kind == "IDENT":          # bare word value (legacy files)
            return self.expect("IDENT").text
        self.err("expected a value (string, number, true/false, [list])")

    def kvgene(self) -> A.KVGene:
        pos = self.cur.pos
        name = self.expect("IDENT").text
        return A.KVGene(name, self.meta(f"gene '{name}'"), pos)

    def meta(self, where: str = "block") -> dict:
        """A key-value block. A repeated key keeps its last value, as before, and now warns."""
        self.expect("SYM", "{")
        out = {}
        first_pos = {}
        while not self.accept("SYM", "}"):
            ktok = self.cur
            key = self.key()
            self.expect("SYM", ":")
            if key in out:
                self.warn(ktok, "duplicate-key", f"key '{key}' repeated in {where} (first at "
                                                 f"{first_pos[key]}); the last value is kept")
            else:
                first_pos[key] = ktok.pos
            out[key] = self.value()
            self.accept("SYM", ",")
        return out

    def gene(self) -> A.Gene:
        pos = self.cur.pos
        name = self.expect("IDENT").text
        params: List[A.Param] = []
        self.expect("SYM", "(")
        if not self.accept("SYM", ")"):
            while True:
                p = self.expect("IDENT")
                self.expect("SYM", ":")
                ty = self.cur
                if ty.kind != "KEYWORD" or ty.text not in ("angle", "duration", "int"):
                    self.err("parameter type must be angle, duration or int")
                self.i += 1
                params.append(A.Param(p.text, ty.text, p.pos))
                if self.accept("SYM", ")"):
                    break
                self.expect("SYM", ",")
        if not self.kw("on"):
            self.err("expected 'on' <ports>")
        ports = self.ident_list()
        self.expect("SYM", "{")
        body: List[A.Stmt] = []
        while not self.accept("SYM", "}"):
            body.append(self.stmt())
        return A.Gene(name, params, ports, body, pos)

    def ident_list(self) -> List[str]:
        out = [self.expect("IDENT").text]
        while self.accept("SYM", ","):
            out.append(self.expect("IDENT").text)
        return out

    def stmt(self) -> A.Stmt:
        t = self.cur
        if self.kw("wait"):
            self.expect("SYM", "(")
            d = self.expr()
            self.expect("SYM", ")")
            qs = self.ident_list()
            self.expect("SYM", ";")
            return A.Wait(d, qs, t.pos)
        if self.kw("echo"):
            self.expect("SYM", "(")
            p = self.expect("IDENT").text.upper()
            if p not in ("X", "Y"):
                self.err("echo pulse must be X or Y", t)
            self.expect("SYM", ")")
            qs = self.ident_list()
            self.expect("SYM", ";")
            return A.Echo(p, qs, t.pos)
        if self.kw("cleave"):
            q = self.expect("IDENT").text
            self.expect("ARROW")
            c = self.expect("IDENT").text
            self.expect("SYM", ";")
            return A.Measure(q, c, t.pos)
        if self.kw("barrier"):
            qs = self.ident_list()
            self.expect("SYM", ";")
            return A.Barrier(qs, t.pos)
        if t.kind == "IDENT" and t.text in GATE_ALIASES:
            self.i += 1
            args: List[A.Expr] = []
            if self.accept("SYM", "("):
                if not self.accept("SYM", ")"):
                    while True:
                        args.append(self.expr())
                        if self.accept("SYM", ")"):
                            break
                        self.expect("SYM", ",")
            qs = self.ident_list()
            self.expect("SYM", ";")
            return A.Gate(GATE_ALIASES[t.text], args, qs, t.pos)
        self.err("expected a statement")

    def genome(self, kv_genes: Optional[List[A.KVGene]] = None) -> List[A.GeneInstance]:
        self.expect("SYM", "{")
        out: List[A.GeneInstance] = []
        while not self.accept("SYM", "}"):
            if self.kw("gene"):                      # 2025 dialect: genes declared inside genome
                if kv_genes is None:
                    self.err("gene declarations inside genome are not allowed here")
                kv_genes.append(self.kvgene())
                continue
            t = self.expect("IDENT")
            args: List[A.Expr] = []
            if self.accept("SYM", "("):
                if not self.accept("SYM", ")"):
                    while True:
                        args.append(self.expr())
                        if self.accept("SYM", ")"):
                            break
                        self.expect("SYM", ",")
            self.expect("SYM", "@")
            self.expect("SYM", "[")
            qs = [self._qubit_index()]
            while self.accept("SYM", ","):
                qs.append(self._qubit_index())
            self.expect("SYM", "]")
            self.expect("SYM", ";")
            out.append(A.GeneInstance(t.text, args, qs, t.pos))
        return out

    # --- expressions --------------------------------------------------------
    def expr(self) -> A.Expr:
        left = self.term()
        while self.cur.kind == "SYM" and self.cur.text in "+-":
            op = self.cur; self.i += 1
            left = A.BinOp(op.text, left, self.term(), op.pos)
        return left

    def term(self) -> A.Expr:
        left = self.unary()
        while self.cur.kind == "SYM" and self.cur.text in "*/":
            op = self.cur; self.i += 1
            left = A.BinOp(op.text, left, self.unary(), op.pos)
        return left

    def unary(self) -> A.Expr:
        t = self.cur
        if t.kind == "SYM" and t.text == "-":
            self.i += 1
            return A.BinOp("-", A.Const(0.0, t.pos, exact=Fraction(0, 1), dim="zero"), self.unary(), t.pos)
        return self.primary()

    def primary(self) -> A.Expr:
        t = self.cur
        if t.kind == "NUMBER":
            self.i += 1
            exact_val, dim = self._exact(t)
            return A.Const(float(exact_val), t.pos, exact=exact_val, dim=dim)
        if t.kind == "IDENT":
            self.i += 1
            if self.accept("SYM", "("):
                args: List[A.Expr] = []
                if not self.accept("SYM", ")"):
                    while True:
                        args.append(self.expr())
                        if self.accept("SYM", ")"):
                            break
                        self.expect("SYM", ",")
                return A.Call(t.text, args, t.pos)
            return A.ParamRef(t.text, t.pos)
        if self.accept("SYM", "("):
            e = self.expr()
            self.expect("SYM", ")")
            return e
        self.err("expected an expression")

    # --- literals -----------------------------------------------------------
    def _exact(self, t: Token):
        """Exact value of a NUMBER token; an invalid numeral is a TimingError located at the token."""
        try:
            return parse_number_token_exact(t.text)
        except TimingError as e:
            raise TimingError(f"{t.pos}: {e}") from e

    def _number(self, t: Token) -> float:
        exact_val, _ = self._exact(t)
        return float(exact_val)

    def _int(self, t: Token) -> int:
        exact_val, dim = self._exact(t)
        if dim == "duration" or exact_val.denominator != 1:
            self.err("expected an integer", t)
        return int(exact_val.numerator)

    def _qubit_index(self) -> int:
        neg = self.accept("SYM", "-") is not None
        t = self.expect("NUMBER")
        if self.version in STRICT_VERSIONS and not re.fullmatch(r"[0-9]+", t.text):
            self.err(f"qubit index must be a plain integer under 'lang dna {self.version}'", t)
        val = self._int(t)
        return -val if neg else val


def _declared_version(src: str) -> Optional[str]:
    """The version named by a leading `lang dna X.Y;`, read from the first four tokens only, or None.
    The parser still validates the pragma itself; this only picks the lexing mode."""
    try:
        head = tokenize(src, max_tokens=4)
    except LexError:
        return None
    if (len(head) == 4 and head[0].kind == "IDENT" and head[0].text.lower() == "lang"
            and head[1].kind == "KEYWORD" and head[1].text == "dna" and head[2].kind == "NUMBER"
            and head[3].kind == "SYM" and head[3].text == ";"):
        return head[2].text
    return None


def parse(src: str) -> A.Organism:
    strict = _declared_version(src) in STRICT_VERSIONS
    return Parser(tokenize(src, strict=strict)).organism()


def parse_plan_or_organism(src: str):
    """Parse either a standalone `plan <Name> { ... }` (with optional `lang dna 0.5;`) or an `organism`."""
    strict = _declared_version(src) in STRICT_VERSIONS
    p = Parser(tokenize(src, strict=strict))
    p.pragma()
    if p.cur.kind == "IDENT" and p.cur.text.lower() == "plan":
        decl = p.plan_decl()
        p.expect("EOF")
        return decl
    p.i = 0
    p.warnings.clear()
    p.version = DEFAULT_VERSION
    return p.organism()
