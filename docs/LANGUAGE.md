# dna::}{::lang — language reference (v0.2)

A genome language for evolvable programs. An **organism** is a set of **genes** plus the
blocks that instantiate and score them. One keyword, `gene`, declares three kinds of gene,
told apart by their form; an organism may mix them. Each kind lowers to its own target.

| kind | form | lowers to | consumed by |
|---|---|---|---|
| circuit gene | `gene NAME(params) on ports { stmts }` | `Circuit` (gates, delays, echoes, measurements) | Aer / IBM backends, GA over DD sequences |
| rule gene | `gene NAME { condition: "0/1/#…", action: "(…)" }` | `RuleSet` (fixed register width) | Learning Classifier Systems (`organism_sim`) |
| regulator gene | `gene NAME { trigger: "…", action: "(…)", dependencies: […], outputs: […] }` | `RegulatoryGraph` (topological order) | regulatory-network runtimes (`organism_sim.grn`) |

Every target has a canonical JSON form and a SHA-256, so a compiled organism is citable by
hash exactly like a circuit.

## Grammar (EBNF)

This is a summary. The normative grammar, with the lexical rules and the open ambiguities, is
[`docs/grammar/dnalang.ebnf`](grammar/dnalang.ebnf); `tests/test_grammar_conformance.py` checks the
lexer and parser against it.

```
organism   := "organism" IDENT "{" (meta | section | gene | kvgene | genome | fitness)* "}"
meta       := "meta" "{" kv* "}"
section    := ("dna" | "metrics") "{" kv* "}"        // kept verbatim in Organism.sections
kv         := IDENT ":" value ","?
value      := STRING | NUMBER | "true" | "false" | "[" (value ("," value)*)? "]" | IDENT

gene       := "gene" IDENT "(" params? ")" "on" ports "{" stmt* "}"
params     := param ("," param)*      param := IDENT ":" ("angle" | "duration" | "int")
ports      := IDENT ("," IDENT)*
stmt       := gateop args? qubits ";" | "wait" "(" expr ")" qubits ";"
            | "echo" "(" IDENT ")" qubits ";" | "cleave" IDENT "->" IDENT ";" | "barrier" qubits ";"
args       := "(" expr ("," expr)* ")"       qubits := IDENT ("," IDENT)*

kvgene     := "gene" IDENT "{" kv* "}"

genome     := "genome" "{" (instance | kvgene)* "}"   // kv genes allowed inside (2025 dialect)
instance   := IDENT args? "@" "[" NUMBER ("," NUMBER)* "]" ";"
fitness    := "fitness" IDENT ";"?

expr       := term (("+"|"-") term)*   term := unary (("*"|"/") unary)*   unary := "-" unary | primary
primary    := NUMBER | IDENT | IDENT "(" (expr ("," expr)*)? ")" | "(" expr ")"
```

Keywords are case-insensitive (`ORGANISM … GENOME { GENE … }` is accepted); identifiers are
case-sensitive. Comments: `//` and `/* */`. Numbers may carry duration units `ns us ms s`.
Gate spellings: `helix`=h, `bond`=cx, `twist`=rz, `fold`=ry, `splice`=rx, plus the plain names.

## Language version

A file may start with `lang dna 0.5;`. Without it a file is version 0.4 and parses exactly as
before. Under 0.5, input that 0.4 accepts with a warning is an error: a second `meta`, `dna` or
`metrics` block, a repeated key in a block or key-value gene, a second `fitness`, and list
elements without commas. Version 0.5 also lexes strictly: identifiers and numbers must be ASCII
(look-alike letters from other scripts are rejected), strings accept the escapes `\"` `\\` `\n`
`\r` `\t` `\uXXXX`, and a qubit index must be a plain integer (`1`, not `1.0`). Strings and
comments may still contain any character. `lang` is not a keyword; it is recognized only at the
start of a file.

Under 0.5, regulator triggers also keep the case of names: `on_signal Sig` listens for `Sig`
(0.4 lower-cases it to `sig`, which an emitted `Sig` never matches) and `after g0` refers to
gene `g0` exactly. In a 0.4 file `after g0` refers to `G0` if a regulator has that id, as it always
did, and to `g0` otherwise; if both exist, `check` warns. Trigger keywords and `when` metrics stay
case-insensitive. The lowered `RegulatoryGraph` records this as `case_sensitive_names: true`;
graphs from 0.4 files serialise and hash exactly as before.

## Key-value gene fields

| field | rule | regulator | meaning |
|---|---|---|---|
| `id` | opt | opt | stable identifier (default `G<index>`); referenced by `after` and `dependencies` |
| `condition` | **req** | — | ternary string over `0 1 #`; all rules in an organism share one width |
| `action` | **req** | **req** | a program in the closed action DSL (below) |
| `trigger` | — | **req** | when the gene is expressed (grammar below) |
| `dependencies` | — | opt | gene ids whose outputs must be on the signal board this tick; acyclic |
| `outputs` | — | opt | signal names placed on the board when expressed |
| `expression` | opt | opt | initial strength (rules) / weight (regulators), default 1.0 |
| `cluster` | opt | opt | grouping used by crossover |

Unknown fields are preserved on the AST (`KVGene.fields`) and ignored by lowering.

## Action DSL (closed)

```
statements   (emit SYM) (set VAR EXPR) (send TARGET SYM) (sever TARGET) (route TARGET)
             (adjust PARAM DELTA) (if EXPR THEN [ELSE]) (seq S ...)
expressions  literal | (reg I) | (var NAME) | (last) | (not E) | (eq A B) | (and E...) | (or E...) | (add E...)
```

`validate` rejects any other op, a wrong number of operands, and an operand of the wrong kind,
and says where in the action it is. A `THEN`, `ELSE` or `S` is a statement; `VAR`, `TARGET`, `PARAM`
and `NAME` are bare names; `DELTA` is a number and `I` a whole number; an operand of `add` is a number
or an expression, not a bare symbol. So every learned or evolved action is enumerable and
inspectable, and one that validates cannot fail for a missing operand. (Up to 0.4.0 only the op
was checked: `(emit)` validated and then failed when it ran, and extra operands were ignored.) The interpreter is a tree-walk under a hard step budget (default 64) and has no
effects beyond the `Context` it is handed (emits, sends, severs, routes, adjusts, vars).
`TARGET` may be `*` (every current route). Runtimes give `adjust` parameters meaning
(`organism_sim`: `inject`, `explore`, `cusum_reset`, `compact`).

## Trigger grammar (regulator genes)

```
on_genesis | continuous | on_error | after <gene_id> | on_signal <name>
| when <metric> (< | <= | > | >= | ==) <number>
```

Evaluation each tick: `on_genesis` fires at tick 1; `after G` when `G` was expressed the
previous tick; `on_signal s` when `s` is on the board; `when` compares a runtime metric.
A `when` trigger whose metric the runtime does not supply does not fire.
Metrics are runtime-defined; `meta { metrics: [...] }` declares them so `check` can warn on
typos. Expression order is the topological order of `dependencies`; cycles are errors.
The full tick rule, including when signals become visible and what a failing action does, is
in [SEMANTICS.md](SEMANTICS.md); `dnalang simulate` runs it.

## Static checks (`dnalang check`)

Circuit genes: genome references, arity, port binding, distinct qubits, unique cbits, DD
parity (even echo counts per port, warning `dd-parity`). Key-value genes: unique ids,
ternary conditions of one width, valid DSL actions, valid triggers, known dependency and
`after` targets, acyclic dependencies, declared metrics (warning).

`dnalang check FILE --invariance` (needs `.[sym]`) adds a symbolic audit before any sweep: every
`angle` argument is kept exact, the noiseless statevector is computed in SymPy, and each
measured-outcome probability is differentiated by the parameter. A parameter with dP/dθ ≡ 0 for
every outcome is reported as `invariant` (exit 1): sweeping it measures nothing on any device. The
verdict also has to hold for the float64 angles the circuit is lowered to. `t + 0.3 - 0.1 - 0.2 - t` is
exactly 0, but lowers to -0.125 rad at t = 1e15, so it is reported as `undetermined` (exit 2) with the
θ at which the outcomes move. The audit does not change what lowering emits. A
parameter shared by several instances is audited tied and per instance. Duration and int
parameters are listed as not audited (a delay is the identity without noise); circuits over
`--max-qubits` (default 8) or with mid-circuit measurement are not audited (exit 2).

## CLI

```
dnalang parse | check | types | lower | qasm | run | rules | regulation | ir FILE     dnalang verify-ledger PATH
dnalang simulate FILE --metrics SERIES.json [--ticks N] [--step-budget N] [--missing-metrics deny|zero]
dnalang check FILE --invariance [--max-qubits N]
dnalang system check | plan | dry-run FILE          (a separate language: see SYSTEM_V1.md)
```

`ir` prints every target the organism supports with its hash. `types` prints the typed AST and
names any violated typing rule (see [TYPING.md](TYPING.md)). What the language does **not**
do: it defines what a rule or regulator gene does in one tick ([SEMANTICS.md](SEMANTICS.md)),
but metrics, the meaning of `adjust` parameters, rule selection and learning belong to the
consumer (`organism_sim`) — and it does not accept the prose/pseudo-code blocks found in
some 2025 files (`LIFECYCLE { while (...) {...} }`); those are outside the language.
