# system-v1: specifications, plans and dry runs

Status: first version, additive. It is a language of its own, in `dnalang/system_v1`, and shares no syntax with
organisms: `dnalang.parse` does not read it and nothing about organism parsing, lowering or hashing changed.

A specification says what a system is made of, what its workflows call, who may do what, and what must hold. It
compiles to a plan. **This package cannot execute a plan.** Its one adapter is a local dry run, whose receipts say
`SIMULATED`, `hardware: false` and `executed: false`. A plan hash, an authorization or a receipt is evidence of what
was decided from which inputs. None of them is permission to execute anything.

```
dnalang system check   FILE
dnalang system plan    FILE [--contract ID=PATH]
dnalang system dry-run FILE --principal NAME [--facts FACTS.json] [--fail WORKFLOW.STEP]
```

`examples/system_v1/replication_audit.system` is a complete example. The grammar is
[`grammar/system-v1.ebnf`](grammar/system-v1.ebnf).

| step | function | gives |
|---|---|---|
| 1 | `parse_system(source)` | a tree, or `SystemSyntaxError` with `line:col` |
| 2 | `check_system(tree)` | a typed system, or every diagnostic with its position |
| 3 | `lower_system(typed)` | a `Plan`: canonical bytes and their sha256 |
| 4 | `authorize(plan, principal, facts=, grants=, authenticate=, mode=)` | an `Authorization`: allow or deny, with reasons |
| 5 | `prepare(plan, authorization, adapter)` | a `PreparedPlan`, or `Rejected` with a code |
| 6 | `dry_run(prepared, adapter)` | a `Receipt`, or `SentinelViolation` |

Steps 1 to 4 are functions of their arguments: no files, clock, network or environment.

## Static rules

- **Names.** Identifiers are case-sensitive. Names are unique among declarations of the same kind, among the ports,
  operations and capabilities of one component together, and among the steps of one workflow. Order of declaration
  does not matter.
- **Types.** `String Bytes Bool Int Duration Json`, `list[T]`, and records. Records are nominal. There are no implicit
  conversions, and `list[T]` is invariant. A record may hold itself only through a list. There are no literals of
  type `Bytes` or `Json`, and no decimal literals.
- **Components** have exactly one `kind`. A capability is `on` a port or operation of its own component.
- **Bindings** go from an output port to an input port of the same type and name a contract.
- **Steps** have exactly one each of `call`, `requires`, `after` and `on_failure`. Inputs match the operation's
  parameters by name and type, with none missing or extra. An input may be a literal, the output of a step
  (`load`), or a field of it (`load.shots`), and that step must be one this step runs after, directly or not.
  `after` must not form a cycle.
- **Capabilities.** A step must require every capability declared on the operation it calls. Without this rule a step
  could write `requires: []` and need no grant.
- **Grants** name a capability, and their action must be that capability's effect.
- **Invariants** compare literals and facts. A name in an invariant is a fact supplied when the plan is authorized.
  `<`, `<=`, `>` and `>=` are for `Int` and `Duration`.

## The plan: `dnalang.plan.v1`

A plan is RFC 8785 canonical JSON made by the `rfc8785` package, and its identity is the sha256 of those bytes.
Declarations are sorted by id, `requires` and `after` are sorted sets, integers are decimal strings, and durations
are reduced fractions of a second. So declaration order, layout, comments, keyword case and the unit a duration
is written in do not change the hash. The order of an operation's parameters and of the parts of a predicate is kept.

`source` holds the digest of the grammar and of the plan's own declarations. The digest of the *source text* is on the
`Plan` object as `source_text_sha256` and is not in the plan, because it changes with a comment and the plan must not.
A contract is bound by the digest of its string, and also of its document when the caller passes the bytes.
`verification` claims only `STATIC_CHECKS_PASSED`; invariants are `NOT_EVALUATED` in a plan.

The package version is not in the plan. Authorizations and receipts carry it, so they change with a release and the
plan does not.

## Authorization

The default is deny. A plan is allowed when every capability its steps require has a matching allow, nothing matching
denies it, and every invariant is true. A match needs the same principal, action, capability, resource and plan hash.

| mode | an allow may come from | a deny may come from |
|---|---|---|
| `dry_run` (default) | the specification, or an authenticated external grant | either |
| `governed` | an authenticated external grant | either |

`ExternalGrant` is bound to one plan hash. This package does not know how to authenticate one: the caller passes
`authenticate`, and only a result of exactly `True` counts. A malformed or unauthenticated grant denies the whole
request.

Facts are `str`, `int`, `bool`, `bytes` or `Fraction` (seconds). If any fact an invariant mentions is missing or has another
type, the whole invariant is `INDETERMINATE`, even where the other half of an `any(...)` is true, and the plan is denied.

| code | meaning |
|---|---|
| `ALLOWED` | every capability is granted, nothing denies one, every invariant is true |
| `PRINCIPAL_MISSING` | no principal was named |
| `PLAN_HAS_NO_STEPS` | the plan asks for nothing |
| `CALL_HAS_NO_CAPABILITY` | a step calls an operation with no capability on it, so no grant could cover it |
| `GRANT_MISSING` | no grant covers a required capability |
| `GRANT_FOR_OTHER_PLAN` | the only matching grant is bound to another plan hash |
| `GRANT_DENIED` | a matching grant denies a required capability |
| `GRANT_MALFORMED` | an external grant lacks a field or has one of the wrong type |
| `GRANT_UNAUTHENTICATED` | the caller's authenticator did not confirm an external grant |
| `FACTS_MALFORMED` | the facts are not a mapping |
| `INVARIANT_FALSE` | an invariant does not hold |
| `INVARIANT_INDETERMINATE` | an invariant needs a fact that is missing or mistyped |

## Dry run

Steps run in dependency order, with ties taken in name order. When a simulated call fails, every step that depends on it,
directly or not, is `SKIPPED`; steps that do not depend on it still run, and the workflow is `ABORTED`. Receipts hold no
time and no random value.

While an adapter runs, a Python audit hook refuses every event that is not on a short list of pure computation, on
that thread: opening files, sockets, processes, threads, SQLite, `ctypes` and the rest. A refused event means no
receipt, even if the adapter hides the error. The hook does not see native code that makes its own system calls,
writes to a descriptor that is already open, or clocks being read. Python cannot remove an audit hook, so one inert hook stays in a
process that has made a dry run. Python before 3.12 reports no event when a thread starts, so there the first dry run also
wraps `_thread.start_new_thread` to report one.

## Not in this version

Executing anything, retries, compensation, other values of `on_failure`, adaptation, and adapters for databases,
clouds or hardware. Each needs its own contract and its own approval.
