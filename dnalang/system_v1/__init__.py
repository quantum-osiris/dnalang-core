"""system-v1: a small declarative language for systems, beside the organism language.

A specification names components, their typed ports, operations and capabilities, the workflows that call
them, who may do what, and what must hold. It compiles to a plan. Nothing here executes a plan: the only
adapter is a local dry run whose receipts say SIMULATED.

    parse_system(source)            -> System                 or SystemSyntaxError
    check_system(system)            -> CheckResult(typed | diagnostics)
    lower_system(typed)             -> Plan                    canonical RFC 8785 bytes and their sha256
    authorize(plan, principal, ...) -> Authorization           allow or deny, with reason codes
    prepare(plan, authorization)    -> PreparedPlan            or Rejected
    dry_run(prepared)               -> Receipt                 SIMULATED, hardware false, executed false

The first four are pure functions of their arguments. docs/SYSTEM_V1.md is the reference."""
from .authorize import Authorization, ExternalGrant, authorize  # noqa: F401
from .check import CheckResult, Diagnostic, TypedSystem, check_system  # noqa: F401
from .dryrun import (  # noqa: F401
    LocalDryRunAdapter,
    PreparedPlan,
    Receipt,
    Rejected,
    SentinelViolation,
    dry_run,
    prepare,
)
from .plan import Plan, lower_system  # noqa: F401
from .syntax import System, SystemSyntaxError, parse_system  # noqa: F401


def compile_system(source: str, **kw) -> Plan:
    """Parse, check and lower in one step. Raises SystemSyntaxError, or ValueError listing every diagnostic."""
    result = check_system(parse_system(source))
    if result.typed is None:
        raise ValueError("\n".join(map(str, result.diagnostics)))
    return lower_system(result.typed, **kw)
