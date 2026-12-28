"""dna::}{::lang — a genome language for evolvable programs.

One grammar, three kinds of gene under one keyword, three lowering targets:
  circuit genes   (parameterised gate sequences)  → Circuit          (qc_ir, Aer/IBM backends)
  rule genes      (ternary condition + action)     → RuleSet          (Learning Classifier Systems)
  regulator genes (trigger + action + wiring)      → RegulatoryGraph  (regulatory-network runtimes)
plus the closed action DSL, the trigger grammar, evolutionary search, and a tamper-evident
run ledger. Runtimes (organism_sim, bridge) consume the targets; the language imports nothing
from them."""
from .parser import parse            # noqa: F401
from .sema import check              # noqa: F401
from .lower import lower, strip_barriers  # noqa: F401
from .qc_ir import Circuit, Op       # noqa: F401
from .timing import (                # noqa: F401
    CompilerContractError,
    IRValidationError,
    QuantizedDelayRecord,
    TimingError,
    TimingResolutionReport,
)
from .ledger import Ledger           # noqa: F401
from .ledger_version import (        # noqa: F401
    CURRENT_VERSION,
    JCS_VERSION,
    JCSLedger,
    LEGACY_VERSION,
    MAX_SAFE_INT,
    SUPPORTED_VERSIONS,
    Checkpoint,
    LedgerIntegrityError,
    UnsupportedVersionError,
    append_receipt,
    append_versioned,
    check_version,
    entry_version,
    jcs_canon,
    jcs_canon_strict,
)
from .lcid import (                  # noqa: F401
    CalibrationSnapshot,
    DDParityReport,
    LCIDCanonicalizationError,
    LCIDReceipt,
    PCIDLoweringReceipt,
    PCIDVerificationError,
    analyze_dd_parity,
    compute_and_verify_lcid,
    exact_angle,
    lcid_of,
    lower_and_verify_pcid,
    project_logical_organism,
    verify_pcid_artifact,
    verify_pcid_manifest,
    verify_pcid_placement,
)
from .pcid_assess import LEVELS as PCID_VERIFICATION_LEVELS  # noqa: F401
from .pcid_assess import PCIDAssessment, assess_pcid, assess_receipt  # noqa: F401
from .quarantine import (            # noqa: F401
    CrossNodeASTFirewall,
    QuarantineASTReceipt,
    QuarantineBatchReport,
    QuarantineError,
    canonicalize_python_ast,
    inspect_quarantine_payload,
    promote_quarantined,
    stage_and_inspect_quarantine_tree,
    triangulate_sync_diff,
)
from .substrate import NodeSubstrateContext, probe_node_substrate  # noqa: F401
from .rules_ir import RuleSet, RegulatoryGraph, lower_rules, lower_regulation, lower_all  # noqa: F401
from .plan_ir import (  # noqa: F401
    PLAN_RECEIPT_SCHEMA,
    SCHEMA as PLAN_IR_SCHEMA,
    AuthorizationReceipt,
    DryRunReport,
    DryRunSentinelViolation,
    DryRunStepReceipt,
    PlanAuthorizationError,
    PlanDryRunReceipt,
    PlanIR,
    PlanStep,
    PlanValidationError,
    StepDenial,
    authorize_plan,
    compile_plan,
    dry_run_plan,
    evaluate_plan_dry_run,
    lower_plan,
    lower_plan_decl,
    lower_plans,
)
from .action_dsl import parse_sexpr, to_sexpr, validate, Interpreter, Context, run_action  # noqa: F401
from .regulation import Trigger      # noqa: F401
from .semantics import Trace, execute_rule, match_set, run_regulation  # noqa: F401

__version__ = "0.4.0"

from .seq_ops import (  # noqa: F401
    ACTIVE_SUBSTRATE,
    BinarySeqOpNode,
    CodonOp,
    DnaLangLowerer,
    DnaTypeError,
    EpigeneticMaskNode,
    GateMnemonic,
    GeneNode,
    LoweringConfig,
    MultiTypedDispatcher,
    OpKind,
    QuantumCircuitIR,
    QuantumStateNode,
    SubstrateProfile,
    TranscriptSeqNode,
    probe_substrate,
)
