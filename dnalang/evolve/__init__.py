"""Evolutionary compilation package for DNA-Lang.

Re-exports typed `GenomeIR`, domain-aware mutations, NSGA-II Pareto evolution, and verified
hardware inheritance without importing optional NumPy-backed `surrogate` modules eagerly,
preserving `dnalang` lightweight-core invariants.
"""
from __future__ import annotations

from .genome_ir import (
    MUTATION_OPERATORS,
    SCHEMA,
    Allele,
    EvolutionResult,
    GateGene,
    GenomeIR,
    IdleDDGene,
    MutationContract,
    MutationRecord,
    PreserveMode,
    SensingProbeGene,
    SyndromeScheduleGene,
    TreeTopologyGene,
    allele_from_dict,
    crossover_genomes,
    evaluate_genome_objectives,
    evolve_pareto_population,
    inherit_verified_genome,
    mutate_genome,
    nsga2_pareto_front,
    nsga2_sort_and_crowding,
    validate_genome_contract,
    verify_genome_semantics,
)

__all__ = [
    "Allele",
    "EvolutionResult",
    "GateGene",
    "GenomeIR",
    "IdleDDGene",
    "MUTATION_OPERATORS",
    "MutationContract",
    "MutationRecord",
    "PreserveMode",
    "SCHEMA",
    "SensingProbeGene",
    "SyndromeScheduleGene",
    "TreeTopologyGene",
    "allele_from_dict",
    "crossover_genomes",
    "evaluate_genome_objectives",
    "evolve_pareto_population",
    "inherit_verified_genome",
    "mutate_genome",
    "nsga2_pareto_front",
    "nsga2_sort_and_crowding",
    "validate_genome_contract",
    "verify_genome_semantics",
]
