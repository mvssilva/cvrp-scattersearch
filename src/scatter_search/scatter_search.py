from collections import Counter
from dataclasses import dataclass, field
import random
import time
from typing import Dict, List, Optional, Set, Tuple

from src.cvrp.models import CVRPInstance, Solution
from src.scatter_search.combination import combine_pair
from src.scatter_search.diversification import (
    generate_diverse_population,
    generate_rebuild_pool,
)
from src.scatter_search.improvement import improve_solution
from src.scatter_search.refset import EdgeSet, RefSet
from src.scatter_search.subset_generation import SubsetGenerator


@dataclass(frozen=True)
class ScatterSearchConfig:
    """Configuração de hiperparâmetros e critérios de parada do Scatter Search."""
    proportion: float = 1.00
    bidirectional: bool = True
    b: int = 16
    b1_ratio: float = 0.3
    group_priority: Tuple[str, ...] = ("QQ", "QD", "DD")
    symmetric_combination: bool = True

    # Reconstrução do RefSet (Laguna & Martí, 2003)
    destroy_rate: float = 0.50
    freq_alpha: float = 0.35
    rebuild_pool_mult: int = 2

    # Critérios de parada (None desativa o critério)
    max_iterations: Optional[int] = None
    max_no_improve_iterations: Optional[int] = None
    max_rebuilds: Optional[int] = 36
    max_no_improve_rebuilds: Optional[int] = 12
    time_limit: Optional[float] = 180.0
    target_cost: Optional[int] = None  # Usado exclusivamente em experimentos TTT-plot
    seed: int = 42


@dataclass
class ScatterSearchResult:
    """Métricas, solução final e histórico por iteração do Scatter Search."""
    best_solution: Optional[Solution]
    best_cost: int
    init_best_cost: int
    elapsed_time: float
    iterations: int
    rebuilds_done: int
    pairs_evaluated: int
    children_evaluated: int
    accepted_by_group: Dict[str, int] = field(default_factory=dict)
    stop_reason: str = "converged"
    # Lista de (iteration, best_cost, elapsed_time, rebuilds_done)
    history: List[Tuple[int, int, float, int]] = field(default_factory=list)


def run_scatter_search(
    instance: CVRPInstance,
    config: ScatterSearchConfig = ScatterSearchConfig(),
    verbose: bool = False,
) -> ScatterSearchResult:
    t_start = time.perf_counter()
    rng = random.Random(config.seed)

    def time_exceeded() -> bool:
        return config.time_limit is not None and (time.perf_counter() - t_start) >= config.time_limit

    def hits_target(cost: int) -> bool:
        return config.target_cost is not None and cost <= config.target_cost

    # ------------------------------------------------------------------
    # Fase Inicial: M1 (Diversificação) + M2 (Reparo + VND)
    # ------------------------------------------------------------------
    raw_pop = generate_diverse_population(
        instance,
        proportion=config.proportion,
        bidirectional=config.bidirectional,
        verbose=False,
    )

    feasible_pop: List[Solution] = []
    stop_reason = "converged"

    for raw_sol in raw_pop:
        if time_exceeded():
            stop_reason = "time_limit"
            break
        improved = improve_solution(raw_sol, instance, verbose=False)
        if improved.is_feasible(instance):
            feasible_pop.append(improved)
            if hits_target(improved.total_cost):
                stop_reason = "target_reached"
                break

    if not feasible_pop:
        return ScatterSearchResult(
            best_solution=None,
            best_cost=-1,
            init_best_cost=-1,
            elapsed_time=time.perf_counter() - t_start,
            iterations=0,
            rebuilds_done=0,
            pairs_evaluated=0,
            children_evaluated=0,
            accepted_by_group={"QQ": 0, "QD": 0, "DD": 0},
            stop_reason=stop_reason,
            history=[],
        )

    # ------------------------------------------------------------------
    # Método 3: Construção do RefSet + Memória de Longo Prazo
    # ------------------------------------------------------------------
    refset = RefSet(b=config.b, b1_ratio=config.b1_ratio)
    refset.build(feasible_pop, verbose=verbose)

    init_best_cost = refset.best.solution.total_cost
    best_global_cost = init_best_cost
    best_before_cycle = init_best_cost

    edge_freq: Counter = Counter()
    historical_sigs: Set[EdgeSet] = set()

    def record_refset_memory() -> None:
        for entry in refset.entries:
            historical_sigs.add(entry.edges)
            edge_freq.update(entry.edges)

    record_refset_memory()

    subset_gen = SubsetGenerator(group_priority=config.group_priority)

    iterations = 0
    no_improve_iterations = 0
    rebuilds_done = 0
    no_improve_rebuilds = 0
    pairs_evaluated = 0
    children_evaluated = 0
    accepted_by_group: Dict[str, int] = {"QQ": 0, "QD": 0, "DD": 0}
    history: List[Tuple[int, int, float, int]] = []

    if hits_target(best_global_cost):
        stop_reason = "target_reached"

    # ------------------------------------------------------------------
    # Loop Principal: M4 -> M5 -> M2 -> M3 + RefSet Rebuilding
    # ------------------------------------------------------------------
    while stop_reason not in ("time_limit", "target_reached"):
        if time_exceeded():
            stop_reason = "time_limit"
            break

        pairs = subset_gen.generate(refset, verbose=verbose)

        if not pairs:
            if rebuilds_done > 0:
                if refset.best.solution.total_cost < best_before_cycle:
                    no_improve_rebuilds = 0
                else:
                    no_improve_rebuilds += 1

            if config.max_rebuilds is not None and config.max_rebuilds <= 0:
                stop_reason = "converged"
                break
            if (
                config.max_no_improve_rebuilds is not None
                and no_improve_rebuilds >= config.max_no_improve_rebuilds
            ):
                stop_reason = "stagnation"
                break
            if config.max_rebuilds is not None and rebuilds_done >= config.max_rebuilds:
                stop_reason = "max_rebuilds"
                break

            best_before_cycle = refset.best.solution.total_cost
            record_refset_memory()

            elites = [e.solution for e in refset.entries[: refset.b1]]
            raw_rebuild = generate_rebuild_pool(
                elite_solutions=elites,
                instance=instance,
                edge_freq=edge_freq,
                pool_size=max(config.b, config.rebuild_pool_mult * config.b),
                destroy_rate=config.destroy_rate,
                freq_alpha=config.freq_alpha,
                rng=rng,
            )

            improved_rebuild: List[Solution] = []
            for cand in raw_rebuild:
                if time_exceeded():
                    stop_reason = "time_limit"
                    break
                imp = improve_solution(cand, instance, verbose=False)
                if imp.is_feasible(instance):
                    improved_rebuild.append(imp)
                    if hits_target(imp.total_cost):
                        refset.try_add(imp)
                        best_global_cost = refset.best.solution.total_cost
                        stop_reason = "target_reached"
                        break

            if stop_reason in ("time_limit", "target_reached"):
                break

            added, _ = refset.rebuild(
                improved_rebuild,
                exclude_signatures=historical_sigs,
                verbose=verbose,
            )
            if added == 0:
                stop_reason = "converged"
                break

            if refset.best.solution.total_cost < best_global_cost:
                best_global_cost = refset.best.solution.total_cost
                no_improve_iterations = 0

            record_refset_memory()
            rebuilds_done += 1
            continue

        iterations += 1
        candidates: List[Tuple[Solution, str]] = []

        for pair in pairs:
            if time_exceeded():
                stop_reason = "time_limit"
                break

            pairs_evaluated += 1
            children = combine_pair(
                pair,
                instance,
                symmetric=config.symmetric_combination,
            )

            for child in children:
                if time_exceeded():
                    stop_reason = "time_limit"
                    break

                children_evaluated += 1
                improved = improve_solution(child, instance, verbose=False)
                if improved.is_feasible(instance):
                    candidates.append((improved, pair.group))
                    if hits_target(improved.total_cost):
                        if refset.try_add(improved):
                            accepted_by_group[pair.group] += 1
                        best_global_cost = refset.best.solution.total_cost
                        stop_reason = "target_reached"
                        break

            if stop_reason in ("time_limit", "target_reached"):
                break

        if stop_reason == "target_reached":
            history.append((iterations, best_global_cost, time.perf_counter() - t_start, rebuilds_done))
            break
        if stop_reason == "time_limit":
            break

        # Atualização estática do RefSet
        candidates.sort(key=lambda item: item[0].total_cost)
        accepted_iter = 0
        for cand_sol, group in candidates:
            if refset.try_add(cand_sol):
                accepted_iter += 1
                accepted_by_group[group] += 1

        if accepted_iter > 0:
            record_refset_memory()

        if refset.best.solution.total_cost < best_global_cost:
            best_global_cost = refset.best.solution.total_cost
            no_improve_iterations = 0
        else:
            no_improve_iterations += 1

        history.append((iterations, best_global_cost, time.perf_counter() - t_start, rebuilds_done))

        if verbose:
            print(
                f"  [Iter {iterations:3d} | SemMel {no_improve_iterations:2d} | Reb {rebuilds_done:2d}] "
                f"pares={len(pairs):3d} | aceitos={accepted_iter:2d} | melhor={best_global_cost}"
            )

        if config.max_iterations is not None and iterations >= config.max_iterations:
            stop_reason = "max_iterations"
            break
        if (
            config.max_no_improve_iterations is not None
            and no_improve_iterations >= config.max_no_improve_iterations
        ):
            stop_reason = "stagnation_iter"
            break

    best_sol = refset.best.solution.copy()
    elapsed = time.perf_counter() - t_start

    return ScatterSearchResult(
        best_solution=best_sol,
        best_cost=best_sol.total_cost,
        init_best_cost=init_best_cost,
        elapsed_time=elapsed,
        iterations=iterations,
        rebuilds_done=rebuilds_done,
        pairs_evaluated=pairs_evaluated,
        children_evaluated=children_evaluated,
        accepted_by_group=accepted_by_group,
        stop_reason=stop_reason,
        history=history,
    )