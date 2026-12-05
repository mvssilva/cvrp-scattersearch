from pathlib import Path
import re
import time
from collections import defaultdict

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPLIB_BKS, Solution
from src.scatter_search.diversification import generate_diverse_population
from src.scatter_search.improvement import (
    improve_solution,
    repair_solution,
    vnd_local_search,
)


def _edge_signature(sol: Solution) -> frozenset:
    """Assinatura canônica por arestas não-direcionadas (ignora sentido da rota)."""
    return frozenset((min(u, v), max(u, v)) for u, v in sol.get_arcs())


def _natural_sort_key(path: Path):
    """Ordena corretamente A-n32-k5 < A-n80-k10 e F-n45-k4 < F-n135-k7."""
    match = re.match(r"([A-Za-z]+)-n(\d+)-k(\d+)", path.stem)
    if match:
        return (match.group(1), int(match.group(2)), int(match.group(3)))
    return (path.stem, 0, 0)


def trace_single_instance(path: str, prop: float = 0.5, bidirectional: bool = True) -> None:
    """Inspeção passo a passo em uma única instância usando o entrypoint completo."""
    inst = read_vrp_instance(path)
    bks = CVRPLIB_BKS[inst.name]
    raw_sol = generate_diverse_population(
        inst, proportion=prop, bidirectional=bidirectional
    )[0]

    print(f"=== TRACE DETALHADO: {inst.name} (BKS={bks}) ===")
    print(f"Bruta (Método 1): custo={raw_sol.total_cost} | rotas={len(raw_sol.routes)}/{inst.num_vehicles}")

    improved = improve_solution(raw_sol, inst, verbose=True)
    inc_cost = improved.total_cost
    exact_cost = improved.evaluate(inst)
    gap = (exact_cost - bks) / bks * 100

    print(
        f"Final: custo={exact_cost} (Gap={gap:.2f}%) | "
        f"Auditoria: inc={inc_cost} == exato={exact_cost} ({inc_cost == exact_cost}) | "
        f"viável={improved.is_feasible(inst)}\n"
    )


def benchmark_all_instances(prop: float = 0.5, bidirectional: bool = True) -> None:
    """Avalia Método 1 + Reparo + VND em todas as instâncias de data/raw."""
    vrp_files = sorted(Path("data/raw").rglob("*.vrp"), key=_natural_sort_key)
    if not vrp_files:
        print("Nenhum arquivo .vrp encontrado em data/raw/")
        return

    header = (
        f"{'Instância':<11} | {'BKS':>4} | {'Viav/P':>7} | {'Uniq':>4} | "
        f"{'Init':>5} {'GapI%':>6} | {'VND':>5} {'GapV%':>6} | "
        f"{'Ganho':>6} | {'Tempo':>6} | {'Audit':<5}"
    )
    print(f"=== BENCHMARK MÉTODO 2 (VND) | {len(vrp_files)} INSTÂNCIAS | prop={prop} | bidir={bidirectional} ===")
    print(header)
    print("-" * len(header))

    results = []
    by_set = defaultdict(list)
    total_audit_errors = 0
    t_global_start = time.perf_counter()

    for path in vrp_files:
        inst = read_vrp_instance(path)
        bks = CVRPLIB_BKS.get(inst.name, 0)
        set_name = inst.name.split("-")[0]

        t0 = time.perf_counter()

        # 1. Diversificação + Fase 1 (Reparo)
        raw_pop = generate_diverse_population(
            inst, proportion=prop, bidirectional=bidirectional
        )
        repaired_pop = [repair_solution(s, inst) for s in raw_pop]
        feasible_pop = [s for s in repaired_pop if s.is_feasible(inst)]

        if not feasible_pop:
            elapsed = time.perf_counter() - t0
            print(f"{inst.name:<11} | {bks:4d} | {0:3d}/{len(raw_pop):<3d} | {'-':>4} | SEM SOLUÇÃO VIÁVEL ({elapsed:.2f}s)")
            continue

        c_init = min(s.total_cost for s in feasible_pop)

        # 2. Fase 2 (VND) + Auditoria em TODA a população viável
        audit_ok = True
        unique_sigs = set()

        for sol in feasible_pop:
            sol.evaluate(inst)  # Garante consistência antes dos deltas O(1)
            vnd_local_search(sol, inst, verbose=False)

            # Auditoria: custo incremental vs recálculo completo + viabilidade
            inc_cost = sol.total_cost
            exact_cost = sol.evaluate(inst)
            if inc_cost != exact_cost or not sol.is_feasible(inst):
                audit_ok = False
                total_audit_errors += 1

            unique_sigs.add(_edge_signature(sol))

        elapsed = time.perf_counter() - t0

        c_vnd = min(s.total_cost for s in feasible_pop)
        gap_init = (c_init - bks) / bks * 100 if bks else 0.0
        gap_vnd = (c_vnd - bks) / bks * 100 if bks else 0.0
        gain_pct = (c_init - c_vnd) / c_init * 100 if c_init else 0.0
        n_uniq = len(unique_sigs)
        audit_str = "OK" if audit_ok else "ERRO!"

        print(
            f"{inst.name:<11} | {bks:4d} | {len(feasible_pop):3d}/{len(raw_pop):<3d} | {n_uniq:4d} | "
            f"{c_init:5d} {gap_init:5.1f}% | {c_vnd:5d} {gap_vnd:5.1f}% | "
            f"{gain_pct:5.1f}% | {elapsed:5.2f}s | {audit_str:<5}"
        )

        record = {
            "name": inst.name,
            "set": set_name,
            "bks": bks,
            "pop_size": len(raw_pop),
            "feasible": len(feasible_pop),
            "unique": n_uniq,
            "gap_init": gap_init,
            "gap_vnd": gap_vnd,
            "gain_pct": gain_pct,
            "time": elapsed,
        }
        results.append(record)
        by_set[set_name].append(record)

    total_time = time.perf_counter() - t_global_start

    # Resumo consolidado por conjunto e geral
    print("-" * len(header))
    print("\n=== RESUMO CONSOLIDADO ===")
    for set_name in sorted(by_set.keys()):
        group = by_set[set_name]
        avg_gi = sum(r["gap_init"] for r in group) / len(group)
        avg_gv = sum(r["gap_vnd"] for r in group) / len(group)
        avg_gain = sum(r["gain_pct"] for r in group) / len(group)
        min_uniq = min(r["unique"] for r in group)
        hits_bks = sum(1 for r in group if r["gap_vnd"] <= 1e-9)
        t_set = sum(r["time"] for r in group)
        print(
            f"Conjunto {set_name} ({len(group):2d} inst.) | "
            f"Gap médio: {avg_gi:5.2f}% -> {avg_gv:5.2f}% | "
            f"Redução média: {avg_gain:5.2f}% | "
            f"BKS atingido: {hits_bks:2d}/{len(group):<2d} | "
            f"Min únicas: {min_uniq:2d} | Tempo: {t_set:5.2f}s"
        )

    if results:
        avg_gi_all = sum(r["gap_init"] for r in results) / len(results)
        avg_gv_all = sum(r["gap_vnd"] for r in results) / len(results)
        worst = max(results, key=lambda r: r["gap_vnd"])
        lowest_uniq = min(results, key=lambda r: r["unique"])
        hits_all = sum(1 for r in results if r["gap_vnd"] <= 1e-9)

        print(
            f"\nGERAL ({len(results)} instâncias) | "
            f"Gap médio: {avg_gi_all:.2f}% -> {avg_gv_all:.2f}% | "
            f"BKS atingido: {hits_all}/{len(results)} | "
            f"Tempo total: {total_time:.2f}s"
        )
        print(f"Pior gap pós-VND:    {worst['name']} ({worst['gap_vnd']:.2f}%)")
        print(f"Menor diversidade:   {lowest_uniq['name']} ({lowest_uniq['unique']} soluções únicas pós-VND)")
        print(f"Falhas de auditoria: {total_audit_errors}")


def main():
    # Descomente abaixo quando quiser ver o trace passo a passo em uma instância específica
    # trace_single_instance("data/raw/A/A-n32-k5.vrp", prop=0.5, bidirectional=True)

    benchmark_all_instances(prop=0.5, bidirectional=True)


if __name__ == "__main__":
    main()