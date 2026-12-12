"""
Benchmark isolado da V1 do Scatter Search (sem destruição e sem reconstrução do RefSet).

Executa nas 53 instâncias da CVRPLIB (conjuntos A, B e F) com a mesma configuração
base do benchmark.py, porém com max_rebuilds=0 e 1 execução determinística (seed=42).
Salva o resultado em outputs/v1_no_rebuild_summary.csv sem alterar src/ nem os CSVs oficiais.

Uso (na raiz do projeto):
    python -m experiments.benchmark_v1_no_rebuild
"""
from collections import defaultdict
import csv
from pathlib import Path
import re
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cvrp.instance_reader import read_vrp_instance  # noqa: E402
from src.cvrp.models import CVRPLIB_BKS  # noqa: E402
from src.scatter_search.scatter_search import ScatterSearchConfig, run_scatter_search  # noqa: E402


V1_CONFIG = ScatterSearchConfig(
    proportion=1.00,
    bidirectional=True,
    b=16,
    b1_ratio=0.3,
    group_priority=("QQ", "QD", "DD"),
    symmetric_combination=True,
    max_iterations=200,
    max_no_improve_iterations=50,
    max_rebuilds=0,
    max_no_improve_rebuilds=None,
    time_limit=None,
    seed=42,
)

OUTPUT_DIR = Path("outputs")
SUMMARY_CSV = OUTPUT_DIR / "v1_no_rebuild_summary.csv"


def _natural_sort_key(path: Path):
    match = re.match(r"([A-Za-z]+)-n(\d+)-k(\d+)", path.stem)
    if match:
        return (match.group(1), int(match.group(2)), int(match.group(3)))
    return (path.stem, 0, 0)


def _format_stop_counts(rows: list[dict]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["Motivo_Parada"]] += 1
    return " | ".join(f"{k}={v}" for k, v in sorted(counts.items()))


def _print_group_summary(label: str, rows: list[dict]) -> None:
    n = len(rows)
    avg_gap = statistics.mean(r["Gap_%"] for r in rows)
    best_gap_row = min(rows, key=lambda r: (r["Gap_%"], r["Instancia"]))
    worst_gap_row = max(rows, key=lambda r: (r["Gap_%"], r["Instancia"]))
    hits_bks = sum(1 for r in rows if r["Cost"] <= r["BKS"])
    sub1 = sum(1 for r in rows if r["Gap_%"] <= 1.0 + 1e-9)
    avg_time = statistics.mean(r["Tempo_s"] for r in rows)
    max_time_row = max(rows, key=lambda r: r["Tempo_s"])
    total_time = sum(r["Tempo_s"] for r in rows)
    avg_iter = statistics.mean(r["Iteracoes"] for r in rows)
    stops = _format_stop_counts(rows)

    print(f"\n[{label} — {n} instâncias]")
    print(f"  Gap médio:         {avg_gap:.2f}%")
    print(f"  Melhor gap:        {best_gap_row['Gap_%']:.2f}% ({best_gap_row['Instancia']})")
    print(f"  Pior gap:          {worst_gap_row['Gap_%']:.2f}% ({worst_gap_row['Instancia']})")
    print(f"  BKS atingidos:     {hits_bks}/{n} ({hits_bks / n * 100:.1f}%)")
    print(f"  Gap <= 1%:         {sub1}/{n} ({sub1 / n * 100:.1f}%)")
    print(
        f"  Tempo (s):         médio={avg_time:.4f}s | "
        f"máx={max_time_row['Tempo_s']:.4f}s ({max_time_row['Instancia']}) | "
        f"total={total_time:.2f}s"
    )
    print(f"  Iterações (média): {avg_iter:.2f}")
    print(f"  stop_reason:       {stops}")


def main() -> None:
    vrp_files = sorted(Path("data/raw").rglob("*.vrp"), key=_natural_sort_key)
    if not vrp_files:
        print("Nenhum arquivo .vrp encontrado em data/raw/")
        return

    total_inst = len(vrp_files)
    print(f"=== BENCHMARK V1 (SEM REBUILD) | {total_inst} INSTÂNCIAS | seed={V1_CONFIG.seed} ===")
    print(
        f"Parâmetros: prop={V1_CONFIG.proportion:.2f} | bidir={V1_CONFIG.bidirectional} | "
        f"b={V1_CONFIG.b} | b1_ratio={V1_CONFIG.b1_ratio:.1f} | "
        f"max_iter={V1_CONFIG.max_iterations} | sem_melhora={V1_CONFIG.max_no_improve_iterations} | "
        f"max_rebuilds={V1_CONFIG.max_rebuilds}"
    )

    header = (
        f"{'Idx':>5} | {'Instância':<10} | {'BKS':>4} | {'Init':>5} | {'Cost':>5} | "
        f"{'Gap%':>6} | {'Iter':>4} | {'Reb':>3} | {'Pares':>5} | {'Filhos':>6} | "
        f"{'Tempo':>7} | {'Stop':<15} | {'Audit':<5}"
    )
    print(header)
    print("-" * len(header))

    fields = [
        "Instancia",
        "Conjunto",
        "N",
        "K",
        "BKS",
        "Init_VND",
        "Cost",
        "Gap_%",
        "Iteracoes",
        "Rebuilds",
        "Pares",
        "Filhos",
        "Aceitos_QQ",
        "Aceitos_QD",
        "Aceitos_DD",
        "Motivo_Parada",
        "Tempo_s",
        "Feasible",
        "Audit_OK",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    by_set: dict[str, list[dict]] = defaultdict(list)
    total_infeasible = 0
    total_audit_errors = 0
    nonzero_rebuilds = 0
    t_wall_start = time.perf_counter()

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fields)
        writer.writeheader()
        f_csv.flush()

        for idx, path in enumerate(vrp_files, start=1):
            inst = read_vrp_instance(path)
            bks = CVRPLIB_BKS[inst.name]
            set_name = inst.name.split("-")[0]

            res = run_scatter_search(inst, V1_CONFIG, verbose=False)

            if res.best_solution is None:
                exact_cost = -1
                feasible = False
                audit_ok = False
                gap = float("inf")
            else:
                exact_cost = res.best_solution.evaluate(inst)
                feasible = res.best_solution.is_feasible(inst)
                audit_ok = feasible and (res.best_cost == exact_cost)
                gap = (exact_cost - bks) / bks * 100.0

            if not feasible:
                total_infeasible += 1
            if not audit_ok:
                total_audit_errors += 1
            if res.rebuilds_done != 0:
                nonzero_rebuilds += 1

            row = {
                "Instancia": inst.name,
                "Conjunto": set_name,
                "N": inst.dimension,
                "K": inst.num_vehicles,
                "BKS": bks,
                "Init_VND": res.init_best_cost,
                "Cost": exact_cost,
                "Gap_%": round(gap, 4),
                "Iteracoes": res.iterations,
                "Rebuilds": res.rebuilds_done,
                "Pares": res.pairs_evaluated,
                "Filhos": res.children_evaluated,
                "Aceitos_QQ": res.accepted_by_group["QQ"],
                "Aceitos_QD": res.accepted_by_group["QD"],
                "Aceitos_DD": res.accepted_by_group["DD"],
                "Motivo_Parada": res.stop_reason,
                "Tempo_s": round(res.elapsed_time, 4),
                "Feasible": feasible,
                "Audit_OK": audit_ok,
            }
            writer.writerow(row)
            f_csv.flush()

            rows.append(row)
            by_set[set_name].append(row)

            audit_str = "OK" if audit_ok else "ERRO!"
            print(
                f"{idx:2d}/{total_inst} | {inst.name:<10} | {bks:4d} | {res.init_best_cost:5d} | "
                f"{exact_cost:5d} | {gap:5.2f}% | {res.iterations:4d} | {res.rebuilds_done:3d} | "
                f"{res.pairs_evaluated:5d} | {res.children_evaluated:6d} | {res.elapsed_time:6.3f}s | "
                f"{res.stop_reason:<15} | {audit_str:<5}"
            )

    total_wall = time.perf_counter() - t_wall_start
    print("-" * len(header))
    print("\n=== RESUMO CONSOLIDADO — V1 (SEM DESTRUIÇÃO / SEM RECONSTRUÇÃO) ===")

    for set_name in sorted(by_set.keys()):
        _print_group_summary(f"Conjunto {set_name}", by_set[set_name])

    if rows:
        _print_group_summary("GERAL", rows)

    print("\n=== AUDITORIA E INTEGRIDADE ===")
    print(f"  Instâncias executadas:       {len(rows)}/{total_inst}")
    print(f"  Instâncias com rebuilds > 0: {nonzero_rebuilds} (todos rebuilds_done == 0: {nonzero_rebuilds == 0})")
    print(f"  Falhas de viabilidade:       {total_infeasible}")
    print(f"  Falhas de auditoria geral:   {total_audit_errors}")
    print(f"  Tempo total (wall-clock):    {total_wall:.2f}s")
    print(f"  CSV salvo em:                {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
