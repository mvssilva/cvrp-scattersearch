from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from pathlib import Path
import re
import statistics
import time

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPInstance, CVRPLIB_BKS
from src.scatter_search.scatter_search import ScatterSearchConfig, run_scatter_search


# Configuração vencedora da calibração (Rank 1 em T_CVRP)
# Critérios de parada oficiais: max_iterations OU max_no_improve_iterations (o que ocorrer primeiro)
BASE_CONFIG = ScatterSearchConfig(
    proportion=1.00,
    bidirectional=True,
    b=16,
    b1_ratio=0.3,
    destroy_rate=0.50,
    group_priority=("QQ", "QD", "DD"),
    symmetric_combination=True,
    max_iterations=200,
    max_no_improve_iterations=50,
    max_rebuilds=None,
    max_no_improve_rebuilds=None,
    time_limit=None,
)

# 5 execuções independentes e reprodutíveis por instância
SEEDS = [42, 84, 126, 168, 210]

# Paraleliza as 5 seeds de cada instância simultaneamente (use 1 para execução sequencial pura)
NUM_WORKERS = 5

OUTPUT_DIR = Path("outputs")
RAW_CSV = OUTPUT_DIR / "benchmark_runs_raw.csv"
SUMMARY_CSV = OUTPUT_DIR / "benchmark_summary.csv"


def _natural_sort_key(path: Path):
    match = re.match(r"([A-Za-z]+)-n(\d+)-k(\d+)", path.stem)
    if match:
        return (match.group(1), int(match.group(2)), int(match.group(3)))
    return (path.stem, 0, 0)


def _execute_single_run(args: tuple[CVRPInstance, int, int]) -> dict:
    """Função top-level (picklable) que executa e audita 1 seed da instância."""
    inst, run_num, seed = args
    cfg = replace(BASE_CONFIG, seed=seed)
    res = run_scatter_search(inst, cfg, verbose=False)

    if res.best_solution is None:
        exact_cost = -1
        audit_ok = False
    else:
        exact_cost = res.best_solution.evaluate(inst)
        feasible = res.best_solution.is_feasible(inst)
        audit_ok = feasible and (res.best_cost == exact_cost)

    return {
        "run": run_num,
        "seed": seed,
        "init_cost": res.init_best_cost,
        "cost": exact_cost,
        "iterations": res.iterations,
        "rebuilds": res.rebuilds_done,
        "pairs": res.pairs_evaluated,
        "children": res.children_evaluated,
        "acc_qq": res.accepted_by_group["QQ"],
        "acc_qd": res.accepted_by_group["QD"],
        "acc_dd": res.accepted_by_group["DD"],
        "stop_reason": res.stop_reason,
        "elapsed": res.elapsed_time,
        "audit_ok": audit_ok,
    }


def main():
    vrp_files = sorted(Path("data/raw").rglob("*.vrp"), key=_natural_sort_key)
    if not vrp_files:
        print("Nenhum arquivo .vrp encontrado em data/raw/")
        return

    total_inst = len(vrp_files)
    n_runs = len(SEEDS)

    print(
        f"=== EXPERIMENTOS FINAIS SCATTER SEARCH | {total_inst} INSTÂNCIAS x {n_runs} EXECUÇÕES "
        f"= {total_inst * n_runs} RODADAS ==="
    )
    print(
        f"Parâmetros: prop={BASE_CONFIG.proportion:.2f} | b={BASE_CONFIG.b} | "
        f"b1_ratio={BASE_CONFIG.b1_ratio:.1f} | dest={BASE_CONFIG.destroy_rate:.2f} | "
        f"max_iter={BASE_CONFIG.max_iterations} | sem_melhora={BASE_CONFIG.max_no_improve_iterations} | "
        f"workers={NUM_WORKERS}"
    )

    header = (
        f"{'Idx':>5} | {'Instância':<10} | {'BKS':>4} | "
        f"{'Best':>5} {'GapB%':>6} | {'Avg':>7} {'GapA%':>6} | "
        f"{'Worst':>5} | {'Std':>5} | {'BKS#':>4} | {'Iter':>5} | {'T_Avg':>6} | {'Audit':<5}"
    )
    print(header)
    print("-" * len(header))

    raw_fields = [
        "Instancia",
        "Conjunto",
        "Run",
        "Seed",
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
        "Audit_OK",
    ]

    summary_fields = [
        "Instancia",
        "Conjunto",
        "N",
        "K",
        "BKS",
        "Init_VND",
        "Best",
        "Gap_Best_%",
        "Avg",
        "Gap_Avg_%",
        "Worst",
        "Std",
        "Hits_BKS",
        "Avg_Iter",
        "Avg_Rebuilds",
        "Avg_Time_s",
        "All_Audit_OK",
    ]

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    by_set = defaultdict(list)
    stop_counts = defaultdict(int)
    total_audit_errors = 0
    t_global = time.perf_counter()

    with (
        open(RAW_CSV, "w", newline="", encoding="utf-8") as f_raw,
        open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f_sum,
    ):
        raw_writer = csv.DictWriter(f_raw, fieldnames=raw_fields)
        sum_writer = csv.DictWriter(f_sum, fieldnames=summary_fields)
        raw_writer.writeheader()
        sum_writer.writeheader()
        f_raw.flush()
        f_sum.flush()

        executor = ProcessPoolExecutor(max_workers=NUM_WORKERS) if NUM_WORKERS > 1 else None
        try:
            for idx, path in enumerate(vrp_files, start=1):
                inst = read_vrp_instance(path)
                bks = CVRPLIB_BKS[inst.name]
                set_name = inst.name.split("-")[0]

                tasks = [(inst, run_i, seed) for run_i, seed in enumerate(SEEDS, start=1)]
                if executor is not None:
                    run_results = list(executor.map(_execute_single_run, tasks))
                else:
                    run_results = [_execute_single_run(t) for t in tasks]

                # Grava cada uma das 5 execuções no CSV bruto
                for r in run_results:
                    stop_counts[r["stop_reason"]] += 1
                    gap_r = (r["cost"] - bks) / bks * 100 if r["cost"] >= 0 else float("inf")
                    if not r["audit_ok"]:
                        total_audit_errors += 1

                    raw_writer.writerow(
                        {
                            "Instancia": inst.name,
                            "Conjunto": set_name,
                            "Run": r["run"],
                            "Seed": r["seed"],
                            "BKS": bks,
                            "Init_VND": r["init_cost"],
                            "Cost": r["cost"],
                            "Gap_%": round(gap_r, 4),
                            "Iteracoes": r["iterations"],
                            "Rebuilds": r["rebuilds"],
                            "Pares": r["pairs"],
                            "Filhos": r["children"],
                            "Aceitos_QQ": r["acc_qq"],
                            "Aceitos_QD": r["acc_qd"],
                            "Aceitos_DD": r["acc_dd"],
                            "Motivo_Parada": r["stop_reason"],
                            "Tempo_s": round(r["elapsed"], 4),
                            "Audit_OK": r["audit_ok"],
                        }
                    )
                f_raw.flush()

                # Estatísticas consolidadas das 5 execuções
                costs = [r["cost"] for r in run_results]
                times = [r["elapsed"] for r in run_results]
                iters = [r["iterations"] for r in run_results]
                rebs = [r["rebuilds"] for r in run_results]
                all_ok = all(r["audit_ok"] for r in run_results)

                best_c = min(costs)
                worst_c = max(costs)
                avg_c = statistics.mean(costs)
                std_c = statistics.stdev(costs) if len(costs) > 1 else 0.0
                gap_best = (best_c - bks) / bks * 100
                gap_avg = (avg_c - bks) / bks * 100
                hits_bks = sum(1 for c in costs if c <= bks)
                avg_iter = statistics.mean(iters)
                avg_reb = statistics.mean(rebs)
                avg_time = statistics.mean(times)

                audit_str = "OK" if all_ok else "ERRO!"
                print(
                    f"{idx:2d}/{total_inst} | {inst.name:<10} | {bks:4d} | "
                    f"{best_c:5d} {gap_best:5.2f}% | {avg_c:7.1f} {gap_avg:5.2f}% | "
                    f"{worst_c:5d} | {std_c:5.1f} | {hits_bks:2d}/{n_runs:<1d} | "
                    f"{avg_iter:5.1f} | {avg_time:5.1f}s | {audit_str:<5}"
                )

                s_row = {
                    "Instancia": inst.name,
                    "Conjunto": set_name,
                    "N": inst.dimension,
                    "K": inst.num_vehicles,
                    "BKS": bks,
                    "Init_VND": run_results[0]["init_cost"],
                    "Best": best_c,
                    "Gap_Best_%": round(gap_best, 4),
                    "Avg": round(avg_c, 2),
                    "Gap_Avg_%": round(gap_avg, 4),
                    "Worst": worst_c,
                    "Std": round(std_c, 2),
                    "Hits_BKS": hits_bks,
                    "Avg_Iter": round(avg_iter, 1),
                    "Avg_Rebuilds": round(avg_reb, 1),
                    "Avg_Time_s": round(avg_time, 4),
                    "All_Audit_OK": all_ok,
                }
                sum_writer.writerow(s_row)
                f_sum.flush()

                summary_rows.append(s_row)
                by_set[set_name].append(s_row)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    total_wall = time.perf_counter() - t_global

    # Resumo consolidado por conjunto e geral
    print("-" * len(header))
    print("\n=== RESUMO CONSOLIDADO (5 EXECUÇÕES POR INSTÂNCIA) ===")
    for set_name in sorted(by_set.keys()):
        group = by_set[set_name]
        avg_gb = statistics.mean(r["Gap_Best_%"] for r in group)
        avg_ga = statistics.mean(r["Gap_Avg_%"] for r in group)
        inst_bks = sum(1 for r in group if r["Gap_Best_%"] <= 1e-9)
        inst_sub1 = sum(1 for r in group if r["Gap_Best_%"] <= 1.0 + 1e-9)
        t_mean = statistics.mean(r["Avg_Time_s"] for r in group)
        print(
            f"Conjunto {set_name} ({len(group):2d} inst.) | "
            f"Gap Best: {avg_gb:5.2f}% | Gap Avg: {avg_ga:5.2f}% | "
            f"BKS (>=1/5): {inst_bks:2d}/{len(group):<2d} | <=1%: {inst_sub1:2d}/{len(group):<2d} | "
            f"Tempo médio/run: {t_mean:5.1f}s"
        )

    if summary_rows:
        avg_gb_all = statistics.mean(r["Gap_Best_%"] for r in summary_rows)
        avg_ga_all = statistics.mean(r["Gap_Avg_%"] for r in summary_rows)
        inst_bks_all = sum(1 for r in summary_rows if r["Gap_Best_%"] <= 1e-9)
        inst_sub1_all = sum(1 for r in summary_rows if r["Gap_Best_%"] <= 1.0 + 1e-9)
        worst_best = max(summary_rows, key=lambda r: r["Gap_Best_%"])
        stops_str = " | ".join(f"{k}={v}" for k, v in sorted(stop_counts.items()))

        print(
            f"\nGERAL ({len(summary_rows)} instâncias | {len(summary_rows) * n_runs} rodadas) | "
            f"Gap Best: {avg_gb_all:.2f}% | Gap Avg: {avg_ga_all:.2f}% | "
            f"BKS: {inst_bks_all}/{len(summary_rows)} | <=1%: {inst_sub1_all}/{len(summary_rows)}"
        )
        print(f"Motivos de parada (rodadas): {stops_str}")
        print(f"Pior Gap Best:               {worst_best['Instancia']} ({worst_best['Gap_Best_%']:.2f}%)")
        print(f"Tempo total (wall-clock):    {total_wall / 60:.1f} min ({total_wall:.1f}s)")
        print(f"Falhas de auditoria:         {total_audit_errors}")
        print(f"CSVs salvos em:              {RAW_CSV} e {SUMMARY_CSV}")


if __name__ == "__main__":
    main()