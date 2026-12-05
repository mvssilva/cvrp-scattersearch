from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import time

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPLIB_BKS
from src.scatter_search.scatter_search import ScatterSearchConfig, run_scatter_search


CALIBRATION_INSTANCES = [
    "data/raw/A/A-n32-k5.vrp",
    "data/raw/A/A-n80-k10.vrp",
    "data/raw/B/B-n78-k10.vrp",
]

# 3 parâmetros calibrados x 3 níveis (Pequeno, Médio, Grande)
PROPORTION_VALUES = [0.35, 0.65, 1.00]
B1_RATIO_VALUES = [0.3, 0.5, 0.7]
DESTROY_RATE_VALUES = [0.20, 0.35, 0.50]

# Parâmetros fixos e critérios de parada
FIXED_B = 16
MAX_REBUILDS = 36
MAX_NO_IMPROVE_REBUILDS = 12
TIME_LIMIT_SECONDS = 180.0
SEED = 42

OUTPUT_CSV = Path("data/calibration_results.csv")


def main():
    instances = [read_vrp_instance(p) for p in CALIBRATION_INSTANCES]
    combos = list(product(PROPORTION_VALUES, B1_RATIO_VALUES, DESTROY_RATE_VALUES))
    total_runs = len(instances) * len(combos)

    print(
        f"=== CALIBRAÇÃO SCATTER SEARCH + REBUILD | {len(instances)} instâncias x "
        f"{len(combos)} combinações = {total_runs} execuções ==="
    )
    print(
        f"Fixos: b={FIXED_B} | max_rebuilds={MAX_REBUILDS} | "
        f"estagnação={MAX_NO_IMPROVE_REBUILDS} | t_max={TIME_LIMIT_SECONDS:.0f}s | seed={SEED}"
    )

    header = (
        f"{'Run':>7} | {'Instância':<10} | {'prop':>4} | {'b1_r':>4} | {'dest':>4} | "
        f"{'Init':>5} -> {'f_MH':>5} | {'BKS':>4} | {'Gap%':>6} | "
        f"{'Iter':>4} | {'Reb':>3} | {'Motivo':<12} | {'Tempo':>6} | {'Audit':<5}"
    )
    print(header)
    print("-" * len(header))

    # As 5 primeiras colunas seguem exatamente a estrutura da tabela de calibração
    fieldnames = [
        "Instancia",
        "proportion",
        "b1_ratio",
        "destroy_rate",
        "f_MH",
        "b",
        "Init_VND",
        "BKS",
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

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    by_combo = defaultdict(list)
    by_param = {
        "proportion": defaultdict(list),
        "b1_ratio": defaultdict(list),
        "destroy_rate": defaultdict(list),
    }
    total_audit_errors = 0
    run_idx = 0
    t_all = time.perf_counter()

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        f.flush()

        for inst in instances:
            bks = CVRPLIB_BKS[inst.name]

            for prop, b1_r, dest in combos:
                run_idx += 1
                cfg = ScatterSearchConfig(
                    proportion=prop,
                    bidirectional=True,
                    b=FIXED_B,
                    b1_ratio=b1_r,
                    destroy_rate=dest,
                    max_rebuilds=MAX_REBUILDS,
                    max_no_improve_rebuilds=MAX_NO_IMPROVE_REBUILDS,
                    time_limit=TIME_LIMIT_SECONDS,
                    seed=SEED,
                )

                res = run_scatter_search(inst, cfg, verbose=False)

                if res.best_solution is None:
                    audit_ok = False
                    exact_cost = -1
                    gap = float("inf")
                else:
                    exact_cost = res.best_solution.evaluate(inst)
                    feasible = res.best_solution.is_feasible(inst)
                    audit_ok = feasible and (res.best_cost == exact_cost)
                    gap = (exact_cost - bks) / bks * 100

                if not audit_ok:
                    total_audit_errors += 1

                audit_str = "OK" if audit_ok else "ERRO!"
                progress = f"{run_idx:2d}/{total_runs}"
                print(
                    f"{progress:>7} | {inst.name:<10} | {prop:4.2f} | {b1_r:4.1f} | {dest:4.2f} | "
                    f"{res.init_best_cost:5d} -> {exact_cost:5d} | {bks:4d} | {gap:5.2f}% | "
                    f"{res.iterations:4d} | {res.rebuilds_done:3d} | {res.stop_reason:<12} | "
                    f"{res.elapsed_time:5.2f}s | {audit_str:<5}"
                )

                row = {
                    "Instancia": inst.name,
                    "proportion": prop,
                    "b1_ratio": b1_r,
                    "destroy_rate": dest,
                    "f_MH": exact_cost,
                    "b": FIXED_B,
                    "Init_VND": res.init_best_cost,
                    "BKS": bks,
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
                    "Audit_OK": audit_ok,
                }
                writer.writerow(row)
                f.flush()

                by_combo[(prop, b1_r, dest)].append((gap, res.elapsed_time, exact_cost))
                by_param["proportion"][prop].append((gap, res.elapsed_time))
                by_param["b1_ratio"][b1_r].append((gap, res.elapsed_time))
                by_param["destroy_rate"][dest].append((gap, res.elapsed_time))

    # Ranking das 27 combinações por menor Gap médio (desempate por menor tempo total)
    ranked = []
    for combo, metrics in by_combo.items():
        avg_gap = sum(m[0] for m in metrics) / len(metrics)
        total_t = sum(m[1] for m in metrics)
        costs = [m[2] for m in metrics]
        ranked.append((avg_gap, total_t, combo, costs))
    ranked.sort(key=lambda x: (x[0], x[1]))

    print("-" * len(header))
    print(f"\n=== TOP 10 CONFIGURAÇÕES (b={FIXED_B} | Tempo total: {time.perf_counter() - t_all:.1f}s) ===")
    print(
        f"{'Rank':>4} | {'prop':>4} | {'b1_r':>4} | {'dest':>4} | "
        f"{'Gap Médio':>9} | {'Tempo Soma':>10} | Custos (A32, A80, B78)"
    )
    for idx, (avg_gap, total_t, (prop, b1_r, dest), costs) in enumerate(ranked[:10], start=1):
        print(
            f"{idx:4d} | {prop:4.2f} | {b1_r:4.1f} | {dest:4.2f} | "
            f"{avg_gap:8.2f}% | {total_t:9.2f}s | {costs}"
        )

    # Efeito marginal de cada parâmetro (média sobre as 27 execuções de cada nível)
    print("\n=== EFEITO MÉDIO POR PARÂMETRO ===")
    for param_name, levels in by_param.items():
        parts = []
        for val in sorted(levels.keys()):
            vals = levels[val]
            g_mean = sum(x[0] for x in vals) / len(vals)
            t_mean = sum(x[1] for x in vals) / len(vals)
            parts.append(f"{val}: gap={g_mean:.2f}% (t={t_mean:.1f}s)")
        print(f"  {param_name:<13} -> " + " | ".join(parts))

    print(f"\nFalhas de auditoria: {total_audit_errors}")
    print(f"Resultados completos salvos em: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()