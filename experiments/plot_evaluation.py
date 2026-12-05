from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import math
from pathlib import Path
import statistics
import sys
import time
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPInstance, CVRPLIB_BKS
from src.scatter_search.scatter_search import (
    ScatterSearchConfig,
    ScatterSearchResult,
    run_scatter_search,
)


OUTPUT_DIR = Path("outputs")
DEFAULT_INSTANCE = "data/raw/B/B-n57-k7.vrp"

# Mesmos parâmetros calibrados do benchmark oficial
BENCHMARK_SEEDS = [42, 84, 126, 168, 210]
CONVERGENCE_CONFIG = ScatterSearchConfig(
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
    target_cost=None,
)

# Configuração do TTT-plot (Aiex, Resende & Ribeiro, 2007)
N_TTT_RUNS = 100
TTT_SAFETY_TIMEOUT = 180.0
NUM_WORKERS = 5


def _run_benchmark_seed(args: Tuple[CVRPInstance, int]) -> Tuple[int, ScatterSearchResult]:
    inst, seed = args
    cfg = replace(CONVERGENCE_CONFIG, seed=seed)
    res = run_scatter_search(inst, cfg, verbose=False)
    return seed, res


def _run_ttt_worker(args: Tuple[CVRPInstance, int, int, float]) -> dict:
    """Executa 1 rodada independente até atingir target_cost (BKS) ou timeout."""
    inst, run_id, seed, timeout = args
    target = CVRPLIB_BKS[inst.name]
    cfg = ScatterSearchConfig(
        proportion=CONVERGENCE_CONFIG.proportion,
        bidirectional=CONVERGENCE_CONFIG.bidirectional,
        b=CONVERGENCE_CONFIG.b,
        b1_ratio=CONVERGENCE_CONFIG.b1_ratio,
        destroy_rate=CONVERGENCE_CONFIG.destroy_rate,
        group_priority=CONVERGENCE_CONFIG.group_priority,
        symmetric_combination=CONVERGENCE_CONFIG.symmetric_combination,
        max_iterations=None,
        max_no_improve_iterations=None,
        max_rebuilds=None,
        max_no_improve_rebuilds=None,
        time_limit=timeout,
        target_cost=target,
        seed=seed,
    )
    res = run_scatter_search(inst, cfg, verbose=False)
    exact_cost = res.best_solution.evaluate(inst) if res.best_solution else -1
    feasible = res.best_solution.is_feasible(inst) if res.best_solution else False
    reached = feasible and (exact_cost <= target)

    return {
        "run_id": run_id,
        "seed": seed,
        "reached_target": reached,
        "time_s": res.elapsed_time,
        "cost": exact_cost,
        "iterations": res.iterations,
        "rebuilds": res.rebuilds_done,
        "stop_reason": res.stop_reason,
    }


def plot_convergence(
    inst: CVRPInstance,
    bks: int,
    best_seed: int,
    res: ScatterSearchResult,
    out_png: Path,
    out_csv: Path,
) -> None:
    """Gera o Gráfico 1: Evolução das iterações (escadinha) + linha do ótimo (BKS)."""
    iters = [row[0] for row in res.history]
    costs = [row[1] for row in res.history]
    times = [row[2] for row in res.history]
    rebs = [row[3] for row in res.history]

    # Salva CSV da trajetória para auditoria/tabelas
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Iteracao", "Melhor_Custo", "BKS", "Gap_%", "Rebuilds", "Tempo_s"])
        for it, c, t, rb in res.history:
            gap = (c - bks) / bks * 100
            writer.writerow([it, c, bks, round(gap, 4), rb, round(t, 4)])

    # Detecta iterações imediatamente após um rebuild e a primeira iteração que atingiu o melhor final
    rebuild_iters = [iters[i] for i in range(1, len(rebs)) if rebs[i] > rebs[i - 1]]
    first_best_idx = next(i for i, c in enumerate(costs) if c == res.best_cost)
    first_best_iter = iters[first_best_idx]
    first_best_time = times[first_best_idx]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    # Marcadores sutis dos momentos de Rebuild do RefSet
    for r_idx, r_it in enumerate(rebuild_iters):
        ax.axvline(
            x=r_it,
            color="#9ca3af",
            linestyle=":",
            linewidth=0.9,
            alpha=0.55,
            label="Reconstrução do RefSet (Rebuild)" if r_idx == 0 else None,
            zorder=1,
        )

    # Curva principal em degraus (melhor solução incumbente no RefSet por iteração)
    ax.step(
        iters,
        costs,
        where="post",
        color="#1d4ed8",
        linewidth=2.3,
        label="Melhor solução obtida (RefSet)",
        zorder=3,
    )

    # Destaca os pontos em que houve queda efetiva de custo
    drop_x = [iters[0]] + [iters[i] for i in range(1, len(costs)) if costs[i] < costs[i - 1]]
    drop_y = [costs[0]] + [costs[i] for i in range(1, len(costs)) if costs[i] < costs[i - 1]]
    ax.scatter(drop_x, drop_y, color="#1d4ed8", s=28, zorder=4)

    # Linha horizontal paralela ao eixo X exatamente no valor ótimo (BKS)
    ax.axhline(
        y=bks,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Ótimo conhecido (BKS = {bks})",
        zorder=2,
    )

    # Destaque no ponto em que o ótimo/melhor final foi atingido
    ax.scatter(
        [first_best_iter],
        [res.best_cost],
        color="#059669",
        edgecolors="black",
        s=90,
        zorder=5,
        label=f"Melhor atingido: {res.best_cost} (Iter {first_best_iter}, {first_best_time:.2f}s)",
    )

    y_span = max(10, costs[0] - bks)
    ax.annotate(
        f"Ótimo ({res.best_cost})\nIter {first_best_iter} ({first_best_time:.1f}s)",
        xy=(first_best_iter, res.best_cost),
        xytext=(min(iters[-1] - 12, first_best_iter + max(4, len(iters) * 0.08)), res.best_cost + y_span * 0.16),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        fontsize=9,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ecfdf5", edgecolor="#059669", alpha=0.95),
        zorder=6,
    )

    ax.set_xlim(1, iters[-1])
    ax.set_ylim(bks - y_span * 0.08, costs[0] + y_span * 0.12)
    ax.set_xlabel("Iteração", fontsize=11)
    ax.set_ylabel("Valor da Função Objetivo (Distância Total)", fontsize=11)
    ax.set_title(
        f"Evolução das Iterações — Melhor Execução em {inst.name} (Seed {best_seed})\n"
        f"Init (M1+M2) = {res.init_best_cost} → Iter 1 = {costs[0]} → Final = {res.best_cost} "
        f"(BKS = {bks} | {len(iters)} iterações | {res.rebuilds_done} rebuilds)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9, frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ttt(
    inst: CVRPInstance,
    bks: int,
    ttt_records: List[dict],
    out_png: Path,
    out_csv: Path,
) -> None:
    """Gera o Gráfico 2: TTT-plot empírico + curva teórica exponencial deslocada (Aiex et al., 2007)."""
    # Salva CSV com todas as N execuções
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["run_id", "seed", "reached_target", "time_s", "cost", "iterations", "rebuilds", "stop_reason"],
        )
        writer.writeheader()
        writer.writerows(ttt_records)

    n_total = len(ttt_records)
    success_times = sorted(r["time_s"] for r in ttt_records if r["reached_target"])
    n_ok = len(success_times)

    if n_ok == 0:
        print("[AVISO] Nenhuma execução atingiu o alvo no TTT-plot; gráfico não gerado.")
        return

    # Probabilidades acumuladas empíricas: p_i = (i - 0.5) / N_total
    probs = [(i + 0.5) / n_total for i in range(n_ok)]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    # Curva empírica (pontos + degrau suave)
    ax.scatter(
        success_times,
        probs,
        color="#1d4ed8",
        s=22,
        alpha=0.85,
        label=f"Empírico ({n_ok}/{n_total} execuções atingiram BKS={bks})",
        zorder=4,
    )
    ax.plot(success_times, probs, color="#1d4ed8", linewidth=1.2, alpha=0.45, zorder=3)

    # Ajuste teórico: distribuição exponencial deslocada por quartis (Aiex, Resende & Ribeiro, 2007)
    if n_ok == n_total and n_total >= 10:
        z_l = float(np.quantile(success_times, 0.25))
        z_u = float(np.quantile(success_times, 0.75))
        q_l = -math.log(1.0 - 0.25)
        q_u = -math.log(1.0 - 0.75)
        lam = (z_u - z_l) / (q_u - q_l)
        mu = z_l - lam * q_l

        if lam > 1e-9:
            t_min = max(0.0, mu)
            t_max = max(success_times[-1] * 1.05, t_min + 1.0)
            t_grid = np.linspace(t_min, t_max, 400)
            f_theo = 1.0 - np.exp(-(t_grid - mu) / lam)
            f_theo = np.clip(f_theo, 0.0, 1.0)
            ax.plot(
                t_grid,
                f_theo,
                color="#dc2626",
                linestyle="--",
                linewidth=1.9,
                label=f"Teórico (Exp. deslocada: μ={mu:.2f}s, λ={lam:.2f}s)",
                zorder=3,
            )

    # Guias de leitura rápida (50% e 90%)
    for p_ref, color_ref in [(0.50, "#059669"), (0.90, "#d97706")]:
        if n_ok / n_total >= p_ref:
            idx_ref = min(n_ok - 1, max(0, math.ceil(p_ref * n_total) - 1))
            t_ref = success_times[idx_ref]
            ax.hlines(p_ref, 0, t_ref, colors=color_ref, linestyles=":", linewidth=1.3, zorder=2)
            ax.vlines(t_ref, 0, p_ref, colors=color_ref, linestyles=":", linewidth=1.3, zorder=2)
            ax.annotate(
                f"p={int(p_ref * 100)}%: {t_ref:.2f}s",
                xy=(t_ref, p_ref),
                xytext=(t_ref + max(0.2, success_times[-1] * 0.02), p_ref - 0.045),
                fontsize=8.5,
                fontweight="bold",
                color=color_ref,
            )

    # Caixa de estatísticas resumidas
    mean_t = statistics.mean(success_times)
    med_t = statistics.median(success_times)
    std_t = statistics.stdev(success_times) if n_ok > 1 else 0.0
    stats_text = (
        f"Rodadas: {n_ok}/{n_total} ({n_ok / n_total * 100:.0f}%)\n"
        f"Mínimo:  {success_times[0]:.2f}s\n"
        f"Mediana: {med_t:.2f}s\n"
        f"Média:   {mean_t:.2f}s (±{std_t:.2f}s)\n"
        f"Máximo:  {success_times[-1]:.2f}s"
    )
    ax.text(
        0.97,
        0.06,
        stats_text,
        transform=ax.transAxes,
        fontsize=8.8,
        family="monospace",
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f9fafb", edgecolor="#d1d5db", alpha=0.95),
    )

    ax.set_xlim(0, success_times[-1] * 1.06)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Tempo até atingir o alvo (segundos)", fontsize=11)
    ax.set_ylabel("Probabilidade Acumulada P(T ≤ t)", fontsize=11)
    ax.set_title(
        f"TTT-Plot (Time-to-Target) — {inst.name} | Alvo = Ótimo Conhecido (BKS = {bks})\n"
        f"Scatter Search Calibrado ({n_total} execuções independentes)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    vrp_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_INSTANCE)
    n_ttt = int(sys.argv[2]) if len(sys.argv) > 2 else N_TTT_RUNS

    inst = read_vrp_instance(vrp_path)
    bks = CVRPLIB_BKS[inst.name]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PARTE 1: Evolução das Iterações (Melhor entre as 5 seeds oficiais)
    # ------------------------------------------------------------------
    print(f"=== PARTE 1: EVOLUÇÃO DAS ITERAÇÕES ({inst.name} | BKS={bks}) ===")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(NUM_WORKERS, len(BENCHMARK_SEEDS))) as ex:
        bench_runs = list(ex.map(_run_benchmark_seed, [(inst, s) for s in BENCHMARK_SEEDS]))

    for seed, res in bench_runs:
        print(
            f"  Seed {seed:3d} | custo={res.best_cost} | iter={res.iterations:3d} | "
            f"rebuilds={res.rebuilds_done:2d} | tempo={res.elapsed_time:.2f}s"
        )

    # Seleciona a melhor execução (menor custo; desempate: atingiu mais cedo e em menos tempo)
    def run_rank_key(item: Tuple[int, ScatterSearchResult]):
        _, r = item
        first_best_it = next((row[0] for row in r.history if row[1] == r.best_cost), r.iterations)
        return (r.best_cost, first_best_it, r.elapsed_time)

    best_seed, best_res = min(bench_runs, key=run_rank_key)
    conv_png = OUTPUT_DIR / f"convergence_{inst.name}.png"
    conv_csv = OUTPUT_DIR / f"convergence_{inst.name}.csv"
    plot_convergence(inst, bks, best_seed, best_res, conv_png, conv_csv)
    print(
        f"-> Melhor execução: Seed {best_seed} (custo={best_res.best_cost}, "
        f"{best_res.iterations} iterações) | Gerado em {time.perf_counter() - t0:.1f}s\n"
        f"   Arquivos: {conv_png} e {conv_csv}\n"
    )

    # ------------------------------------------------------------------
    # PARTE 2: TTT-plot (n_ttt execuções independentes até atingir BKS)
    # ------------------------------------------------------------------
    print(f"=== PARTE 2: TTT-PLOT ({inst.name} | alvo BKS={bks} | {n_ttt} execuções | workers={NUM_WORKERS}) ===")
    t1 = time.perf_counter()
    ttt_tasks = [(inst, i + 1, 1000 + i, TTT_SAFETY_TIMEOUT) for i in range(n_ttt)]

    ttt_records: List[dict] = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for idx, rec in enumerate(ex.map(_run_ttt_worker, ttt_tasks), start=1):
            ttt_records.append(rec)
            if idx % 10 == 0 or idx == n_ttt:
                ok_so_far = sum(1 for r in ttt_records if r["reached_target"])
                avg_t = statistics.mean(r["time_s"] for r in ttt_records)
                print(
                    f"  Progresso: {idx:3d}/{n_ttt} | Alvo atingido: {ok_so_far}/{idx} | "
                    f"Tempo médio parcial: {avg_t:.2f}s"
                )

    ttt_png = OUTPUT_DIR / f"ttt_plot_{inst.name}.png"
    ttt_csv = OUTPUT_DIR / f"ttt_times_{inst.name}.csv"
    plot_ttt(inst, bks, ttt_records, ttt_png, ttt_csv)

    ok_times = [r["time_s"] for r in ttt_records if r["reached_target"]]
    print(
        f"\n-> TTT-plot concluído em {time.perf_counter() - t1:.1f}s (wall-clock) | "
        f"Sucesso: {len(ok_times)}/{n_ttt}"
    )
    if ok_times:
        print(
            f"   Tempo até BKS: min={min(ok_times):.2f}s | mediana={statistics.median(ok_times):.2f}s | "
            f"média={statistics.mean(ok_times):.2f}s | max={max(ok_times):.2f}s"
        )
    print(f"   Arquivos: {ttt_png} e {ttt_csv}")


if __name__ == "__main__":
    main()