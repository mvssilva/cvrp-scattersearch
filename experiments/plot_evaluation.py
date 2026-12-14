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


def _fmt_pt(value: float, decimals: int = 1) -> str:
    """Formata número decimal no padrão português (vírgula decimal)."""
    return f"{value:.{decimals}f}".replace(".", ",")


def render_convergence_plot(
    iters: List[int],
    costs: List[int],
    times: List[float],
    rebs: List[int],
    bks: int,
    out_png: Path,
) -> None:
    """Renderiza o Gráfico 1 (Evolução das Iterações) integrado ao visual dos slides Beamer."""
    # Paleta oficial dos slides
    blue_primary = "#1976D2"
    green_secondary = "#43A047"
    charcoal = "#1F2937"
    gray_medium = "#6B7280"
    gray_subtle = "#9CA3AF"
    grid_color = "#E5E7EB"

    best_cost = min(costs)
    first_best_idx = next(i for i, c in enumerate(costs) if c == best_cost)
    first_best_iter = iters[first_best_idx]
    first_best_time = times[first_best_idx]

    # Iterações imediatamente após uma reconstrução do RefSet (até atingir o melhor custo)
    rebuild_iters = [
        iters[i]
        for i in range(1, len(rebs))
        if rebs[i] > rebs[i - 1] and iters[i] <= first_best_iter
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor="white")
    ax.set_facecolor("white")

    # Marcas discretas das reconstruções do RefSet (apenas até o ótimo)
    for r_idx, r_it in enumerate(rebuild_iters):
        ax.axvline(
            x=r_it,
            color=gray_subtle,
            linestyle=":",
            linewidth=1.1,
            alpha=0.48,
            label="Reconstrução do RefSet" if r_idx == 0 else None,
            zorder=1,
        )

    # Linha horizontal tracejada do ótimo conhecido
    ax.axhline(
        y=bks,
        color=green_secondary,
        linestyle="--",
        linewidth=1.6,
        label=f"Ótimo conhecido ({bks})",
        zorder=2,
    )

    # Curva principal (step post) da melhor solução incumbente
    ax.step(
        iters,
        costs,
        where="post",
        color=blue_primary,
        linewidth=2.2,
        label="Melhor solução (RefSet)",
        zorder=3,
    )

    # Marcadores sutis apenas nos pontos onde houve melhora (exclui o ótimo, destacado em verde)
    drop_x = [iters[0]] + [
        iters[i]
        for i in range(1, len(costs))
        if costs[i] < costs[i - 1] and iters[i] != first_best_iter
    ]
    drop_y = [costs[0]] + [
        costs[i]
        for i in range(1, len(costs))
        if costs[i] < costs[i - 1] and iters[i] != first_best_iter
    ]
    ax.scatter(
        drop_x,
        drop_y,
        color=blue_primary,
        edgecolors="white",
        linewidths=0.8,
        s=32,
        zorder=4,
    )

    # Destaque no ponto em que o ótimo conhecido foi atingido
    ax.scatter(
        [first_best_iter],
        [best_cost],
        color=green_secondary,
        edgecolors="white",
        linewidths=1.8,
        s=95,
        zorder=6,
    )

    # Identifica a maior queda imediatamente após uma reconstrução (ex.: Iter. 11: 1176 -> 1160)
    rebuild_drops = [
        (costs[i - 1] - costs[i], i)
        for i in range(1, first_best_idx + 1)
        if rebs[i] > rebs[i - 1] and costs[i] < costs[i - 1]
    ]
    y_span = max(10, costs[0] - bks)

    if rebuild_drops:
        _, jump_idx = max(rebuild_drops, key=lambda item: item[0])
        jump_it = iters[jump_idx]
        c_before = costs[jump_idx - 1]
        c_after = costs[jump_idx]
        ax.annotate(
            f"Saída do platô: {c_before} → {c_after}\n(após reconstrução, Iter. {jump_it})",
            xy=(jump_it, (c_before + c_after) / 2.0),
            xytext=(jump_it + 6.5, c_before + y_span * 0.06),
            arrowprops=dict(arrowstyle="->", color=gray_medium, lw=1.1, connectionstyle="arc3,rad=0.12"),
            fontsize=8.8,
            color=charcoal,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=grid_color, lw=0.9),
            zorder=7,
        )

    # Anotação do ponto ótimo atingido
    ax.annotate(
        f"Ótimo: {best_cost} | Iter. {first_best_iter} ({_fmt_pt(first_best_time, 1)} s)",
        xy=(first_best_iter, best_cost),
        xytext=(first_best_iter + 1.8, best_cost + y_span * 0.27),
        arrowprops=dict(
            arrowstyle="->",
            color=green_secondary,
            lw=1.3,
            shrinkB=6,
            relpos=(0.08, 0.0),
            connectionstyle="arc3,rad=0.14",
        ),
        fontsize=9.0,
        fontweight="bold",
        color=green_secondary,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4FBF4", edgecolor=green_secondary, lw=1.0),
        zorder=7,
    )

    # Indicação discreta da região plana (critério de parada)
    tail_iters = iters[-1] - first_best_iter
    if tail_iters >= 10:
        y_arrow = best_cost + y_span * 0.062
        x_arrow_start = first_best_iter + 1.4
        ax.annotate(
            "",
            xy=(iters[-1], y_arrow),
            xytext=(x_arrow_start, y_arrow),
            arrowprops=dict(arrowstyle="<->", color=gray_subtle, lw=1.0),
            zorder=5,
        )
        ax.text(
            (x_arrow_start + iters[-1]) / 2.0,
            y_arrow + y_span * 0.026,
            f"{tail_iters} iterações sem melhora (critério de parada)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=gray_medium,
            zorder=5,
        )

    # Limpeza visual de spines, eixos e grade (apenas horizontal)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(charcoal)
    ax.spines["bottom"].set_color(charcoal)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.tick_params(axis="both", colors=charcoal, labelsize=9.5, length=4)
    ax.set_xlim(0, iters[-1] + 1.5)
    xticks = [1] + list(range(10, iters[-1] + 1, 10))
    if iters[-1] not in xticks:
        xticks.append(iters[-1])
    ax.set_xticks(xticks)
    ax.set_ylim(bks - y_span * 0.09, costs[0] + y_span * 0.13)
    ax.set_xlabel("Iteração", fontsize=10.5, color=charcoal, labelpad=6)
    ax.set_ylabel("Função Objetivo (Distância Total)", fontsize=10.5, color=charcoal, labelpad=8)

    ax.grid(axis="y", color=grid_color, linestyle="-", linewidth=0.8, alpha=0.9)
    ax.grid(axis="x", visible=False)

    # Ordem limpa na legenda
    handles, labels = ax.get_legend_handles_labels()
    desired_order = [
        "Melhor solução (RefSet)",
        f"Ótimo conhecido ({bks})",
        "Reconstrução do RefSet",
    ]
    by_label = dict(zip(labels, handles))
    ordered_labels = [lbl for lbl in desired_order if lbl in by_label]
    ordered_handles = [by_label[lbl] for lbl in ordered_labels]

    leg = ax.legend(
        ordered_handles,
        ordered_labels,
        loc="upper right",
        fontsize=9.0,
        frameon=True,
        facecolor="white",
        edgecolor=grid_color,
        framealpha=0.96,
        borderpad=0.55,
        handlelength=2.2,
    )
    leg.get_frame().set_linewidth(0.9)
    for txt in leg.get_texts():
        txt.set_color(charcoal)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_convergence_from_csv(csv_path: Path, out_png: Path) -> None:
    """Regera o gráfico de convergência diretamente a partir do CSV já salvo."""
    iters: List[int] = []
    costs: List[int] = []
    times: List[float] = []
    rebs: List[int] = []
    bks = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iters.append(int(row["Iteracao"]))
            costs.append(int(row["Melhor_Custo"]))
            bks = int(row["BKS"])
            rebs.append(int(row["Rebuilds"]))
            times.append(float(row["Tempo_s"]))

    render_convergence_plot(iters, costs, times, rebs, bks, out_png)


def plot_convergence(
    inst: CVRPInstance,
    bks: int,
    best_seed: int,
    res: ScatterSearchResult,
    out_png: Path,
    out_csv: Path,
) -> None:
    """Salva o CSV da trajetória e gera o Gráfico 1: Evolução das iterações."""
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

    render_convergence_plot(iters, costs, times, rebs, bks, out_png)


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
    if len(sys.argv) > 1 and sys.argv[1] == "--replot-convergence":
        csv_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT_DIR / "convergence_B-n57-k7.csv"
        out_png = Path(sys.argv[3]) if len(sys.argv) > 3 else csv_path.with_suffix(".png")
        plot_convergence_from_csv(csv_path, out_png)
        print(f"Gráfico de convergência regerado a partir de {csv_path} -> {out_png}")
        return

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