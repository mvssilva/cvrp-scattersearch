from collections import Counter
import math
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPInstance, CVRPLIB_BKS, Route, Solution
from src.scatter_search.combination import (
    _pack_overflow_routes,
    _reinsert_regret2,
    _select_next_route,
)
from src.scatter_search.diversification import (
    build_solution_from_order,
    generate_rebuild_pool,
    get_polar_angles,
    get_start_indices,
)
from src.scatter_search.improvement import improve_solution
from src.scatter_search.refset import EdgeSet, RefSet, solution_edges
from src.scatter_search.scatter_search import ScatterSearchConfig
from src.scatter_search.subset_generation import SubsetGenerator


OUTPUT_DIR = Path("outputs")
DEFAULT_INSTANCE = "data/raw/A/A-n32-k5.vrp"

STORY_CONFIG = ScatterSearchConfig(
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
    seed=42,
)


def _combine_solutions_traced(
    first_parent: Solution,
    second_parent: Solution,
    instance: CVRPInstance,
) -> Tuple[Solution, List[str], Set[int]]:
    """
    Reproduz exatamente combination.combine_solutions(), retornando metadados
    de origem de cada rota ('P1', 'P2' ou 'Regret-2') e o conjunto de órfãos.
    """
    K = instance.num_vehicles
    parents = [first_parent.routes, second_parent.routes]
    used: List[Set[int]] = [set(), set()]
    covered: Set[int] = set()
    child_routes: List[Route] = []
    route_origins: List[str] = []

    turn = 0
    while len(child_routes) < K:
        choice = _select_next_route(parents[turn], used[turn], covered)
        if choice is None:
            other = 1 - turn
            choice = _select_next_route(parents[other], used[other], covered)
            if choice is None:
                break
            turn = other

        idx, uncovered = choice
        used[turn].add(idx)

        new_route = Route(customers=uncovered)
        new_route.recalculate(instance)
        child_routes.append(new_route)
        route_origins.append("P1" if turn == 0 else "P2")
        covered.update(uncovered)

        turn = 1 - turn

    orphans = [c for c in range(1, instance.dimension) if c not in covered]
    unplaceable = _reinsert_regret2(child_routes, orphans, instance)
    _pack_overflow_routes(unplaceable, child_routes, instance)

    while len(route_origins) < len(child_routes):
        route_origins.append("Regret-2")

    child = Solution(child_routes)
    child.evaluate(instance)
    return child, route_origins, set(orphans)


def run_traced_scatter_search(
    instance: CVRPInstance,
    config: ScatterSearchConfig,
) -> dict:
    """
    Executa o pipeline real do Scatter Search capturando os snapshots reais:
      - Etapa 1: solução bruta da varredura polar (com ângulo e sentido exatos)
      - Etapa 2: a mesma solução após Reparo + VND
      - Etapa 3: evento de combinação de maior impacto no RefSet (pais + filho bruto + filho VND)
      - Etapa 4: solução final do algoritmo
    """
    rng = random.Random(config.seed)

    # ------------------------------------------------------------------
    # Método 1 (Diversificação) preservando ângulo e sentido de cada solução
    # ------------------------------------------------------------------
    polar_angles = get_polar_angles(instance, verbose=False)
    ordered_customers = [c for _, c in polar_angles]
    start_indices = get_start_indices(instance.num_customers, proportion=config.proportion)

    directions = [("Anti-horário", False)]
    if config.bidirectional:
        directions.append(("Horário", True))

    raw_records: List[dict] = []
    seen_sigs: Set[frozenset] = set()

    for dir_label, reverse in directions:
        for idx in start_indices:
            angle_deg, start_cust = polar_angles[idx]
            if not reverse:
                order = ordered_customers[idx:] + ordered_customers[:idx]
            else:
                order = ordered_customers[idx::-1] + ordered_customers[:idx:-1]

            sol = build_solution_from_order(order, instance)
            sig = solution_edges(sol)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            raw_records.append(
                {
                    "raw_sol": sol,
                    "angle_deg": angle_deg,
                    "start_cust": start_cust,
                    "direction": dir_label,
                }
            )

    # ------------------------------------------------------------------
    # Método 2 (Melhoria inicial) rastreando o par (Bruta -> Pós-VND)
    # ------------------------------------------------------------------
    feasible_pop: List[Solution] = []
    best_init_pair: Optional[dict] = None

    for rec in raw_records:
        improved = improve_solution(rec["raw_sol"], instance, verbose=False)
        if improved.is_feasible(instance):
            feasible_pop.append(improved)
            if (
                best_init_pair is None
                or improved.total_cost < best_init_pair["vnd_sol"].total_cost
            ):
                best_init_pair = {
                    **rec,
                    "vnd_sol": improved.copy(),
                }

    # ------------------------------------------------------------------
    # Método 3 (RefSet) + Memória de Longo Prazo
    # ------------------------------------------------------------------
    refset = RefSet(b=config.b, b1_ratio=config.b1_ratio)
    refset.build(feasible_pop, verbose=False)

    best_global_cost = refset.best.solution.total_cost
    edge_freq: Counter = Counter()
    historical_sigs: Set[EdgeSet] = set()

    def record_memory() -> None:
        for entry in refset.entries:
            historical_sigs.add(entry.edges)
            edge_freq.update(entry.edges)

    record_memory()

    subset_gen = SubsetGenerator(group_priority=config.group_priority)
    iterations = 0
    no_improve_iterations = 0
    rebuilds_done = 0

    best_comb_event: Optional[dict] = None
    best_comb_score: Optional[Tuple] = None

    # ------------------------------------------------------------------
    # Loop Principal: M4 -> M5 -> M2 -> M3 + Rebuild
    # ------------------------------------------------------------------
    while True:
        pairs = subset_gen.generate(refset, verbose=False)

        if not pairs:
            record_memory()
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
            improved_rebuild = [
                imp
                for cand in raw_rebuild
                if (imp := improve_solution(cand, instance, verbose=False)).is_feasible(instance)
            ]
            added, _ = refset.rebuild(
                improved_rebuild,
                exclude_signatures=historical_sigs,
                verbose=False,
            )
            if added == 0:
                break
            if refset.best.solution.total_cost < best_global_cost:
                best_global_cost = refset.best.solution.total_cost
                no_improve_iterations = 0
            record_memory()
            rebuilds_done += 1
            continue

        iterations += 1
        candidates: List[Tuple[Solution, str]] = []

        for pair in pairs:
            sol_a = pair.parent_a.solution
            sol_b = pair.parent_b.solution
            seen_child_sigs = {pair.parent_a.edges, pair.parent_b.edges}

            orders = [(sol_a, sol_b)]
            if config.symmetric_combination:
                orders.append((sol_b, sol_a))

            for p1, p2 in orders:
                raw_child, route_origins, orphans = _combine_solutions_traced(p1, p2, instance)
                sig = solution_edges(raw_child)
                if sig in seen_child_sigs:
                    continue
                seen_child_sigs.add(sig)

                improved = improve_solution(raw_child, instance, verbose=False)
                if not improved.is_feasible(instance):
                    continue

                candidates.append((improved, pair.group))

                # Seleciona o evento de combinação mais representativo para o storyboard:
                # prioriza combinações que quebraram o recorde global (ou superaram ambos os pais)
                best_parent_cost = min(p1.total_cost, p2.total_cost)
                beats_global = improved.total_cost < best_global_cost
                beats_both = improved.total_cost < best_parent_cost
                gain_over_parents = best_parent_cost - improved.total_cost

                event_score = (
                    1 if beats_global else 0,
                    1 if beats_both else 0,
                    -improved.total_cost,
                    gain_over_parents,
                )
                if best_comb_score is None or event_score > best_comb_score:
                    best_comb_score = event_score
                    best_comb_event = {
                        "iteration": iterations,
                        "rebuild": rebuilds_done,
                        "group": pair.group,
                        "parent_1": p1.copy(),
                        "parent_2": p2.copy(),
                        "raw_child": raw_child.copy(),
                        "route_origins": list(route_origins),
                        "orphans": set(orphans),
                        "improved_child": improved.copy(),
                    }

        candidates.sort(key=lambda item: item[0].total_cost)
        accepted = 0
        for cand_sol, _ in candidates:
            if refset.try_add(cand_sol):
                accepted += 1
        if accepted > 0:
            record_memory()

        if refset.best.solution.total_cost < best_global_cost:
            best_global_cost = refset.best.solution.total_cost
            no_improve_iterations = 0
        else:
            no_improve_iterations += 1

        if config.max_iterations is not None and iterations >= config.max_iterations:
            break
        if (
            config.max_no_improve_iterations is not None
            and no_improve_iterations >= config.max_no_improve_iterations
        ):
            break

    return {
        "best_init_pair": best_init_pair,
        "best_comb_event": best_comb_event,
        "final_best": refset.best.solution.copy(),
        "total_iterations": iterations,
        "total_rebuilds": rebuilds_done,
    }


def _compute_axis_bounds(instance: CVRPInstance) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xs = instance.coords[:, 0]
    ys = instance.coords[:, 1]
    pad_x = max(2.0, (xs.max() - xs.min()) * 0.08)
    pad_y = max(2.0, (ys.max() - ys.min()) * 0.08)
    return (float(xs.min() - pad_x), float(xs.max() + pad_x)), (
        float(ys.min() - pad_y),
        float(ys.max() + pad_y),
    )


def _draw_standard_solution(
    ax,
    instance: CVRPInstance,
    sol: Solution,
    title: str,
    subtitle: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    sweep_angle_deg: Optional[float] = None,
    highlight_overflow: bool = False,
    fixed_color: Optional[str] = None,
) -> None:
    """Desenha uma solução do CVRP com estilo limpo e consistente."""
    coords = instance.coords
    depot = instance.depot
    dx, dy = coords[depot]
    K = instance.num_vehicles
    show_labels = instance.dimension <= 45

    # Raio polar opcional indicando o ângulo de corte do Método 1
    if sweep_angle_deg is not None:
        rad = math.radians(sweep_angle_deg)
        max_r = max(xlim[1] - xlim[0], ylim[1] - ylim[0]) * 0.65
        ax.plot(
            [dx, dx + max_r * math.cos(rad)],
            [dy, dy + max_r * math.sin(rad)],
            linestyle=":",
            color="#374151",
            linewidth=1.5,
            zorder=1,
        )

    cmap = plt.get_cmap("tab10" if len(sol.routes) <= 10 else "tab20")
    for idx, route in enumerate(sol.routes):
        if not route.customers:
            continue
        is_extra = highlight_overflow and idx >= K
        color = "#dc2626" if is_extra else (fixed_color if fixed_color else cmap(idx % cmap.N))
        ls = "--" if is_extra else "-"
        lw = 1.9 if not is_extra else 1.6

        seq = [depot] + route.customers + [depot]
        xs = [coords[n][0] for n in seq]
        ys = [coords[n][1] for n in seq]
        ax.plot(xs, ys, linestyle=ls, marker="o", color=color, linewidth=lw, markersize=4.5, zorder=2)

        if show_labels:
            for c in route.customers:
                ax.annotate(
                    str(c),
                    (coords[c][0], coords[c][1]),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=6.5,
                    color="#374151",
                    zorder=4,
                )

    ax.scatter(
        [dx],
        [dy],
        c="#111827",
        marker="s",
        s=95,
        edgecolors="white",
        linewidths=1.2,
        zorder=5,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(labelsize=8)


def _draw_combination_child(
    ax,
    instance: CVRPInstance,
    raw_child: Solution,
    route_origins: List[str],
    orphans: Set[int],
    title: str,
    subtitle: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
) -> None:
    """
    Desenha o filho bruto do Método 5 colorindo cada rota por sua origem:
      - Azul (#1d4ed8): rota herdada do Pai 1
      - Verde (#059669): rota herdada do Pai 2
      - Cinza (#6b7280): rota aberta por Regret-2 / overflow
      - Anel laranja (#d97706): clientes órfãos reinseridos via Regret-2
    """
    coords = instance.coords
    depot = instance.depot
    dx, dy = coords[depot]
    show_labels = instance.dimension <= 45

    origin_colors = {
        "P1": "#1d4ed8",
        "P2": "#059669",
        "Regret-2": "#6b7280",
    }

    for idx, route in enumerate(raw_child.routes):
        if not route.customers:
            continue
        origin = route_origins[idx] if idx < len(route_origins) else "Regret-2"
        color = origin_colors.get(origin, "#6b7280")
        ls = "--" if origin == "Regret-2" else "-"

        seq = [depot] + route.customers + [depot]
        xs = [coords[n][0] for n in seq]
        ys = [coords[n][1] for n in seq]
        ax.plot(xs, ys, linestyle=ls, marker="o", color=color, linewidth=1.8, markersize=4.5, zorder=2)

        if show_labels:
            for c in route.customers:
                ax.annotate(
                    str(c),
                    (coords[c][0], coords[c][1]),
                    textcoords="offset points",
                    xytext=(3, 3),
                    fontsize=6.5,
                    color="#374151",
                    zorder=5,
                )

    # Destaca todos os clientes órfãos reinseridos pelo Regret-2
    if orphans:
        ox = [coords[c][0] for c in orphans]
        oy = [coords[c][1] for c in orphans]
        ax.scatter(
            ox,
            oy,
            facecolors="#fef3c7",
            edgecolors="#d97706",
            marker="o",
            s=85,
            linewidths=1.8,
            zorder=4,
        )

    ax.scatter(
        [dx],
        [dy],
        c="#111827",
        marker="s",
        s=95,
        edgecolors="white",
        linewidths=1.2,
        zorder=6,
    )

    legend_handles = [
        Line2D([0], [0], color="#1d4ed8", lw=2, label="Herdada Pai 1"),
        Line2D([0], [0], color="#059669", lw=2, label="Herdada Pai 2"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#fef3c7",
            markeredgecolor="#d97706",
            markeredgewidth=1.6,
            markersize=7,
            label=f"Órfãos Regret-2 ({len(orphans)})",
        ),
    ]
    ax.legend(handles=legend_handles, loc="best", fontsize=7.5, frameon=True, framealpha=0.92)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(labelsize=8)


def save_pipeline_storyboard(instance: CVRPInstance, trace: dict, out_path: Path) -> None:
    """Gera a figura 2x2: M1 (Bruta) -> M2 (VND) -> M5 (Combinação) -> Final."""
    bks = CVRPLIB_BKS.get(instance.name)
    xlim, ylim = _compute_axis_bounds(instance)

    init_info = trace["best_init_pair"]
    comb = trace["best_comb_event"]
    final_sol = trace["final_best"]

    raw_sol = init_info["raw_sol"]
    vnd_sol = init_info["vnd_sol"]

    def gap_txt(cost: int) -> str:
        return f" | Gap={(cost - bks) / bks * 100:.2f}%" if bks else ""

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    # Painel 1: Método 1 (Diversificação)
    extra_flag = f" | {len(raw_sol.routes)}/{instance.num_vehicles} rotas" if len(raw_sol.routes) > instance.num_vehicles else ""
    _draw_standard_solution(
        axes[0, 0],
        instance,
        raw_sol,
        title="1. Diversificação — Varredura Polar (Método 1)",
        subtitle=(
            f"Corte {init_info['angle_deg']:.1f}° ({init_info['direction']}) | "
            f"Custo = {raw_sol.total_cost}{gap_txt(raw_sol.total_cost)}{extra_flag}"
        ),
        xlim=xlim,
        ylim=ylim,
        sweep_angle_deg=init_info["angle_deg"],
        highlight_overflow=True,
    )

    # Painel 2: Método 2 (Reparo + VND)
    drop_m2 = (raw_sol.total_cost - vnd_sol.total_cost) / raw_sol.total_cost * 100
    _draw_standard_solution(
        axes[0, 1],
        instance,
        vnd_sol,
        title="2. Melhoria Inicial — Reparo + VND (Método 2)",
        subtitle=(
            f"Custo = {vnd_sol.total_cost}{gap_txt(vnd_sol.total_cost)} "
            f"(−{drop_m2:.1f}% sobre M1 | Entra no RefSet)"
        ),
        xlim=xlim,
        ylim=ylim,
    )

    # Painel 3: Método 5 (Combinação no RefSet)
    if comb is not None:
        _draw_combination_child(
            axes[1, 0],
            instance,
            comb["raw_child"],
            comb["route_origins"],
            comb["orphans"],
            title=f"3. Combinação no RefSet — Rotas + Regret-2 (Iter {comb['iteration']}, {comb['group']})",
            subtitle=(
                f"Pais ({comb['parent_1'].total_cost} + {comb['parent_2'].total_cost}) "
                f"→ Filho bruto = {comb['raw_child'].total_cost} → Pós-VND = {comb['improved_child'].total_cost}"
            ),
            xlim=xlim,
            ylim=ylim,
        )

    # Painel 4: Solução Final
    drop_total = (raw_sol.total_cost - final_sol.total_cost) / raw_sol.total_cost * 100
    _draw_standard_solution(
        axes[1, 1],
        instance,
        final_sol,
        title="4. Solução Final — Scatter Search + Rebuild",
        subtitle=(
            f"Custo = {final_sol.total_cost}{gap_txt(final_sol.total_cost)} "
            f"(−{drop_total:.1f}% total | {trace['total_iterations']} iterações)"
        ),
        xlim=xlim,
        ylim=ylim,
    )

    bks_header = f" | BKS = {bks}" if bks else ""
    fig.suptitle(
        f"Evolução de uma Solução no Pipeline Scatter Search — {instance.name}{bks_header}",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_combination_zoom(instance: CVRPInstance, trace: dict, out_path: Path) -> None:
    """Gera a figura 1x4 (widescreen): Pai 1 + Pai 2 -> Filho Bruto M5 -> Filho Pós-VND."""
    comb = trace["best_comb_event"]
    if comb is None:
        return

    bks = CVRPLIB_BKS.get(instance.name)
    xlim, ylim = _compute_axis_bounds(instance)

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8))

    # Pai 1 (Azul)
    _draw_standard_solution(
        axes[0],
        instance,
        comb["parent_1"],
        title="Pai 1 (RefSet — Âncora)",
        subtitle=f"Custo = {comb['parent_1'].total_cost}",
        xlim=xlim,
        ylim=ylim,
        fixed_color="#1d4ed8",
    )

    # Pai 2 (Verde)
    _draw_standard_solution(
        axes[1],
        instance,
        comb["parent_2"],
        title="Pai 2 (RefSet — Complementar)",
        subtitle=f"Custo = {comb['parent_2'].total_cost}",
        xlim=xlim,
        ylim=ylim,
        fixed_color="#059669",
    )

    # Filho Bruto (Herança A/B + Regret-2)
    _draw_combination_child(
        axes[2],
        instance,
        comb["raw_child"],
        comb["route_origins"],
        comb["orphans"],
        title="Filho Bruto (Método 5)",
        subtitle=f"Herança + Regret-2 | Custo = {comb['raw_child'].total_cost}",
        xlim=xlim,
        ylim=ylim,
    )

    # Filho Pós-VND
    imp_cost = comb["improved_child"].total_cost
    best_p = min(comb["parent_1"].total_cost, comb["parent_2"].total_cost)
    gap_txt = f" | Gap={(imp_cost - bks) / bks * 100:.2f}%" if bks else ""
    _draw_standard_solution(
        axes[3],
        instance,
        comb["improved_child"],
        title="Filho Melhorado (Método 2 — VND)",
        subtitle=f"Custo = {imp_cost} (Δ={imp_cost - best_p:+d} vs melhor pai{gap_txt})",
        xlim=xlim,
        ylim=ylim,
    )

    fig.suptitle(
        f"Anatomia da Combinação no RefSet ({instance.name} | Iteração {comb['iteration']} | Grupo {comb['group']})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    vrp_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_INSTANCE)
    inst = read_vrp_instance(vrp_file)
    bks = CVRPLIB_BKS.get(inst.name)

    print(f"=== SIMULAÇÃO VISUAL DO PIPELINE: {inst.name} (BKS={bks}) ===")
    trace = run_traced_scatter_search(inst, STORY_CONFIG)

    init_info = trace["best_init_pair"]
    comb = trace["best_comb_event"]
    final_sol = trace["final_best"]

    print(
        f"  1. Bruta (M1):   custo={init_info['raw_sol'].total_cost} "
        f"(corte={init_info['angle_deg']:.1f}°, {init_info['direction']})"
    )
    print(f"  2. Pós-VND (M2): custo={init_info['vnd_sol'].total_cost}")
    if comb:
        print(
            f"  3. Combinação:   Iter {comb['iteration']} ({comb['group']}) | "
            f"Pais ({comb['parent_1'].total_cost} + {comb['parent_2'].total_cost}) -> "
            f"Filho bruto={comb['raw_child'].total_cost} ({len(comb['orphans'])} órfãos) -> "
            f"Pós-VND={comb['improved_child'].total_cost}"
        )
    print(
        f"  4. Final (SS):   custo={final_sol.total_cost} "
        f"({trace['total_iterations']} iterações, {trace['total_rebuilds']} rebuilds)"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p1 = OUTPUT_DIR / f"story_pipeline_{inst.name}.png"
    p2 = OUTPUT_DIR / f"story_combination_{inst.name}.png"

    save_pipeline_storyboard(inst, trace, p1)
    save_combination_zoom(inst, trace, p2)

    print(f"\nFiguras salvas em:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()