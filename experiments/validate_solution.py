import math
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Salva figuras direto em arquivo sem travar em janela gráfica
import matplotlib.pyplot as plt

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPLIB_BKS
from src.scatter_search.scatter_search import ScatterSearchConfig, run_scatter_search


OUTPUT_DIR = Path("outputs")

# Mesma configuração calibrada usada no benchmark final
VALIDATOR_CONFIG = ScatterSearchConfig(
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

DEFAULT_TARGETS = [
    "data/raw/B/B-n57-k7.vrp",   # Ocupação extrema: 99,6% da frota
    "data/raw/A/A-n80-k10.vrp",  # Maior instância do Set A
]


def parse_raw_vrp_independently(vrp_path: Path) -> dict:
    """
    Parser 100% independente de src/cvrp/instance_reader.py.
    Lê coordenadas, demandas, capacidade, depósito e K diretamente do arquivo .vrp.
    """
    name = vrp_path.stem
    dimension = 0
    capacity = 0
    num_vehicles = 0
    edge_weight_type = "EUC_2D"
    depot_id = 1

    coords: Dict[int, Tuple[float, float]] = {}
    demands: Dict[int, int] = {}
    section = None

    with open(vrp_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line == "EOF":
                if line == "EOF":
                    break
                continue

            if line.startswith("NODE_COORD_SECTION"):
                section = "COORDS"
                continue
            if line.startswith("DEMAND_SECTION"):
                section = "DEMANDS"
                continue
            if line.startswith("DEPOT_SECTION"):
                section = "DEPOT"
                continue

            if section is None:
                if ":" in line:
                    key, val = [p.strip() for p in line.split(":", 1)]
                else:
                    parts = line.split(maxsplit=1)
                    key = parts[0].strip()
                    val = parts[1].strip() if len(parts) > 1 else ""

                if key == "NAME":
                    name = val
                elif key == "DIMENSION":
                    dimension = int(val)
                elif key == "CAPACITY":
                    capacity = int(val)
                elif key == "EDGE_WEIGHT_TYPE":
                    edge_weight_type = val
                elif key == "VEHICLES":
                    num_vehicles = int(val)
                continue

            parts = line.split()
            if section == "COORDS":
                coords[int(parts[0])] = (float(parts[1]), float(parts[2]))
            elif section == "DEMANDS":
                demands[int(parts[0])] = int(parts[1])
            elif section == "DEPOT":
                val = int(parts[0])
                if val != -1:
                    depot_id = val

    if num_vehicles == 0:
        match = re.search(r"-k(\d+)", name, re.IGNORECASE)
        num_vehicles = int(match.group(1)) if match else dimension - 1

    # Mapeamento de índice interno -> ID original do .vrp
    index_to_orig_id = [depot_id] + [nid for nid in sorted(coords.keys()) if nid != depot_id]

    return {
        "name": name,
        "dimension": dimension,
        "capacity": capacity,
        "num_vehicles": num_vehicles,
        "edge_weight_type": edge_weight_type,
        "depot_id": depot_id,
        "coords": coords,
        "demands": demands,
        "index_to_orig_id": index_to_orig_id,
    }


def raw_euc_2d(p1: Tuple[float, float], p2: Tuple[float, float]) -> int:
    """Convenção oficial TSPLIB/CVRPLIB para EUC_2D: nint(d) = floor(d + 0.5)."""
    return math.floor(math.hypot(p1[0] - p2[0], p1[1] - p2[1]) + 0.5)


def independent_audit(
    raw_data: dict,
    routes_orig_ids: List[List[int]],
    reported_cost: int,
) -> dict:
    """
    Audita todas as restrições do CVRP e recalcula o custo diretamente das
    coordenadas e demandas brutas do arquivo .vrp.
    """
    coords = raw_data["coords"]
    demands = raw_data["demands"]
    depot = raw_data["depot_id"]
    Q = raw_data["capacity"]
    K = raw_data["num_vehicles"]
    expected_customers = set(coords.keys()) - {depot}

    errors: List[str] = []
    visited: set[int] = set()
    route_reports: List[dict] = []
    total_raw_cost = 0
    total_raw_float_cost = 0.0

    # 1. Número de veículos
    if len(routes_orig_ids) > K:
        errors.append(f"Excesso de veículos: {len(routes_orig_ids)} rotas (limite K={K}).")

    # 2. Validação rota a rota
    for r_idx, cust_ids in enumerate(routes_orig_ids, start=1):
        if not cust_ids:
            errors.append(f"Rota #{r_idx} está vazia.")
            continue

        r_load = 0
        r_cost = 0
        r_float_cost = 0.0

        prev = depot
        for cid in cust_ids:
            if cid == depot:
                errors.append(f"Rota #{r_idx} contém o depósito ({depot}) no meio da rota.")
            if cid not in coords:
                errors.append(f"Rota #{r_idx} referencia nó inexistente: {cid}.")
                continue
            if cid in visited:
                errors.append(f"Cliente {cid} visitado mais de uma vez (Rota #{r_idx}).")
            visited.add(cid)

            r_load += demands[cid]
            r_cost += raw_euc_2d(coords[prev], coords[cid])
            r_float_cost += math.hypot(
                coords[prev][0] - coords[cid][0],
                coords[prev][1] - coords[cid][1],
            )
            prev = cid

        # Retorno ao depósito
        r_cost += raw_euc_2d(coords[prev], coords[depot])
        r_float_cost += math.hypot(
            coords[prev][0] - coords[depot][0],
            coords[prev][1] - coords[depot][1],
        )

        if r_load > Q:
            errors.append(f"Rota #{r_idx} excede capacidade: {r_load}/{Q}.")

        total_raw_cost += r_cost
        total_raw_float_cost += r_float_cost
        route_reports.append(
            {
                "route_num": r_idx,
                "customers_orig": cust_ids,
                "load": r_load,
                "cost": r_cost,
                "float_cost": r_float_cost,
            }
        )

    # 3. Cobertura completa dos clientes
    missing = expected_customers - visited
    extra = visited - expected_customers
    if missing:
        errors.append(f"Clientes não atendidos: {sorted(missing)}")
    if extra:
        errors.append(f"Nós inválidos visitados: {sorted(extra)}")

    # 4. Consistência com o custo reportado pelo algoritmo
    if total_raw_cost != reported_cost:
        errors.append(
            f"Divergência de custo: algoritmo reportou {reported_cost}, "
            f"cálculo bruto independente obteve {total_raw_cost}."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "total_raw_cost": total_raw_cost,
        "total_raw_float_cost": total_raw_float_cost,
        "total_load": sum(r["load"] for r in route_reports),
        "fleet_capacity": K * Q,
        "route_reports": route_reports,
    }


def save_cvrplib_sol(
    out_path: Path,
    routes_internal: List[List[int]],
    cost: int,
) -> None:
    """Exporta no formato padrão .sol da CVRPLIB (clientes numerados de 1 a N-1)."""
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, customers in enumerate(routes_internal, start=1):
            seq = " ".join(str(c) for c in customers)
            f.write(f"Route #{idx}: {seq}\n")
        f.write(f"Cost {cost}\n")


def plot_validated_solution(
    raw_data: dict,
    audit: dict,
    bks: int | None,
    out_path: Path,
) -> None:
    """Plota as rotas validadas usando exclusivamente as coordenadas brutas do .vrp."""
    coords = raw_data["coords"]
    depot = raw_data["depot_id"]
    Q = raw_data["capacity"]
    name = raw_data["name"]
    cost = audit["total_raw_cost"]

    cmap = plt.get_cmap("tab10" if len(audit["route_reports"]) <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(10, 7.5))

    dx, dy = coords[depot]

    for i, rep in enumerate(audit["route_reports"]):
        color = cmap(i % cmap.N)
        seq = [depot] + rep["customers_orig"] + [depot]
        xs = [coords[nid][0] for nid in seq]
        ys = [coords[nid][1] for nid in seq]

        label = (
            f"R{rep['route_num']:02d}: "
            f"carga={rep['load']:3d}/{Q} | custo={rep['cost']:3d} ({len(rep['customers_orig'])} cli)"
        )
        ax.plot(xs, ys, "-o", color=color, linewidth=1.7, markersize=5, label=label, zorder=2)

        # Rótulo discreto com o ID original de cada cliente
        for cid in rep["customers_orig"]:
            cx, cy = coords[cid]
            ax.annotate(
                str(cid),
                (cx, cy),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                color="#222222",
                zorder=4,
            )

    # Depósito em destaque
    ax.scatter([dx], [dy], c="crimson", marker="s", s=130, edgecolors="black", linewidths=1.2, zorder=5, label=f"Depósito (ID {depot})")

    gap_str = f" | BKS={bks} (Gap={(cost - bks) / bks * 100:.2f}%)" if bks else ""
    occ = audit["total_load"] / audit["fleet_capacity"] * 100
    status = "VÁLIDA" if audit["valid"] else "INVÁLIDA"

    ax.set_title(
        f"{name} — Auditoria Independente: {status}\n"
        f"Custo Bruto EUC_2D = {cost}{gap_str} | Ocupação Frota = {occ:.1f}%",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Coordenada X")
    ax.set_ylabel("Coordenada Y")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def validate_instance(vrp_file: str) -> bool:
    vrp_path = Path(vrp_file)
    if not vrp_path.exists():
        print(f"[ERRO] Arquivo não encontrado: {vrp_path}")
        return False

    # 1. Executa o otimizador normalmente
    inst = read_vrp_instance(vrp_path)
    bks = CVRPLIB_BKS.get(inst.name)
    print(f"\n=== VALIDANDO {inst.name} (N={inst.dimension}, K={inst.num_vehicles}, Q={inst.capacity}, BKS={bks}) ===")

    res = run_scatter_search(inst, VALIDATOR_CONFIG, verbose=False)
    if res.best_solution is None:
        print("[FALHA] O algoritmo não retornou solução viável.")
        return False

    # 2. Lê o .vrp bruto de forma independente e traduz os índices internos -> IDs originais
    raw_data = parse_raw_vrp_independently(vrp_path)
    idx_to_orig = raw_data["index_to_orig_id"]

    routes_internal = [r.customers for r in res.best_solution.routes]
    routes_orig_ids = [[idx_to_orig[c] for c in r] for r in routes_internal]

    # 3. Auditoria independente completa
    audit = independent_audit(raw_data, routes_orig_ids, res.best_cost)

    print(f"Tempo de execução: {res.elapsed_time:.2f}s | Iterações: {res.iterations} | Motivo: {res.stop_reason}")
    print(f"Custo reportado pelo SS:         {res.best_cost}")
    print(f"Custo bruto independente EUC_2D: {audit['total_raw_cost']} (float sem arred.: {audit['total_raw_float_cost']:.2f})")
    if bks is not None:
        gap = (audit["total_raw_cost"] - bks) / bks * 100
        print(f"BKS oficial CVRPLIB:             {bks} | Gap: {gap:.2f}%")
    print(f"Carga total atendida:            {audit['total_load']}/{audit['fleet_capacity']} ({audit['total_load'] / audit['fleet_capacity'] * 100:.2f}%)")
    print(f"Status da auditoria independente: {'APROVADA (100% VIÁVEL E EXATA)' if audit['valid'] else 'REPROVADA'}")

    if audit["errors"]:
        for err in audit["errors"]:
            print(f"  [!] {err}")

    print("\nDetalhamento por rota (IDs originais do .vrp):")
    depot = raw_data["depot_id"]
    Q = raw_data["capacity"]
    for rep in audit["route_reports"]:
        seq = " -> ".join(str(x) for x in [depot] + rep["customers_orig"] + [depot])
        print(f"  Rota #{rep['route_num']:02d} | carga={rep['load']:3d}/{Q} | custo={rep['cost']:3d} | {seq}")

    # 4. Exporta .sol e gráfico 300 DPI em outputs/
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sol_path = OUTPUT_DIR / f"validation_{inst.name}.sol"
    png_path = OUTPUT_DIR / f"validation_{inst.name}.png"

    save_cvrplib_sol(sol_path, routes_internal, audit["total_raw_cost"])
    plot_validated_solution(raw_data, audit, bks, png_path)
    print(f"\nArquivos gerados: {sol_path} | {png_path}")

    return audit["valid"]


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_TARGETS
    all_ok = True
    for target in targets:
        ok = validate_instance(target)
        all_ok = all_ok and ok

    print("\n" + ("=" * 60))
    print(f"RESUMO DA AUDITORIA INDEPENDENTE: {'TUDO OK' if all_ok else 'HÁ FALHAS!'}")


if __name__ == "__main__":
    main()