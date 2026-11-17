import csv
from pathlib import Path
import re
import sys

# Garante que a raiz do projeto esteja no sys.path para importar src.cvrp
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPInstance


def read_bks_from_sol(vrp_path: Path) -> int | None:
    """Procura um arquivo .sol correspondente na mesma subpasta e extrai o BKS."""
    sol_path = vrp_path.with_suffix(".sol")
    if not sol_path.exists():
        return None

    with open(sol_path, "r", encoding="utf-8") as f:
        for line in f:
            match = re.search(r"Cost\s+(\d+(?:\.\d+)?)", line, re.IGNORECASE)
            if match:
                return int(float(match.group(1)))
    return None


def validate_instance_sanity(inst: CVRPInstance) -> list[str]:
    """Verifica se a estrutura carregada respeita as restrições básicas do CVRP."""
    warnings = []
    total_demand = int(inst.demands.sum())
    max_demand = int(inst.demands.max())
    fleet_capacity = inst.num_vehicles * inst.capacity

    if inst.demands[inst.depot] != 0:
        warnings.append(f"Depósito com demanda != 0 ({inst.demands[inst.depot]})")
    if max_demand > inst.capacity:
        warnings.append(f"Demanda máxima ({max_demand}) > Q ({inst.capacity})")
    if total_demand > fleet_capacity:
        warnings.append(f"Demanda total ({total_demand}) > K*Q ({fleet_capacity})")
    if inst.dist_matrix.shape != (inst.dimension, inst.dimension):
        warnings.append("Dimensão incorreta na matriz de distâncias")
    if len(inst.nearest_neighbors[0]) != inst.num_customers:
        warnings.append("Lista de vizinhos incompleta")

    return warnings


def natural_sort_key(vrp_path: Path) -> tuple[str, int, str]:
    """Ordena primeiro pela subpasta (A, B, F) e depois pelo tamanho N no nome do arquivo."""
    folder = vrp_path.parent.name
    match = re.search(r"-n(\d+)", vrp_path.stem, re.IGNORECASE)
    n_val = int(match.group(1)) if match else 0
    return (folder, n_val, vrp_path.stem)


def inspect_all_instances(
    raw_dir: Path = PROJECT_ROOT / "data" / "raw",
    output_csv: Path = PROJECT_ROOT / "data" / "instances_summary.csv",
) -> None:
    # rglob("*.vrp") busca recursivamente dentro de data/raw/A, data/raw/B, data/raw/F, etc.
    vrp_files = sorted(raw_dir.rglob("*.vrp"), key=natural_sort_key)

    if not vrp_files:
        print(f"Nenhum arquivo .vrp encontrado nas subpastas de: {raw_dir}")
        return

    summary_rows = []
    current_set = None

    header = (
        f"{'SET':<4} | {'INSTÂNCIA':<16} | {'N':>4} | {'CLI(n)':>6} | {'K':>3} | "
        f"{'CAP(Q)':>6} | {'DEM.TOT':>7} | {'OCUP(%)':>7} | {'BKS':>6} | {'STATUS'}"
    )
    print("=" * len(header))
    print(header)
    print("=" * len(header))

    for vrp_file in vrp_files:
        benchmark_set = vrp_file.parent.name if vrp_file.parent != raw_dir else "-"

        # Imprime uma linha divisória sempre que mudar de pasta (A -> B -> F)
        if current_set is not None and benchmark_set != current_set:
            print("-" * len(header))
        current_set = benchmark_set

        try:
            inst = read_vrp_instance(vrp_file)
            bks = read_bks_from_sol(vrp_file)
            warnings = validate_instance_sanity(inst)

            total_demand = int(inst.demands.sum())
            max_demand = int(inst.demands.max())
            min_demand = int(inst.demands[1:].min()) if inst.num_customers > 0 else 0
            fleet_capacity = inst.num_vehicles * inst.capacity
            occupancy_pct = (total_demand / fleet_capacity * 100) if fleet_capacity > 0 else 0.0

            status = "OK" if not warnings else "ALERTA: " + "; ".join(warnings)
            bks_str = str(bks) if bks is not None else "-"

            print(
                f"{benchmark_set:<4} | {inst.name:<16} | {inst.dimension:>4} | "
                f"{inst.num_customers:>6} | {inst.num_vehicles:>3} | {inst.capacity:>6} | "
                f"{total_demand:>7} | {occupancy_pct:>6.1f}% | {bks_str:>6} | {status}"
            )

            summary_rows.append({
                "benchmark_set": benchmark_set,
                "instance": inst.name,
                "relative_path": str(vrp_file.relative_to(PROJECT_ROOT)),
                "dimension_N": inst.dimension,
                "customers_n": inst.num_customers,
                "vehicles_K": inst.num_vehicles,
                "capacity_Q": inst.capacity,
                "edge_weight_type": inst.edge_weight_type,
                "total_demand": total_demand,
                "min_customer_demand": min_demand,
                "max_customer_demand": max_demand,
                "fleet_capacity": fleet_capacity,
                "fleet_occupancy_pct": round(occupancy_pct, 2),
                "bks": bks if bks is not None else "",
                "status": status,
            })

        except Exception as e:
            print(f"{benchmark_set:<4} | {vrp_file.stem:<16} | ERRO AO LER ARQUIVO: {e}")

    print("=" * len(header))

    if summary_rows:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nTotal de {len(summary_rows)} instâncias processadas.")
        print(f"Resumo salvo em: {output_csv}")


if __name__ == "__main__":
    inspect_all_instances()