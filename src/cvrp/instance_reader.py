from pathlib import Path
import re
import math
import numpy as np
from src.cvrp.models import CVRPInstance


def read_vrp_instance(file_path: str | Path, round_distances: bool = True) -> CVRPInstance:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de instância não encontrado: {path}")

    name = path.stem
    dimension = 0
    capacity = 0
    edge_weight_type = "EUC_2D"
    num_vehicles = 0

    raw_coords = {}
    raw_demands = {}
    depot_id = 1

    section = None

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line == "EOF":
                if line == "EOF":
                    break
                continue

            # Transição de seções do padrão TSPLIB/CVRPLIB
            if line.startswith("NODE_COORD_SECTION"):
                section = "COORDS"
                continue
            elif line.startswith("DEMAND_SECTION"):
                section = "DEMANDS"
                continue
            elif line.startswith("DEPOT_SECTION"):
                section = "DEPOT"
                continue

            # Leitura do cabeçalho
            if section is None:
                if ":" in line:
                    key, val = [part.strip() for part in line.split(":", 1)]
                else:
                    parts = line.split(maxsplit=1)
                    key, val = parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""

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

            # Leitura das seções de dados
            parts = line.split()
            if section == "COORDS":
                node_id = int(parts[0])
                raw_coords[node_id] = (float(parts[1]), float(parts[2]))
            elif section == "DEMANDS":
                node_id = int(parts[0])
                raw_demands[node_id] = int(parts[1])
            elif section == "DEPOT":
                val = int(parts[0])
                if val != -1:
                    depot_id = val

    # Extrai K do nome (ex: 'A-n33-k5' -> 5) caso não haja tag explícita
    if num_vehicles == 0:
        match = re.search(r"-k(\d+)", name, re.IGNORECASE)
        if match:
            num_vehicles = int(match.group(1))
        else:
            num_vehicles = dimension - 1  # Fallback seguro se não especificado

    # Reordena garantindo que o depósito seja sempre o índice 0
    node_order = [depot_id] + [i for i in sorted(raw_coords.keys()) if i != depot_id]

    coords = np.zeros((dimension, 2), dtype=np.float64)
    demands = np.zeros(dimension, dtype=np.int32)

    for new_idx, orig_id in enumerate(node_order):
        coords[new_idx] = raw_coords[orig_id]
        demands[new_idx] = raw_demands.get(orig_id, 0)

    # Cálculo vetorizado da matriz de distâncias Euclidianas
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_float = np.sqrt(np.sum(diff ** 2, axis=-1))

    if round_distances and edge_weight_type == "EUC_2D":
        # Convenção oficial TSPLIB/CVRPLIB: nint(d) = floor(d + 0.5)
        dist_matrix = np.floor(dist_float + 0.5).astype(np.int32)
    else:
        dist_matrix = dist_float

    # Pré-computa vizinhos mais próximos (apenas entre clientes 1..N-1) para cada vértice
    nearest_neighbors = []
    for i in range(dimension):
        # Ordena todos os clientes exceto o próprio nó i e o depósito 0
        candidates = [j for j in range(1, dimension) if j != i]
        candidates.sort(key=lambda j: dist_matrix[i, j])
        nearest_neighbors.append(candidates)

    return CVRPInstance(
        name=name,
        dimension=dimension,
        num_vehicles=num_vehicles,
        capacity=capacity,
        edge_weight_type=edge_weight_type,
        coords=coords,
        demands=demands,
        dist_matrix=dist_matrix,
        nearest_neighbors=nearest_neighbors,
        dist_list=dist_matrix.tolist(),
        demand_list=demands.tolist(),
        depot=0,
    )