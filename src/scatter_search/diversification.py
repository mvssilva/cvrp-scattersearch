import math
from typing import List, Tuple
from src.cvrp.models import CVRPInstance, Route, Solution
from collections import Counter
import random
from typing import Optional, Set, Tuple


def get_polar_angles(instance: CVRPInstance, verbose: bool = False) -> List[Tuple[float, int]]:
    """
    Calcula o ângulo polar de cada cliente em relação ao depósito no intervalo [0°, 360°),
    ordenado no sentido anti-horário (Q1 -> Q2 -> Q3 -> Q4).
    """
    depot_x, depot_y = instance.coords[instance.depot]
    angles: List[Tuple[float, int]] = []

    for c in range(1, instance.dimension):
        dx = instance.coords[c][0] - depot_x
        dy = instance.coords[c][1] - depot_y
        angle_deg = math.degrees(math.atan2(dy, dx)) % 360
        angles.append((angle_deg, c))

    angles.sort(key=lambda item: item[0])

    if verbose:
        print("=== ANEL POLAR (0° a 360°) ===")
        for idx, (angle, c) in enumerate(angles):
            x, y = instance.coords[c]
            q = instance.demand_list[c]
            quad = int(angle // 90) + 1
            print(f"  pos {idx:2d} | Q{quad} | ângulo={angle:6.1f}° | cliente {c:2d} | coord=({x:5.1f}, {y:5.1f}) | demanda={q}")

    return angles

def get_start_indices(num_customers: int, proportion: float = 0.5) -> List[int]:
    """
    Escolhe índices de clientes igualmente espaçados no anel polar,
    garantindo que cada corte comece em um cliente diferente.
    """
    num_cuts = min(num_customers, max(1, int(num_customers * proportion)))
    return [int(i * num_customers / num_cuts) for i in range(num_cuts)]

def build_solution_from_order(
    customer_order: List[int],
    instance: CVRPInstance,
) -> Solution:
    """
    Acomoda os clientes nos veículos respeitando a capacidade Q:
    1. Tenta manter na rota atual (preserva a fatia angular).
    2. Se não couber e ainda houver caminhões (< K), abre um novo.
    3. Se já atingiu K caminhões, tenta reaproveitar folga no caminhão real mais próximo.
    4. Só se não couber em nenhum dos K reais, cria/usa caminhão fictício provisório.
    """
    K = instance.num_vehicles
    Q = instance.capacity
    demands = instance.demand_list
    dist = instance.dist_list

    routes: List[Route] = []

    for cust in customer_order:
        q = demands[cust]

        # 1. Mantém na rota atual enquanto ainda estivermos nos K caminhões reais
        if routes and len(routes) <= K and routes[-1].load + q <= Q:
            routes[-1].customers.append(cust)
            routes[-1].load += q
            continue

        # 2. Ainda há caminhões reais disponíveis: abre o próximo
        if len(routes) < K:
            routes.append(Route(customers=[cust], load=q))
            continue

        # 3. Já abrimos os K caminhões: tenta encaixar em algum caminhão real com folga
        real_feasible = [r for r in routes[:K] if r.load + q <= Q]
        if real_feasible:
            best_route = min(real_feasible, key=lambda r: dist[r.customers[-1]][cust])
            best_route.customers.append(cust)
            best_route.load += q
            continue

        # 4. Não coube em nenhum dos K caminhões reais: usa ou cria caminhão fictício
        extra_feasible = [r for r in routes[K:] if r.load + q <= Q]
        if extra_feasible:
            best_extra = min(extra_feasible, key=lambda r: dist[r.customers[-1]][cust])
            best_extra.customers.append(cust)
            best_extra.load += q
        else:
            routes.append(Route(customers=[cust], load=q))

    sol = Solution(routes)
    sol.evaluate(instance)
    return sol

def generate_diverse_population(
    instance: CVRPInstance,
    proportion: float = 0.5,
    bidirectional: bool = True,
    verbose: bool = False,
) -> List[Solution]:
    """
    Método 1 do Scatter Search (Diversificação):
    Gera a população inicial P cortando o anel polar diretamente em clientes
    igualmente espaçados (proporcional a N), varrendo no sentido anti-horário
    e (opcionalmente) no sentido horário, removendo soluções duplicadas.
    """
    polar_angles = get_polar_angles(instance, verbose=verbose)
    ordered_customers = [c for _, c in polar_angles]
    start_indices = get_start_indices(instance.num_customers, proportion=proportion)

    directions = [("ANTI-HORÁRIO", False)]
    if bidirectional:
        directions.append(("HORÁRIO", True))

    population: List[Solution] = []
    seen_signatures: set[frozenset] = set()

    for direction_label, reverse in directions:
        if verbose:
            print(f"\n=== VARREDURA: SENTIDO {direction_label} ===")

        for idx in start_indices:
            start_angle, start_cust = polar_angles[idx]

            # Radar começa no cliente escolhido e dá a volta completa de 360°
            if not reverse:
                order = ordered_customers[idx:] + ordered_customers[:idx]
            else:
                order = ordered_customers[idx::-1] + ordered_customers[:idx:-1]

            sol = build_solution_from_order(order, instance)

            # Normaliza arcos como arestas não-direcionadas para filtrar rotas espelhadas
            signature = frozenset((min(u, v), max(u, v)) for u, v in sol.get_arcs())
            if signature in seen_signatures:
                if verbose:
                    print(
                        f"  [{direction_label} | pos={idx:2d} | cliente {start_cust:2d} ({start_angle:5.1f}°)] "
                        f"DESCARTADA (duplicada)"
                    )
                continue

            seen_signatures.add(signature)
            population.append(sol)

            if verbose:
                status = (
                    "VIÁVEL"
                    if sol.is_feasible(instance)
                    else f"EXTRA ({len(sol.routes)}/{instance.num_vehicles} rotas)"
                )
                print(
                    f"  [{direction_label} | pos={idx:2d} | cliente {start_cust:2d} ({start_angle:5.1f}°)] "
                    f"ACEITA | {status} | Custo: {sol.total_cost}"
                )
                for r_idx, r in enumerate(sol.routes, start=1):
                    print(
                        f"      Caminhão {r_idx}: {r.customers} | carga={r.load}/{instance.capacity} | custo={r.cost}"
                    )

    return population

def _best_insertion_penalized(
    route: Route,
    cust: int,
    instance: CVRPInstance,
    edge_freq: Counter,
    penalty_unit: float,
) -> Tuple[float, int]:
    """Encontra a posição de menor custo penalizado por frequência de arestas."""
    dist = instance.dist_list
    depot = instance.depot
    c_list = route.customers

    if not c_list:
        e = (min(depot, cust), max(depot, cust))
        return 2.0 * (dist[depot][cust] + penalty_unit * edge_freq[e]), 0

    best_score = float("inf")
    best_pos = 0

    for pos in range(len(c_list) + 1):
        prev_node = depot if pos == 0 else c_list[pos - 1]
        next_node = depot if pos == len(c_list) else c_list[pos]

        real_delta = dist[prev_node][cust] + dist[cust][next_node] - dist[prev_node][next_node]
        e1 = (min(prev_node, cust), max(prev_node, cust))
        e2 = (min(cust, next_node), max(cust, next_node))
        score = real_delta + penalty_unit * (edge_freq[e1] + edge_freq[e2])

        if score < best_score:
            best_score = score
            best_pos = pos

    return best_score, best_pos


def _select_customers_frequency(
    sol: Solution,
    num_remove: int,
    edge_freq: Counter,
    rng: random.Random,
    depot: int = 0,
) -> Set[int]:
    """Remove clientes incidentes às arestas mais frequentes no histórico do RefSet."""
    candidates: List[int] = []
    weights: List[float] = []

    for route in sol.routes:
        c_list = route.customers
        n_r = len(c_list)
        for i, c in enumerate(c_list):
            u = depot if i == 0 else c_list[i - 1]
            v = depot if i == n_r - 1 else c_list[i + 1]
            e1 = (min(u, c), max(u, c))
            e2 = (min(c, v), max(c, v))
            candidates.append(c)
            weights.append(float(edge_freq[e1] + edge_freq[e2] + 1))

    removed: Set[int] = set()
    for _ in range(min(num_remove, len(candidates))):
        total_w = sum(weights)
        r = rng.random() * total_w
        acc = 0.0
        chosen_idx = len(candidates) - 1
        for idx, w in enumerate(weights):
            acc += w
            if acc >= r:
                chosen_idx = idx
                break
        removed.add(candidates.pop(chosen_idx))
        weights.pop(chosen_idx)

    return removed


def _select_customers_radial(
    instance: CVRPInstance,
    num_remove: int,
    rng: random.Random,
) -> Set[int]:
    """Remoção relacionada/espacial (Shaw, 1998) usando nearest_neighbors pré-computado."""
    seed_cust = rng.randint(1, instance.num_customers)
    removed: Set[int] = {seed_cust}

    for neighbor in instance.nearest_neighbors[seed_cust]:
        if len(removed) >= num_remove:
            break
        # Pula ocasionalmente (20%) para variar o formato do recorte espacial
        if rng.random() < 0.8:
            removed.add(neighbor)

    # Completa caso o filtro probabilístico deixe faltando algum cliente
    if len(removed) < num_remove:
        for neighbor in instance.nearest_neighbors[seed_cust]:
            if neighbor not in removed:
                removed.add(neighbor)
                if len(removed) >= num_remove:
                    break

    return removed


def _reconstruct_regret2_penalized(
    partial_routes: List[Route],
    removed: List[int],
    instance: CVRPInstance,
    edge_freq: Counter,
    penalty_unit: float,
) -> Solution:
    """Reinsere clientes removidos via Regret-2 penalizado + empacotamento de excedentes."""
    K = instance.num_vehicles
    Q = instance.capacity
    demands = instance.demand_list
    dist = instance.dist_list
    depot = instance.depot

    routes = partial_routes
    remaining = list(removed)
    unplaceable: List[int] = []

    while remaining:
        best_pick = None
        still_feasible: List[int] = []

        for cust in remaining:
            q_c = demands[cust]
            options: List[Tuple[float, Optional[int], int]] = []

            for r_idx, route in enumerate(routes):
                if route.load + q_c <= Q:
                    score, pos = _best_insertion_penalized(
                        route, cust, instance, edge_freq, penalty_unit
                    )
                    options.append((score, r_idx, pos))

            if len(routes) < K:
                e = (min(depot, cust), max(depot, cust))
                new_score = 2.0 * (dist[depot][cust] + penalty_unit * edge_freq[e])
                options.append((new_score, None, 0))

            if not options:
                unplaceable.append(cust)
                continue

            still_feasible.append(cust)
            options.sort(key=lambda item: item[0])

            s1, r_idx_1, pos_1 = options[0]
            if len(options) == 1:
                priority = (1, float(q_c), -s1)
            else:
                priority = (0, options[1][0] - s1, -s1)

            if best_pick is None or priority > best_pick[0]:
                best_pick = (priority, cust, r_idx_1, pos_1)

        remaining = still_feasible
        if best_pick is None:
            break

        _, chosen_cust, r_idx, pos = best_pick
        q_chosen = demands[chosen_cust]

        if r_idx is None:
            routes.append(Route(customers=[chosen_cust], load=q_chosen))
        else:
            routes[r_idx].customers.insert(pos, chosen_cust)
            routes[r_idx].load += q_chosen

        remaining.remove(chosen_cust)

    # Empacota eventuais excedentes em rotas provisórias (<= Q) para o repair_solution
    if unplaceable:
        extra_routes: List[Route] = []
        for cust in sorted(unplaceable, key=lambda c: demands[c], reverse=True):
            q_c = demands[cust]
            target = next((er for er in extra_routes if er.load + q_c <= Q), None)
            if target is not None:
                target.customers.append(cust)
                target.load += q_c
            else:
                extra_routes.append(Route(customers=[cust], load=q_c))
        routes.extend(extra_routes)

    sol = Solution(routes)
    sol.evaluate(instance)
    return sol


def generate_rebuild_pool(
    elite_solutions: List[Solution],
    instance: CVRPInstance,
    edge_freq: Counter,
    pool_size: int,
    destroy_rate: float = 0.30,
    freq_alpha: float = 0.35,
    rng: Optional[random.Random] = None,
) -> List[Solution]:
    """
    Re-invocação do Método 1 para RefSet Rebuilding (Laguna & Martí, 2003):
    Gera um novo conjunto diversificado P' aplicando Ruin-and-Recreate guiado
    por memória de frequência e vizinhança espacial sobre as soluções elite.
    """
    if not elite_solutions or pool_size <= 0:
        return []

    rng = rng or random.Random(42)
    n = instance.num_customers
    num_remove = max(3, min(n - 2, round(n * destroy_rate)))
    max_freq = max(edge_freq.values(), default=1)

    pool: List[Solution] = []
    seen_sigs: Set[frozenset] = set()

    for idx in range(pool_size):
        base = elite_solutions[idx % len(elite_solutions)]

        # Escala invariante à instância baseada no comprimento médio das arestas do elite
        num_edges = max(1, len(base.get_arcs()))
        avg_edge_cost = base.total_cost / num_edges
        penalty_unit = (freq_alpha * avg_edge_cost) / max(1, max_freq)

        # Alterna entre destruição por frequência (Glover) e destruição radial (Shaw)
        if idx % 2 == 0:
            removed_set = _select_customers_frequency(
                base, num_remove, edge_freq, rng, depot=instance.depot
            )
        else:
            removed_set = _select_customers_radial(instance, num_remove, rng)

        partial_routes: List[Route] = []
        for route in base.routes:
            kept = [c for c in route.customers if c not in removed_set]
            if kept:
                r_new = Route(customers=kept)
                r_new.recalculate(instance)
                partial_routes.append(r_new)

        cand = _reconstruct_regret2_penalized(
            partial_routes,
            list(removed_set),
            instance,
            edge_freq,
            penalty_unit,
        )

        sig = frozenset((min(u, v), max(u, v)) for u, v in cand.get_arcs())
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            pool.append(cand)

    return pool