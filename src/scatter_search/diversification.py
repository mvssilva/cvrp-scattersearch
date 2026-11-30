import math
from typing import List, Tuple
from src.cvrp.models import CVRPInstance, Route, Solution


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
    verbose: bool = False,
) -> List[Solution]:
    """
    Método 1 do Scatter Search (Diversificação):
    Gera a população inicial P cortando o anel polar diretamente em clientes
    igualmente espaçados (proporcional a N) e removendo soluções duplicadas.
    """
    polar_angles = get_polar_angles(instance, verbose=verbose)
    ordered_customers = [c for _, c in polar_angles]
    start_indices = get_start_indices(instance.num_customers, proportion=proportion)

    population: List[Solution] = []
    seen_signatures: set[frozenset] = set()

    for idx in start_indices:
        start_angle, start_cust = polar_angles[idx]
        # Radar começa no cliente escolhido e dá a volta completa de 360°
        order = ordered_customers[idx:] + ordered_customers[:idx]
        sol = build_solution_from_order(order, instance)

        signature = frozenset(sol.get_arcs())
        if signature in seen_signatures:
            if verbose:
                print(f"  [Início pos={idx:2d} | cliente {start_cust:2d} ({start_angle:5.1f}°)] DESCARTADA (duplicada)")
            continue

        seen_signatures.add(signature)
        population.append(sol)

        if verbose:
            status = "VIÁVEL" if sol.is_feasible(instance) else f"EXTRA ({len(sol.routes)}/{instance.num_vehicles} rotas)"
            print(f"  [Início pos={idx:2d} | cliente {start_cust:2d} ({start_angle:5.1f}°)] ACEITA | {status} | Custo: {sol.total_cost}")
            for r_idx, r in enumerate(sol.routes, start=1):
                print(f"      Caminhão {r_idx}: {r.customers} | carga={r.load}/{instance.capacity} | custo={r.cost}")

    return population