import math
import random
from typing import List
from src.cvrp.models import CVRPInstance, Route, Solution


## NÃO VALIDEI NADA DESSE ARQUIVO AINDA

def _order_route_nearest_neighbor(customers: List[int], instance: CVRPInstance) -> List[int]:
    """Ordena os clientes já alocados a um veículo usando vizinho mais próximo a partir do depósito."""
    if len(customers) <= 2:
        return customers

    dist = instance.dist_list
    unvisited = set(customers)
    ordered = []
    curr = instance.depot

    while unvisited:
        nxt = min(unvisited, key=lambda c: dist[curr][c])
        ordered.append(nxt)
        unvisited.remove(nxt)
        curr = nxt

    return ordered


def _try_pack_customers(
    customer_order: List[int],
    instance: CVRPInstance,
    spatial_tiebreak: bool = False,
) -> List[Route] | None:
    """
    Tenta alocar uma sequência de clientes em até K veículos respeitando a capacidade Q.
    Se um cliente não couber diretamente, tenta abrir espaço via troca simples (1-1) entre rotas.
    """
    K = instance.num_vehicles
    Q = instance.capacity
    demands = instance.demand_list
    dist = instance.dist_list

    routes = [Route() for _ in range(K)]
    current_r = 0

    for cust in customer_order:
        q = demands[cust]

        # 1. Tenta inserir na rota atual da sequência (preserva coesão espacial do Sweep)
        if not spatial_tiebreak and routes[current_r].load + q <= Q:
            routes[current_r].customers.append(cust)
            routes[current_r].load += q
            continue

        # 2. Procura a melhor rota viável dentre as K disponíveis
        feasible_routes = [r for r in routes if r.load + q <= Q]
        if feasible_routes:
            if spatial_tiebreak:
                # Escolhe a rota cujo último cliente (ou depósito) está mais próximo de 'cust'
                best_r = min(
                    feasible_routes,
                    key=lambda r: dist[r.customers[-1] if r.customers else 0][cust],
                )
            else:
                # Avança para a próxima rota com espaço ou a de menor folga (Best-Fit)
                best_r = min(feasible_routes, key=lambda r: Q - (r.load + q))
                if routes[current_r].customers and current_r + 1 < K and routes[current_r + 1].load == 0:
                    best_r = routes[current_r + 1]
                    current_r += 1

            best_r.customers.append(cust)
            best_r.load += q
            continue

        # 3. Reparo de empacotamento: tenta mover um cliente já alocado de uma rota r1 para r2
        # para abrir espaço suficiente para 'cust' em r1 (essencial para B-n57-k7 com 99.6% de ocupação)
        repaired = False
        for r1 in routes:
            needed = (r1.load + q) - Q
            for idx_c, existing_c in enumerate(r1.customers):
                q_ex = demands[existing_c]
                if q_ex >= needed:
                    # Verifica se existing_c cabe em alguma outra rota r2
                    for r2 in routes:
                        if r2 is not r1 and r2.load + q_ex <= Q:
                            r1.customers.pop(idx_c)
                            r1.load -= q_ex
                            r2.customers.append(existing_c)
                            r2.load += q_ex

                            r1.customers.append(cust)
                            r1.load += q
                            repaired = True
                            break
                if repaired:
                    break
            if repaired:
                break

        if not repaired:
            return None  # Falhou em empacotar nessa tentativa

    return routes


def generate_sweep_solution(
    instance: CVRPInstance,
    start_angle: float,
    reverse: bool = False,
) -> Solution | None:
    """Gera solução por Varredura Polar a partir de um ângulo base."""
    depot_x, depot_y = instance.coords[instance.depot]
    angles = []

    for c in range(1, instance.dimension):
        dx = instance.coords[c][0] - depot_x
        dy = instance.coords[c][1] - depot_y
        angle = math.atan2(dy, dx)
        # Normaliza o ângulo relativo ao start_angle no intervalo [0, 2*pi)
        rel_angle = (angle - start_angle) % (2 * math.pi)
        angles.append((rel_angle, c))

    angles.sort(reverse=reverse)
    customer_order = [c for _, c in angles]

    routes = _try_pack_customers(customer_order, instance, spatial_tiebreak=False)
    if routes is None:
        return None

    for r in routes:
        r.customers = _order_route_nearest_neighbor(r.customers, instance)

    sol = Solution([r for r in routes if r.customers])
    sol.evaluate(instance)
    return sol


def generate_SeedCluster_solution(
    instance: CVRPInstance,
    rng: random.Random,
) -> Solution | None:
    """
    Ordena clientes por demanda decrescente (com perturbação aleatória) para garantir
    factibilidade em instâncias apertadas, alocando cada cliente ao veículo espacialmente mais próximo.
    """
    demands = instance.demand_list
    customers = list(range(1, instance.dimension))

    # Ordenação First-Fit Decreasing perturbada: clientes maiores primeiro evitam bloqueios no fim
    customers.sort(key=lambda c: demands[c] + rng.uniform(-2.5, 2.5), reverse=True)

    routes = _try_pack_customers(customers, instance, spatial_tiebreak=True)
    if routes is None:
        return None

    for r in routes:
        # Alterna entre ordenação por vizinho mais próximo e uma pequena perturbação
        r.customers = _order_route_nearest_neighbor(r.customers, instance)
        if len(r.customers) >= 4 and rng.random() < 0.35:
            i, j = rng.sample(range(len(r.customers)), 2)
            r.customers[i], r.customers[j] = r.customers[j], r.customers[i]

    sol = Solution([r for r in routes if r.customers])
    sol.evaluate(instance)
    return sol


def generate_grasp_nn_solution(
    instance: CVRPInstance,
    rng: random.Random,
    rcl_size: int = 4,
) -> Solution | None:
    """Constrói rotas via Vizinho Mais Próximo Randomizado (Lista Restrita de Candidatos)."""
    K = instance.num_vehicles
    Q = instance.capacity
    demands = instance.demand_list
    neighbors = instance.nearest_neighbors

    unvisited = set(range(1, instance.dimension))
    routes: List[Route] = []

    for _ in range(K):
        if not unvisited:
            break
        route = Route()
        # Escolhe o primeiro cliente da rota de forma aleatória dentre os não visitados
        curr = rng.choice(tuple(unvisited))
        route.customers.append(curr)
        route.load += demands[curr]
        unvisited.remove(curr)

        while unvisited:
            # Filtra os vizinhos mais próximos de 'curr' que ainda não foram visitados e cabem no veículo
            candidates = [
                nxt for nxt in neighbors[curr]
                if nxt in unvisited and route.load + demands[nxt] <= Q
            ][:rcl_size]

            if not candidates:
                break

            chosen = rng.choice(candidates)
            route.customers.append(chosen)
            route.load += demands[chosen]
            unvisited.remove(chosen)
            curr = chosen

        routes.append(route)

    # Se sobraram clientes (comum quando OCUP > 95%), retorna None para acionar o fallback FFD
    if unvisited:
        return None

    sol = Solution(routes)
    sol.evaluate(instance)
    return sol


def generate_diverse_population(
    instance: CVRPInstance,
    pop_size: int = 40,
    seed: int = 42,
) -> List[Solution]:
    """
    Método 1 do Scatter Search: Gera um conjunto inicial de soluções viáveis e diversas.
    Garante ausência de soluções duplicadas (mesmo conjunto de arcos).
    """
    rng = random.Random(seed)
    population: List[Solution] = []
    seen_arc_signatures: set[frozenset] = set()

    def _add_if_unique(sol: Solution | None) -> bool:
        if sol is None or not sol.is_feasible(instance):
            return False
        sig = frozenset(sol.get_arcs())
        if sig in seen_arc_signatures:
            return False
        seen_arc_signatures.add(sig)
        population.append(sol)
        return True

    # 1. Tenta gerar soluções sistemáticas por Varredura Polar (Sweep) em diferentes ângulos
    num_sweeps = pop_size // 2
    for i in range(num_sweeps):
        angle = (2 * math.pi * i) / num_sweeps
        _add_if_unique(generate_sweep_solution(instance, angle, reverse=(i % 2 == 1)))

    # 2. Preenche o restante alternando entre GRASP-NN e Empacotamento Espacial (SeedCluster)
    attempts = 0
    max_attempts = pop_size * 30

    while len(population) < pop_size and attempts < max_attempts:
        attempts += 1
        if attempts % 2 == 0:
            sol = generate_grasp_nn_solution(instance, rng, rcl_size=rng.randint(2, 6))
        else:
            sol = generate_SeedCluster_solution(instance, rng)

        _add_if_unique(sol)

    # 3. Fallback de segurança extrema (ex: B-n57-k7 com 99.6% de ocupação):
    # Usa First-Fit Decreasing estrito na demanda com desempate aleatório
    fallback_attempts = 0
    while len(population) < pop_size and fallback_attempts < pop_size * 50:
        fallback_attempts += 1
        customers = list(range(1, instance.dimension))
        rng.shuffle(customers)
        customers.sort(key=lambda c: instance.demand_list[c], reverse=True)

        routes = _try_pack_customers(customers, instance, spatial_tiebreak=rng.choice([True, False]))
        if routes is not None:
            for r in routes:
                if rng.random() < 0.5:
                    r.customers = _order_route_nearest_neighbor(r.customers, instance)
                else:
                    rng.shuffle(r.customers)
            sol = Solution([r for r in routes if r.customers])
            sol.evaluate(instance)
            _add_if_unique(sol)

    return population