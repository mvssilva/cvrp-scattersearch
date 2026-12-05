from typing import List, Set, Tuple

from src.cvrp.models import CVRPInstance, Route, Solution
from src.scatter_search.improvement import best_insertion
from src.scatter_search.refset import solution_edges
from src.scatter_search.subset_generation import SolutionPair


def _route_efficiency(route: Route) -> float:
    """Custo médio por cliente na rota (menor = bloco espacial mais compacto)."""
    if not route.customers:
        return float("inf")
    return route.cost / len(route.customers)


def _select_next_route(
    parent_routes: List[Route],
    used_indices: Set[int],
    covered: Set[int],
) -> Tuple[int, List[int]] | None:
    """
    Escolhe a melhor rota ainda não utilizada do pai ativo, priorizando:
      1. Menor fração de sobreposição com clientes já cobertos (preserva blocos limpos).
      2. Melhor eficiência espacial (custo médio por cliente da rota original).
    Retorna (indice_da_rota, lista_de_clientes_ainda_nao_cobertos) ou None.
    """
    best_choice = None  # (overlap_ratio, efficiency, -len(uncovered), idx, uncovered)

    for idx, route in enumerate(parent_routes):
        if idx in used_indices or not route.customers:
            continue

        uncovered = [c for c in route.customers if c not in covered]
        if not uncovered:
            continue

        overlap_ratio = 1.0 - (len(uncovered) / len(route.customers))
        eff = _route_efficiency(route)
        key = (overlap_ratio, eff, -len(uncovered))

        if best_choice is None or key < best_choice[0]:
            best_choice = (key, idx, uncovered)

    if best_choice is None:
        return None
    return best_choice[1], best_choice[2]


def _inherit_routes(
    first_parent: Solution,
    second_parent: Solution,
    instance: CVRPInstance,
) -> Tuple[List[Route], List[int]]:
    """
    Etapa 1: Herança alternada de até K rotas (first -> second -> first -> ...),
    removendo clientes duplicados e retornando (rotas_parciais, clientes_orfaos).
    """
    K = instance.num_vehicles
    parents = [first_parent.routes, second_parent.routes]
    used: List[Set[int]] = [set(), set()]
    covered: Set[int] = set()
    child_routes: List[Route] = []

    turn = 0
    while len(child_routes) < K:
        choice = _select_next_route(parents[turn], used[turn], covered)
        if choice is None:
            # Tenta o outro pai caso o pai da vez não tenha mais rotas com clientes inéditos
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
        covered.update(uncovered)

        turn = 1 - turn

    orphans = [c for c in range(1, instance.dimension) if c not in covered]
    return child_routes, orphans


def _reinsert_regret2(
    routes: List[Route],
    orphans: List[int],
    instance: CVRPInstance,
) -> List[int]:
    """
    Etapa 2: Reinserção iterativa via Regret-2 (Ropke & Pisinger, 2006).
    Modifica 'routes' no lugar e retorna eventual lista de clientes que não
    couberam em nenhuma das K rotas reais.
    """
    K = instance.num_vehicles
    Q = instance.capacity
    demands = instance.demand_list
    dist = instance.dist_list
    depot = instance.depot

    remaining = list(orphans)
    unplaceable: List[int] = []

    while remaining:
        best_pick = None  # (priority_tuple, cust, target_route_idx_or_None, pos, delta)
        still_feasible: List[int] = []

        for cust in remaining:
            q_c = demands[cust]
            options: List[Tuple[int, int | None, int]] = []  # (delta, route_idx, pos)

            for r_idx, route in enumerate(routes):
                if route.load + q_c <= Q:
                    delta, pos = best_insertion(route, cust, instance)
                    options.append((delta, r_idx, pos))

            # Se ainda há caminhões reais não abertos (< K), considera abrir rota nova
            if len(routes) < K:
                new_route_delta = dist[depot][cust] + dist[cust][depot]
                options.append((new_route_delta, None, 0))

            if not options:
                unplaceable.append(cust)
                continue

            still_feasible.append(cust)
            options.sort(key=lambda item: item[0])

            delta_1, r_idx_1, pos_1 = options[0]
            if len(options) == 1:
                # Cliente crítico: só cabe em 1 rota (prioridade máxima; desempata por demanda)
                priority = (1, q_c, -delta_1)
            else:
                delta_2 = options[1][0]
                regret = delta_2 - delta_1
                priority = (0, regret, -delta_1)

            if best_pick is None or priority > best_pick[0]:
                best_pick = (priority, cust, r_idx_1, pos_1, delta_1)

        remaining = still_feasible
        if best_pick is None:
            break

        _, chosen_cust, r_idx, pos, delta = best_pick
        q_chosen = demands[chosen_cust]

        if r_idx is None:
            routes.append(Route(customers=[chosen_cust], load=q_chosen, cost=delta))
        else:
            target = routes[r_idx]
            target.customers.insert(pos, chosen_cust)
            target.load += q_chosen
            target.cost += delta

        remaining.remove(chosen_cust)

    return unplaceable


def _pack_overflow_routes(
    unplaceable: List[int],
    routes: List[Route],
    instance: CVRPInstance,
) -> None:
    """
    Etapa 3: Empacota órfãos excedentes em rotas provisórias (> K) respeitando Q,
    seguindo exatamente o contrato esperado por repair_solution() no Método 2.
    """
    if not unplaceable:
        return

    Q = instance.capacity
    demands = instance.demand_list
    extra_routes: List[Route] = []

    # First-Fit Decreasing: clientes mais pesados primeiro para gerar menos rotas extras
    for cust in sorted(unplaceable, key=lambda c: demands[c], reverse=True):
        q_c = demands[cust]
        best_extra = None
        best_pos = 0
        best_delta = float("inf")

        for er in extra_routes:
            if er.load + q_c <= Q:
                delta, pos = best_insertion(er, cust, instance)
                if delta < best_delta:
                    best_delta = delta
                    best_extra = er
                    best_pos = pos

        if best_extra is not None:
            best_extra.customers.insert(best_pos, cust)
            best_extra.load += q_c
        else:
            extra_routes.append(Route(customers=[cust], load=q_c))

    routes.extend(extra_routes)


def combine_solutions(
    first_parent: Solution,
    second_parent: Solution,
    instance: CVRPInstance,
) -> Solution:
    """Combina dois pais (iniciando a herança por first_parent) via Rotas + Regret-2."""
    routes, orphans = _inherit_routes(first_parent, second_parent, instance)
    unplaceable = _reinsert_regret2(routes, orphans, instance)
    _pack_overflow_routes(unplaceable, routes, instance)

    child = Solution(routes)
    child.evaluate(instance)
    return child


def combine_pair(
    pair: SolutionPair,
    instance: CVRPInstance,
    symmetric: bool = True,
) -> List[Solution]:
    """
    Método 5 do Scatter Search (Combinação por Rotas + Regret-2).

    Quando symmetric=True, gera até 2 filhos complementares por par:
      - Filho 1 ancorado em parent_a (melhor pai)
      - Filho 2 ancorado em parent_b
    Filtra filhos estruturalmente idênticos entre si ou aos próprios pais
    antes de enviá-los ao Método 2 (VND).
    """
    sol_a = pair.parent_a.solution
    sol_b = pair.parent_b.solution

    parent_sigs = {pair.parent_a.edges, pair.parent_b.edges}
    seen_sigs = set(parent_sigs)
    children: List[Solution] = []

    orders = [(sol_a, sol_b)]
    if symmetric:
        orders.append((sol_b, sol_a))

    for p1, p2 in orders:
        child = combine_solutions(p1, p2, instance)
        sig = solution_edges(child)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            children.append(child)

    return children