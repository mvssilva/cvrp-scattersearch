from typing import List, Tuple
from src.cvrp.models import CVRPInstance, Route, Solution


def best_insertion(route: Route, cust: int, instance: CVRPInstance) -> Tuple[int, int]:
    """
    Encontra a posição em 'route' que gera o menor aumento de distância (delta)
    ao inserir o cliente 'cust'. Retorna (menor_delta, melhor_posicao).
    """
    dist = instance.dist_list
    depot = instance.depot
    c_list = route.customers

    if not c_list:
        return dist[depot][cust] + dist[cust][depot], 0

    best_delta = float("inf")
    best_pos = 0

    for pos in range(len(c_list) + 1):
        prev_node = depot if pos == 0 else c_list[pos - 1]
        next_node = depot if pos == len(c_list) else c_list[pos]
        delta = dist[prev_node][cust] + dist[cust][next_node] - dist[prev_node][next_node]
        if delta < best_delta:
            best_delta = delta
            best_pos = pos

    return best_delta, best_pos


def _try_direct_insert(cust: int, routes: List[Route], instance: CVRPInstance) -> bool:
    """Nível 1: Insere 'cust' na melhor posição da melhor rota com folga suficiente."""
    q_c = instance.demand_list[cust]
    Q = instance.capacity

    best_route = None
    best_pos = 0
    best_delta = float("inf")

    for r in routes:
        if r.load + q_c <= Q:
            delta, pos = best_insertion(r, cust, instance)
            if delta < best_delta:
                best_delta = delta
                best_route = r
                best_pos = pos

    if best_route is not None:
        best_route.customers.insert(best_pos, cust)
        best_route.load += q_c
        return True
    return False


def _try_make_room_relocate(cust: int, routes: List[Route], instance: CVRPInstance) -> bool:
    """
    Nível 2 (1-0): Move um cliente 'a' de r1 para r2 para abrir espaço para 'cust' em r1.
    """
    demands = instance.demand_list
    q_c = demands[cust]
    Q = instance.capacity

    for r1 in routes:
        needed = (r1.load + q_c) - Q
        for idx_a, a in enumerate(r1.customers):
            q_a = demands[a]
            if q_a < needed:
                continue  # Remover 'a' não abriria espaço suficiente em r1

            for r2 in routes:
                if r2 is r1 or r2.load + q_a > Q:
                    continue

                # Move 'a' de r1 -> r2 e insere 'cust' em r1
                r1.customers.pop(idx_a)
                r1.load -= q_a

                _, pos_a = best_insertion(r2, a, instance)
                r2.customers.insert(pos_a, a)
                r2.load += q_a

                _, pos_c = best_insertion(r1, cust, instance)
                r1.customers.insert(pos_c, cust)
                r1.load += q_c
                return True

    return False


def _try_lighten_extra(
    cust: int,
    extra: Route,
    routes: List[Route],
    instance: CVRPInstance,
) -> bool:
    """
    Nível 3 (Alívio): Troca 'cust' por um cliente 'a' estritamente mais leve de alguma rota r1.
    Isso reduz a carga da rota extra para facilitar o encaixe na próxima iteração.
    """
    demands = instance.demand_list
    q_c = demands[cust]
    Q = instance.capacity

    # Procura o cliente 'a' mais leve possível que permita a troca com 'cust'
    best_candidate = None  # (q_a, r1, idx_a)

    for r1 in routes:
        for idx_a, a in enumerate(r1.customers):
            q_a = demands[a]
            if q_a < q_c and (r1.load - q_a + q_c) <= Q:
                if best_candidate is None or q_a < best_candidate[0]:
                    best_candidate = (q_a, r1, idx_a)

    if best_candidate is None:
        return False

    q_a, r1, idx_a = best_candidate
    a = r1.customers.pop(idx_a)
    r1.load -= q_a

    _, pos_c = best_insertion(r1, cust, instance)
    r1.customers.insert(pos_c, cust)
    r1.load += q_c

    # Coloca 'a' (mais leve) no lugar de 'cust' na rota extra
    extra.customers.remove(cust)
    extra.customers.append(a)
    extra.load = extra.load - q_c + q_a
    return True


def repair_solution(
    solution: Solution,
    instance: CVRPInstance,
    verbose: bool = False,
) -> Solution:
    """
    Fase 1 do Método 2: Tenta eliminar rotas excedentes (> K) esvaziando a rota mais leve.
    Retorna uma nova Solution (não altera a original).
    """
    sol = solution.copy()
    K = instance.num_vehicles

    if len(sol.routes) <= K:
        return sol

    if verbose:
        print(f"  [Reparo] Iniciando: {len(sol.routes)} rotas (limite K={K})")

    while len(sol.routes) > K:
        # Escolhe a rota mais leve para tentar esvaziar
        extra_idx = min(range(len(sol.routes)), key=lambda i: sol.routes[i].load)
        extra = sol.routes.pop(extra_idx)

        if verbose:
            print(f"    Tentando esvaziar rota extra: {extra.customers} (carga={extra.load})")

        while extra.customers:
            # Tenta encaixar o cliente mais pesado da rota extra primeiro
            cust = max(extra.customers, key=lambda c: instance.demand_list[c])
            q_c = instance.demand_list[cust]

            if _try_direct_insert(cust, sol.routes, instance):
                extra.customers.remove(cust)
                extra.load -= q_c
                if verbose:
                    print(f"      -> Nível 1 (Direto): cliente {cust} (q={q_c}) encaixado.")
            elif _try_make_room_relocate(cust, sol.routes, instance):
                extra.customers.remove(cust)
                extra.load -= q_c
                if verbose:
                    print(f"      -> Nível 2 (Abre espaço 1-0): cliente {cust} (q={q_c}) encaixado.")
            elif _try_lighten_extra(cust, extra, sol.routes, instance):
                if verbose:
                    print(f"      -> Nível 3 (Alívio): trocou cliente {cust} por um mais leve (nova carga extra={extra.load}).")
            else:
                # Não houve progresso possível para nenhum cliente restante
                if verbose:
                    print(f"      -> Travou no cliente {cust} (q={q_c}).")
                break

        if extra.customers:
            # Não conseguiu esvaziar totalmente: devolve a rota para não perder clientes
            sol.routes.append(extra)
            break

    sol.evaluate(instance)
    return sol


def two_opt_route(route: Route, instance: CVRPInstance) -> bool:
    """
    Aplica busca local 2-opt em uma única rota (First-Improvement) até atingir
    um ótimo local intra-rota. Retorna True se houve alguma melhora.
    """
    c_list = route.customers
    n = len(c_list)
    if n < 2:
        return False

    dist = instance.dist_list
    depot = instance.depot
    improved_any = False

    while True:
        improved = False
        for i in range(n - 1):
            u = depot if i == 0 else c_list[i - 1]
            a = c_list[i]

            for j in range(i + 1, n):
                b = c_list[j]
                v = depot if j == n - 1 else c_list[j + 1]

                delta = (dist[u][b] + dist[a][v]) - (dist[u][a] + dist[b][v])
                if delta < 0:
                    # Inverte o segmento [i..j] no lugar (desfaz o cruzamento)
                    c_list[i : j + 1] = reversed(c_list[i : j + 1])
                    route.cost += delta
                    improved = True
                    improved_any = True
                    break
            if improved:
                break

        if not improved:
            break

    return improved_any


def apply_two_opt(
    solution: Solution,
    instance: CVRPInstance,
    verbose: bool = False,
) -> Solution:
    """
    Aplica o 2-opt em todas as rotas de uma solução.
    Retorna uma nova Solution otimizada intra-rota.
    """
    sol = solution.copy()
    cost_before = sol.total_cost

    for idx, route in enumerate(sol.routes, start=1):
        route_before = route.cost
        if two_opt_route(route, instance) and verbose:
            print(f"    [2-opt] Caminhão {idx}: custo {route_before} -> {route.cost} (ganho {route_before - route.cost})")

    sol.total_cost = sum(r.cost for r in sol.routes)
    sol.invalidate_cache()

    if verbose:
        print(f"  [2-opt] Total: {cost_before} -> {sol.total_cost} (ganho {cost_before - sol.total_cost})")

    return sol


def relocate_inter_route(
    sol: Solution,
    instance: CVRPInstance,
    verbose: bool = False,
) -> bool:
    """
    Movimento Entre-Rotas Relocate (1-0):
    Move um cliente 'c' de uma rota r1 para outra rota r2 respeitando a capacidade Q
    (First-Improvement). Modifica 'sol' no lugar e retorna True se houve melhora.
    """
    dist = instance.dist_list
    demands = instance.demand_list
    depot = instance.depot
    Q = instance.capacity
    improved_any = False

    while True:
        improved = False
        num_routes = len(sol.routes)

        for idx1 in range(num_routes):
            r1 = sol.routes[idx1]
            c_list1 = r1.customers
            n1 = len(c_list1)

            for i in range(n1):
                c = c_list1[i]
                q_c = demands[c]

                # Variação ao remover 'c' de r1
                u1 = depot if i == 0 else c_list1[i - 1]
                v1 = depot if i == n1 - 1 else c_list1[i + 1]
                delta_rem = dist[u1][v1] - (dist[u1][c] + dist[c][v1])

                for idx2 in range(num_routes):
                    if idx1 == idx2:
                        continue
                    r2 = sol.routes[idx2]
                    if r2.load + q_c > Q:
                        continue  # Não cabe em r2

                    c_list2 = r2.customers
                    n2 = len(c_list2)

                    for j in range(n2 + 1):
                        u2 = depot if j == 0 else c_list2[j - 1]
                        v2 = depot if j == n2 else c_list2[j]
                        delta_ins = (dist[u2][c] + dist[c][v2]) - dist[u2][v2]

                        delta = delta_rem + delta_ins
                        if delta < 0:
                            c_list1.pop(i)
                            r1.load -= q_c
                            r1.cost += delta_rem

                            c_list2.insert(j, c)
                            r2.load += q_c
                            r2.cost += delta_ins

                            sol.total_cost += delta
                            sol.invalidate_cache()

                            # Elimina a rota se ficou vazia
                            if not c_list1:
                                sol.routes.pop(idx1)

                            if verbose:
                                print(
                                    f"    [Relocate] c{c} (q={q_c}): "
                                    f"R{idx1+1} -> R{idx2+1} | delta={delta} | total={sol.total_cost}"
                                )

                            improved = True
                            improved_any = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break

        if not improved:
            break

    return improved_any


def swap_inter_route(
    sol: Solution,
    instance: CVRPInstance,
    verbose: bool = False,
) -> bool:
    """
    Movimento Entre-Rotas Swap (1-1):
    Troca um cliente 'c1' da rota r1 por um cliente 'c2' da rota r2 respeitando
    a capacidade Q em ambos os veículos (First-Improvement). Modifica 'sol' no lugar.
    """
    dist = instance.dist_list
    demands = instance.demand_list
    depot = instance.depot
    Q = instance.capacity
    improved_any = False

    while True:
        improved = False
        num_routes = len(sol.routes)

        # idx2 começa em idx1 + 1 para não testar o mesmo par de rotas duas vezes
        for idx1 in range(num_routes - 1):
            r1 = sol.routes[idx1]
            c_list1 = r1.customers
            n1 = len(c_list1)

            for idx2 in range(idx1 + 1, num_routes):
                r2 = sol.routes[idx2]
                c_list2 = r2.customers
                n2 = len(c_list2)

                for i in range(n1):
                    c1 = c_list1[i]
                    q1 = demands[c1]
                    u1 = depot if i == 0 else c_list1[i - 1]
                    v1 = depot if i == n1 - 1 else c_list1[i + 1]
                    old_cost1 = dist[u1][c1] + dist[c1][v1]

                    for j in range(n2):
                        c2 = c_list2[j]
                        q2 = demands[c2]

                        # Checa capacidade nos dois caminhões após a troca
                        if r1.load - q1 + q2 > Q or r2.load - q2 + q1 > Q:
                            continue

                        u2 = depot if j == 0 else c_list2[j - 1]
                        v2 = depot if j == n2 - 1 else c_list2[j + 1]

                        delta1 = (dist[u1][c2] + dist[c2][v1]) - old_cost1
                        delta2 = (dist[u2][c1] + dist[c1][v2]) - (dist[u2][c2] + dist[c2][v2])
                        delta = delta1 + delta2

                        if delta < 0:
                            c_list1[i] = c2
                            c_list2[j] = c1

                            r1.load = r1.load - q1 + q2
                            r2.load = r2.load - q2 + q1
                            r1.cost += delta1
                            r2.cost += delta2

                            sol.total_cost += delta
                            sol.invalidate_cache()

                            if verbose:
                                print(
                                    f"    [Swap] R{idx1+1}(c{c1}) <-> R{idx2+1}(c{c2}) "
                                    f"| delta={delta} | total={sol.total_cost}"
                                )

                            improved = True
                            improved_any = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break

        if not improved:
            break

    return improved_any

def _two_opt_in_place(sol: Solution, instance: CVRPInstance, verbose: bool = False) -> bool:
    """Executa 2-opt in-place em todas as rotas da solução."""
    improved_any = False
    for idx, route in enumerate(sol.routes, start=1):
        before = route.cost
        if two_opt_route(route, instance):
            improved_any = True
            if verbose:
                print(f"    [2-opt] R{idx}: {before} -> {route.cost} (delta={route.cost - before})")

    if improved_any:
        sol.total_cost = sum(r.cost for r in sol.routes)
        sol.invalidate_cache()
    return improved_any

def vnd_local_search(
    sol: Solution,
    instance: CVRPInstance,
    verbose: bool = False,
) -> Solution:
    """
    Fase 2 do Método 2: Variable Neighborhood Descent (Hansen & Mladenović, 2001).
    Explora N1 (2-opt) -> N2 (Relocate 1-0) -> N3 (Swap 1-1) até ótimo local conjunto.
    """
    neighborhoods = [
        ("2-opt", _two_opt_in_place),
        ("Relocate", relocate_inter_route),
        ("Swap", swap_inter_route),
    ]

    k = 0
    while k < len(neighborhoods):
        name, operator = neighborhoods[k]
        if operator(sol, instance, verbose=verbose):
            k = 0  # Houve melhora: reinicia na vizinhança mais barata (2-opt)
        else:
            k += 1  # Ótimo local em N_k: avança para a próxima vizinhança

    return sol


def improve_solution(
    solution: Solution,
    instance: CVRPInstance,
    verbose: bool = False,
) -> Solution:
    """
    Método 2 completo do Scatter Search:
    Fase 1 (Reparo de inviabilidade de frota) -> Fase 2 (Busca Local via VND).
    Retorna uma nova Solution sem alterar a original.
    """
    sol = repair_solution(solution, instance, verbose=verbose)

    # Se continuou inviável após o reparo, não desperdiça busca local
    if not sol.is_feasible(instance):
        return sol

    # Garante custos consistentes antes das atualizações incrementais O(1)
    sol.evaluate(instance)

    cost_before = sol.total_cost
    vnd_local_search(sol, instance, verbose=verbose)

    if verbose:
        print(f"  [VND] Total: {cost_before} -> {sol.total_cost} (ganho={cost_before - sol.total_cost})")

    return sol    