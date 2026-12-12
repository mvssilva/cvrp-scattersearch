"""
Profiling dos operadores do Scatter Search em UMA instância.

Executa run_scatter_search() com a mesma configuração do benchmark.py e conta:
  - Método 2 (improvement.py): chamadas de improve_solution, reparo (níveis 1/2/3),
    VND e cada vizinhança (2-opt, Relocate 1-0, Swap 1-1): chamadas, chamadas com
    melhora, movimentos aplicados, vizinhos avaliados, rejeições por capacidade,
    passadas (varreduras) e tempo.
  - Método 5 (combination.py): pares combinados, filhos gerados, Regret-2.
  - RefSet Rebuilding: ciclos, destruições (frequência / radial), Regret-2 penalizado,
    chamadas de RefSet.rebuild e soluções adicionadas.

Nenhum arquivo de src/ é alterado: as funções são substituídas em tempo de execução
(monkeypatch). 2-opt (por rota), Relocate e Swap são cópias fiéis das originais com
contadores; uma verificação de equivalência é feita antes da execução.

Uso (na raiz do projeto):
    python -m experiments.profile_operators
    python -m experiments.profile_operators data/raw/A/A-n54-k7.vrp --seed 84
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cvrp.instance_reader import read_vrp_instance  # noqa: E402
from src.cvrp.models import CVRPLIB_BKS, CVRPInstance, Solution  # noqa: E402
import src.scatter_search.combination as comb  # noqa: E402
import src.scatter_search.diversification as div  # noqa: E402
import src.scatter_search.improvement as imp  # noqa: E402
import src.scatter_search.scatter_search as ss  # noqa: E402
from src.scatter_search.refset import RefSet  # noqa: E402
from src.scatter_search.subset_generation import SubsetGenerator  # noqa: E402
from experiments.benchmark import BASE_CONFIG  # noqa: E402

OPS = ("2opt", "relocate", "swap")
OP_LABEL = {"2opt": "2-opt", "relocate": "Relocate", "swap": "Swap"}
SEQ_TOKEN = {"2opt": "2opt", "relocate": "Rel", "swap": "Swp"}
PHASES = ("inicial", "combinacao", "rebuild")
PHASE_LABEL = {
    "inicial": "Fase inicial (M1 -> M2)",
    "combinacao": "Loop principal (filhos da combinação)",
    "rebuild": "Reconstrução do RefSet (candidatos destruídos + Regret-2)",
}


# ============================================================================
# Coletor de estatísticas
# ============================================================================
class Profiler:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.phase = "inicial"
        self.counters = defaultdict(Counter)  # fase -> Counter
        self.vnd_records = defaultdict(list)  # fase -> [registro por execução do VND]
        self.cur = None  # registro do VND em andamento

    def inc(self, key: str, value=1) -> None:
        self.counters[self.phase][key] += value

    def op(self, op: str, key: str, value=1) -> None:
        self.counters[self.phase][f"{op}.{key}"] += value
        if self.cur is not None:
            self.cur[op][key] += value

    def seq(self, op: str, improved: bool) -> None:
        if self.cur is not None:
            self.cur["seq"].append(SEQ_TOKEN[op] + ("+" if improved else "-"))

    def total(self, key: str):
        return sum(c[key] for c in self.counters.values())


P = Profiler()
ORIG: dict = {}


# ============================================================================
# Cópias instrumentadas (lógica idêntica às de src/scatter_search/improvement.py)
# ============================================================================
def two_opt_route_instr(route, instance: CVRPInstance) -> bool:
    c_list = route.customers
    n = len(c_list)
    P.op("2opt", "route_calls")
    if n < 2:
        return False

    dist = instance.dist_list
    depot = instance.depot
    improved_any = False
    evals = moves = passes = 0

    while True:
        improved = False
        passes += 1
        for i in range(n - 1):
            u = depot if i == 0 else c_list[i - 1]
            a = c_list[i]
            for j in range(i + 1, n):
                b = c_list[j]
                v = depot if j == n - 1 else c_list[j + 1]
                evals += 1
                delta = (dist[u][b] + dist[a][v]) - (dist[u][a] + dist[b][v])
                if delta < 0:
                    c_list[i : j + 1] = reversed(c_list[i : j + 1])
                    route.cost += delta
                    improved = True
                    improved_any = True
                    moves += 1
                    break
            if improved:
                break
        if not improved:
            break

    P.op("2opt", "evals", evals)
    P.op("2opt", "moves", moves)
    P.op("2opt", "passes", passes)
    return improved_any


def relocate_inter_route_instr(sol: Solution, instance: CVRPInstance, verbose: bool = False) -> bool:
    t0 = time.perf_counter()
    dist = instance.dist_list
    demands = instance.demand_list
    depot = instance.depot
    Q = instance.capacity
    improved_any = False
    evals = moves = passes = cap_rej = routes_removed = 0

    while True:
        improved = False
        passes += 1
        num_routes = len(sol.routes)

        for idx1 in range(num_routes):
            r1 = sol.routes[idx1]
            c_list1 = r1.customers
            n1 = len(c_list1)

            for i in range(n1):
                c = c_list1[i]
                q_c = demands[c]
                u1 = depot if i == 0 else c_list1[i - 1]
                v1 = depot if i == n1 - 1 else c_list1[i + 1]
                delta_rem = dist[u1][v1] - (dist[u1][c] + dist[c][v1])

                for idx2 in range(num_routes):
                    if idx1 == idx2:
                        continue
                    r2 = sol.routes[idx2]
                    if r2.load + q_c > Q:
                        cap_rej += 1
                        continue

                    c_list2 = r2.customers
                    n2 = len(c_list2)
                    for j in range(n2 + 1):
                        u2 = depot if j == 0 else c_list2[j - 1]
                        v2 = depot if j == n2 else c_list2[j]
                        evals += 1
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
                            if not c_list1:
                                sol.routes.pop(idx1)
                                routes_removed += 1
                            improved = True
                            improved_any = True
                            moves += 1
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    P.op("relocate", "calls")
    P.op("relocate", "evals", evals)
    P.op("relocate", "moves", moves)
    P.op("relocate", "passes", passes)
    P.op("relocate", "cap_rejections", cap_rej)
    P.op("relocate", "routes_removed", routes_removed)
    P.op("relocate", "time", time.perf_counter() - t0)
    if improved_any:
        P.op("relocate", "success")
    P.seq("relocate", improved_any)
    return improved_any


def swap_inter_route_instr(sol: Solution, instance: CVRPInstance, verbose: bool = False) -> bool:
    t0 = time.perf_counter()
    dist = instance.dist_list
    demands = instance.demand_list
    depot = instance.depot
    Q = instance.capacity
    improved_any = False
    evals = moves = passes = cap_rej = 0

    while True:
        improved = False
        passes += 1
        num_routes = len(sol.routes)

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
                        if r1.load - q1 + q2 > Q or r2.load - q2 + q1 > Q:
                            cap_rej += 1
                            continue

                        u2 = depot if j == 0 else c_list2[j - 1]
                        v2 = depot if j == n2 - 1 else c_list2[j + 1]
                        evals += 1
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
                            improved = True
                            improved_any = True
                            moves += 1
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    P.op("swap", "calls")
    P.op("swap", "evals", evals)
    P.op("swap", "moves", moves)
    P.op("swap", "passes", passes)
    P.op("swap", "cap_rejections", cap_rej)
    P.op("swap", "time", time.perf_counter() - t0)
    if improved_any:
        P.op("swap", "success")
    P.seq("swap", improved_any)
    return improved_any


# ============================================================================
# Wrappers (apenas contam e delegam para a função original)
# ============================================================================
def w_two_opt_in_place(sol, instance, verbose=False):
    t0 = time.perf_counter()
    res = ORIG["_two_opt_in_place"](sol, instance, verbose=verbose)
    P.op("2opt", "calls")
    P.op("2opt", "time", time.perf_counter() - t0)
    if res:
        P.op("2opt", "success")
    P.seq("2opt", res)
    return res


def w_vnd(sol, instance, verbose=False):
    P.inc("vnd.calls")
    P.cur = {op: Counter() for op in OPS}
    P.cur["seq"] = []
    cost0 = sol.total_cost
    t0 = time.perf_counter()
    try:
        return ORIG["vnd_local_search"](sol, instance, verbose=verbose)
    finally:
        P.cur["gain"] = cost0 - sol.total_cost
        P.cur["routes"] = len(sol.routes)
        P.inc("vnd.time", time.perf_counter() - t0)
        P.inc("vnd.gain", cost0 - sol.total_cost)
        P.vnd_records[P.phase].append(P.cur)
        P.cur = None


def w_repair(solution, instance, verbose=False):
    P.inc("repair.calls")
    if len(solution.routes) > instance.num_vehicles:
        P.inc("repair.active")
        P.inc("repair.extra_routes_in", len(solution.routes) - instance.num_vehicles)
    out = ORIG["repair_solution"](solution, instance, verbose=verbose)
    if len(solution.routes) > instance.num_vehicles:
        if len(out.routes) <= instance.num_vehicles:
            P.inc("repair.fixed")
        else:
            P.inc("repair.failed")
    return out


def _make_level_wrapper(name: str, level: str):
    def wrapper(*args, **kwargs):
        P.inc(f"repair.{level}.calls")
        res = ORIG[name](*args, **kwargs)
        if res:
            P.inc(f"repair.{level}.success")
        return res
    return wrapper


def w_improve(solution, instance, verbose=False):
    P.inc("improve.calls")
    t0 = time.perf_counter()
    out = ORIG["improve_solution"](solution, instance, verbose=verbose)
    P.inc("improve.time", time.perf_counter() - t0)
    P.inc("improve.feasible" if out.is_feasible(instance) else "improve.infeasible")
    return out


def w_combine_pair(pair, instance, symmetric=True):
    P.phase = "combinacao"
    P.inc("comb.pairs")
    P.inc(f"comb.pairs_{pair.group}")
    children = ORIG["combine_pair"](pair, instance, symmetric=symmetric)
    P.inc("comb.children", len(children))
    return children


def w_combine_solutions(first_parent, second_parent, instance):
    P.inc("comb.combine_calls")
    child = ORIG["combine_solutions"](first_parent, second_parent, instance)
    if len(child.routes) > instance.num_vehicles:
        P.inc("comb.children_over_K")
    return child


def w_reinsert_regret2(routes, orphans, instance):
    P.inc("regret2.calls")
    P.inc("regret2.customers", len(orphans))
    unplaceable = ORIG["_reinsert_regret2"](routes, orphans, instance)
    P.inc("regret2.unplaceable", len(unplaceable))
    return unplaceable


def w_generate_rebuild_pool(*args, **kwargs):
    P.phase = "rebuild"
    P.inc("rebuild.cycles")
    P.inc("rebuild.pool_requested", kwargs.get("pool_size", 0))
    pool = ORIG["generate_rebuild_pool"](*args, **kwargs)
    P.inc("rebuild.pool_unique", len(pool))
    return pool


def w_destroy_frequency(*args, **kwargs):
    removed = ORIG["_select_customers_frequency"](*args, **kwargs)
    P.inc("destroy.frequency")
    P.inc("destroy.customers_removed", len(removed))
    return removed


def w_destroy_radial(*args, **kwargs):
    removed = ORIG["_select_customers_radial"](*args, **kwargs)
    P.inc("destroy.radial")
    P.inc("destroy.customers_removed", len(removed))
    return removed


def w_regret2_penalized(partial_routes, removed, instance, edge_freq, penalty_unit):
    P.inc("regret2p.calls")
    P.inc("regret2p.customers", len(removed))
    sol = ORIG["_reconstruct_regret2_penalized"](partial_routes, removed, instance, edge_freq, penalty_unit)
    if len(sol.routes) > instance.num_vehicles:
        P.inc("regret2p.over_K")
    return sol


def w_refset_rebuild(self, pool, exclude_signatures=None, verbose=False):
    P.inc("refset_rebuild.calls")
    P.inc("refset_rebuild.pool_in", len(pool))
    added, remaining = ORIG["RefSet.rebuild"](self, pool, exclude_signatures=exclude_signatures, verbose=verbose)
    P.inc("refset_rebuild.added", added)
    if added == 0:
        P.inc("refset_rebuild.zero_added")
    return added, remaining


def w_subset_generate(self, refset, verbose=False):
    pairs = ORIG["SubsetGenerator.generate"](self, refset, verbose=verbose)
    P.inc("subset.calls")
    if not pairs:
        P.inc("subset.empty")
    return pairs


PATCHES = [
    # (objeto alvo, atributo, substituto)
    (imp, "two_opt_route", two_opt_route_instr),
    (imp, "_two_opt_in_place", w_two_opt_in_place),
    (imp, "relocate_inter_route", relocate_inter_route_instr),
    (imp, "swap_inter_route", swap_inter_route_instr),
    (imp, "vnd_local_search", w_vnd),
    (imp, "repair_solution", w_repair),
    (imp, "_try_direct_insert", _make_level_wrapper("_try_direct_insert", "L1_direto")),
    (imp, "_try_make_room_relocate", _make_level_wrapper("_try_make_room_relocate", "L2_abre_espaco")),
    (imp, "_try_lighten_extra", _make_level_wrapper("_try_lighten_extra", "L3_alivio")),
    (ss, "improve_solution", w_improve),
    (ss, "combine_pair", w_combine_pair),
    (ss, "generate_rebuild_pool", w_generate_rebuild_pool),
    (comb, "combine_solutions", w_combine_solutions),
    (comb, "_reinsert_regret2", w_reinsert_regret2),
    (div, "_select_customers_frequency", w_destroy_frequency),
    (div, "_select_customers_radial", w_destroy_radial),
    (div, "_reconstruct_regret2_penalized", w_regret2_penalized),
    (RefSet, "rebuild", w_refset_rebuild),
    (SubsetGenerator, "generate", w_subset_generate),
]

# Guarda as originais (chave = "Classe.metodo" para classes, nome para módulos)
for _target, _attr, _ in PATCHES:
    _key = f"{_target.__name__}.{_attr}" if isinstance(_target, type) else _attr
    ORIG[_key] = getattr(_target, _attr)
ORIG["improve_solution"] = imp.improve_solution


@contextmanager
def instrumented():
    saved = [(t, a, getattr(t, a)) for t, a, _ in PATCHES]
    try:
        for t, a, new in PATCHES:
            setattr(t, a, new)
        yield
    finally:
        for t, a, old in saved:
            setattr(t, a, old)


# ============================================================================
# Verificação de equivalência (cópias instrumentadas == originais)
# ============================================================================
def check_equivalence(instance: CVRPInstance, max_solutions: int = 15) -> bool:
    raw = div.generate_diverse_population(instance, proportion=1.0, bidirectional=True)[:max_solutions]
    ok = True
    for sol in raw:
        ref = imp.improve_solution(sol, instance)
        with instrumented():
            got = imp.improve_solution(sol, instance)
        if [r.customers for r in ref.routes] != [r.customers for r in got.routes] or ref.total_cost != got.total_cost:
            ok = False
            break
    P.reset()
    return ok


# ============================================================================
# Relatório
# ============================================================================
def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:,.2f}"
    return f"{x:,}"


def _dist_stats(values):
    if not values:
        return (0.0, 0, 0, 0.0)
    return (statistics.mean(values), min(values), max(values), statistics.median(values))


def print_operator_table(counter: Counter, title: str) -> None:
    print(f"\n  {title}")
    head = (
        f"    {'Operador':<9} | {'Chamadas':>9} | {'c/ melhora':>10} | {'Movimentos':>10} | "
        f"{'Vizinhos aval.':>14} | {'Rej. capac.':>11} | {'Passadas':>9} | {'Tempo(s)':>8}"
    )
    print(head)
    print("    " + "-" * (len(head) - 4))
    for op in OPS:
        print(
            f"    {OP_LABEL[op]:<9} | {_fmt(counter[f'{op}.calls']):>9} | {_fmt(counter[f'{op}.success']):>10} | "
            f"{_fmt(counter[f'{op}.moves']):>10} | {_fmt(counter[f'{op}.evals']):>14} | "
            f"{_fmt(counter[f'{op}.cap_rejections']) if op != '2opt' else '-':>11} | "
            f"{_fmt(counter[f'{op}.passes']):>9} | {counter[f'{op}.time']:>8.2f}"
        )
    if counter["2opt.calls"]:
        print(
            f"    (2-opt: {_fmt(counter['2opt.route_calls'])} chamadas de two_opt_route = "
            f"{counter['2opt.route_calls'] / counter['2opt.calls']:.2f} rotas por chamada; "
            f"Relocate eliminou {_fmt(counter['relocate.routes_removed'])} rota(s) vazia(s))"
        )


def print_per_solution(records: list) -> None:
    if not records:
        return
    print(f"\n  Por solução (por execução do VND, n={len(records)}):  média | mín | máx | mediana")
    for metric, label in (("calls", "chamadas"), ("success", "c/ melhora"), ("moves", "movimentos"), ("evals", "vizinhos aval.")):
        for op in OPS:
            vals = [r[op][metric] for r in records]
            mean, mn, mx, med = _dist_stats(vals)
            print(f"    {OP_LABEL[op]:<9} {label:<15}: {mean:>10.1f} | {mn:>6} | {mx:>8} | {med:>8.1f}")
    total_calls = [sum(r[op]["calls"] for op in OPS) for r in records]
    mean, mn, mx, med = _dist_stats(total_calls)
    print(f"    {'TOTAL':<9} {'chamadas':<15}: {mean:>10.1f} | {mn:>6} | {mx:>8} | {med:>8.1f}")
    gains = [r["gain"] for r in records]
    mean, mn, mx, med = _dist_stats(gains)
    print(f"    Ganho do VND (custo)     : {mean:>10.1f} | {mn:>6} | {mx:>8} | {med:>8.1f}")


def print_sequences(records: list, top: int = 6) -> None:
    if not records:
        return
    seqs = Counter(" ".join(r["seq"]) for r in records)
    redundant = sum(
        1 for r in records for a, b in zip(r["seq"], r["seq"][1:]) if a == "2opt+" and b == "2opt-"
    )
    print(f"\n  Sequências do VND mais frequentes ({len(seqs)} distintas):")
    for s, cnt in seqs.most_common(top):
        shown = s if len(s) <= 110 else s[:107] + "..."
        print(f"    {cnt:>6}x ({cnt / len(records) * 100:5.1f}%)  {shown}")
    print(f"    -> '2opt+' seguido de '2opt-' (re-chamada sem chance de melhora): {_fmt(redundant)} vezes")


def print_report(instance, result, wall, counters_by_phase, vnd_by_phase) -> None:
    total = Counter()
    for c in counters_by_phase.values():
        total.update(c)

    bks = CVRPLIB_BKS.get(instance.name)
    gap = (result.best_cost - bks) / bks * 100 if bks else float("nan")

    print("=" * 110)
    print(f"PROFILING DE OPERADORES | {instance.name} | N={instance.num_customers} | K={instance.num_vehicles} | Q={instance.capacity}")
    print("=" * 110)
    print(
        f"Resultado: melhor={result.best_cost} | BKS={bks} | gap={gap:.2f}% | inicial(VND)={result.init_best_cost} | "
        f"iterações={result.iterations} | rebuilds={result.rebuilds_done} | parada={result.stop_reason} | "
        f"tempo={wall:.1f}s (com instrumentação)"
    )
    print(f"Pares avaliados={result.pairs_evaluated} | filhos avaliados={result.children_evaluated}")

    # ---------------- Visão macro ----------------
    print("\n[1] FLUXO MACRO (quantas soluções passaram pelo improve_solution)")
    print(f"    {'Fase':<60} | {'improve':>8} | {'viáveis':>8} | {'inviáv.':>7} | {'reparo ativo':>12} | {'VND':>7}")
    for ph in PHASES:
        c = counters_by_phase.get(ph, Counter())
        print(
            f"    {PHASE_LABEL[ph]:<60} | {_fmt(c['improve.calls']):>8} | {_fmt(c['improve.feasible']):>8} | "
            f"{_fmt(c['improve.infeasible']):>7} | {_fmt(c['repair.active']):>12} | {_fmt(c['vnd.calls']):>7}"
        )
    print(
        f"    {'TOTAL':<60} | {_fmt(total['improve.calls']):>8} | {_fmt(total['improve.feasible']):>8} | "
        f"{_fmt(total['improve.infeasible']):>7} | {_fmt(total['repair.active']):>12} | {_fmt(total['vnd.calls']):>7}"
    )
    print(f"    Tempo total dentro de improve_solution: {total['improve.time']:.1f}s ({total['improve.time'] / wall * 100:.1f}% do total)")

    # ---------------- Reparo ----------------
    print("\n[2] REPARO DE FROTA (repair_solution, só age quando rotas > K)")
    print(
        f"    chamadas={_fmt(total['repair.calls'])} | ativas={_fmt(total['repair.active'])} | "
        f"corrigidas={_fmt(total['repair.fixed'])} | falharam={_fmt(total['repair.failed'])} | "
        f"rotas extras recebidas={_fmt(total['repair.extra_routes_in'])}"
    )
    for lvl, label in (("L1_direto", "Nível 1 (inserção direta)"), ("L2_abre_espaco", "Nível 2 (abre espaço 1-0)"), ("L3_alivio", "Nível 3 (alívio/troca)")):
        print(f"    {label:<28}: tentativas={_fmt(total[f'repair.{lvl}.calls']):>7} | sucesso={_fmt(total[f'repair.{lvl}.success']):>7}")

    # ---------------- Operadores ----------------
    print("\n[3] MOVIMENTOS DO VND (2-opt -> Relocate -> Swap, volta ao 2-opt a cada melhora)")
    for ph in PHASES:
        c = counters_by_phase.get(ph)
        if c and c["vnd.calls"]:
            print_operator_table(c, f"{PHASE_LABEL[ph]} | VND executado {_fmt(c['vnd.calls'])}x")
    print_operator_table(total, f"TOTAL | VND executado {_fmt(total['vnd.calls'])}x")

    all_records = [r for ph in PHASES for r in vnd_by_phase.get(ph, [])]
    print("\n[4] DISTRIBUIÇÃO POR SOLUÇÃO")
    for ph in PHASES:
        recs = vnd_by_phase.get(ph, [])
        if recs:
            print(f"\n  >>> {PHASE_LABEL[ph]}")
            print_per_solution(recs)
    print("\n  >>> TODAS AS FASES")
    print_per_solution(all_records)
    print_sequences(all_records)

    # ---------------- Combinação ----------------
    print("\n[5] COMBINAÇÃO (Método 5: herança de rotas + Regret-2)")
    print(
        f"    subset.generate={_fmt(total['subset.calls'])} (vazios -> disparam rebuild: {_fmt(total['subset.empty'])}) | "
        f"pares={_fmt(total['comb.pairs'])} (QQ={_fmt(total['comb.pairs_QQ'])}, QD={_fmt(total['comb.pairs_QD'])}, "
        f"DD={_fmt(total['comb.pairs_DD'])})"
    )
    print(
        f"    combine_solutions={_fmt(total['comb.combine_calls'])} | filhos únicos enviados ao M2={_fmt(total['comb.children'])} | "
        f"filhos com rotas > K={_fmt(total['comb.children_over_K'])}"
    )
    print(
        f"    Regret-2 (combinação): chamadas={_fmt(total['regret2.calls'])} | clientes órfãos reinseridos="
        f"{_fmt(total['regret2.customers'] - total['regret2.unplaceable'])} | não couberam (-> rota extra)="
        f"{_fmt(total['regret2.unplaceable'])}"
    )

    # ---------------- Rebuild ----------------
    print("\n[6] RECONSTRUÇÃO DO REFSET (destruição + Regret-2 penalizado)")
    print(
        f"    ciclos de rebuild (generate_rebuild_pool)={_fmt(total['rebuild.cycles'])} | "
        f"RefSet.rebuild={_fmt(total['refset_rebuild.calls'])} | soluções novas no RefSet={_fmt(total['refset_rebuild.added'])} | "
        f"rebuilds sem adição={_fmt(total['refset_rebuild.zero_added'])}"
    )
    print(
        f"    destruições: total={_fmt(total['destroy.frequency'] + total['destroy.radial'])} | "
        f"por frequência={_fmt(total['destroy.frequency'])} | radial (Shaw)={_fmt(total['destroy.radial'])} | "
        f"clientes removidos={_fmt(total['destroy.customers_removed'])}"
    )
    print(
        f"    Regret-2 penalizado: chamadas={_fmt(total['regret2p.calls'])} | clientes reinseridos="
        f"{_fmt(total['regret2p.customers'])} | candidatos com rotas > K={_fmt(total['regret2p.over_K'])}"
    )
    print(
        f"    pool: solicitado={_fmt(total['rebuild.pool_requested'])} | únicos gerados={_fmt(total['rebuild.pool_unique'])} | "
        f"viáveis após M2 entregues ao RefSet.rebuild={_fmt(total['refset_rebuild.pool_in'])}"
    )
    print("=" * 110)


def to_jsonable(counters_by_phase) -> dict:
    out = {ph: dict(c) for ph, c in counters_by_phase.items()}
    total = Counter()
    for c in counters_by_phase.values():
        total.update(c)
    out["total"] = dict(total)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Conta o uso de cada operador do Scatter Search em uma instância.")
    parser.add_argument("instance", nargs="?", default="data/raw/A/A-n54-k7.vrp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-check", action="store_true", help="Pula a verificação de equivalência.")
    parser.add_argument("--json", type=str, default=None, help="Salva os contadores em JSON (opcional).")
    args = parser.parse_args()

    instance = read_vrp_instance(Path(args.instance))
    config = replace(BASE_CONFIG, seed=args.seed)

    print(
        f"Config (benchmark.py): b={config.b} | b1_ratio={config.b1_ratio} | prop={config.proportion} | "
        f"destroy={config.destroy_rate} | max_iter={config.max_iterations} | "
        f"sem_melhora={config.max_no_improve_iterations} | max_rebuilds={config.max_rebuilds} | seed={config.seed}"
    )

    if not args.no_check:
        ok = check_equivalence(instance)
        print(f"Verificação de equivalência (cópias instrumentadas vs. originais): {'OK' if ok else 'FALHOU!'}")
        if not ok:
            print("As cópias instrumentadas divergem de improvement.py. Atualize este script.")
            return

    P.reset()
    t0 = time.perf_counter()
    with instrumented():
        result = ss.run_scatter_search(instance, config, verbose=False)
    wall = time.perf_counter() - t0

    print_report(instance, result, wall, P.counters, P.vnd_records)

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "instance": instance.name,
            "seed": args.seed,
            "best_cost": result.best_cost,
            "iterations": result.iterations,
            "rebuilds": result.rebuilds_done,
            "stop_reason": result.stop_reason,
            "elapsed_s": wall,
            "counters": to_jsonable(P.counters),
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Contadores salvos em {path}")


if __name__ == "__main__":
    main()
