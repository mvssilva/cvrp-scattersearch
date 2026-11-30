from src.cvrp.instance_reader import read_vrp_instance
from src.cvrp.models import CVRPLIB_BKS
from src.scatter_search.diversification import generate_diverse_population
from src.scatter_search.improvement import (
    repair_solution,
    apply_two_opt,
    relocate_inter_route,
    swap_inter_route,
)


def main():
    prop = 0.5

    # 1. Passo a passo detalhado na primeira solução da A-n32-k5
    inst_a = read_vrp_instance("data/raw/A/A-n32-k5.vrp")
    sol = generate_diverse_population(inst_a, proportion=prop)[0]
    print(f"=== PASSO A PASSO NA {inst_a.name} (BKS={CVRPLIB_BKS[inst_a.name]}) ===")
    print(f"Inicial:       custo={sol.total_cost}")

    sol = apply_two_opt(sol, inst_a)
    print(f"Após 2-opt:    custo={sol.total_cost}")

    relocate_inter_route(sol, inst_a, verbose=True)
    print(f"Após Relocate: custo={sol.total_cost}")

    swap_inter_route(sol, inst_a, verbose=True)
    print(f"Após Swap:     custo={sol.total_cost}")

    # Auditoria: confere se o custo incremental bate com o recálculo completo
    incremental = sol.total_cost
    exact = sol.evaluate(inst_a)
    print(f"Auditoria: incremental={incremental} | exato={exact} | viável={sol.is_feasible(inst_a)}\n")

    # 2. Resumo nas 3 instâncias
    paths = [
        "data/raw/A/A-n32-k5.vrp",
        "data/raw/B/B-n57-k7.vrp",
        "data/raw/F/F-n135-k7.vrp",
    ]

    print(f"=== IMPACTO DOS MOVIMENTOS (proportion={prop}) ===")
    for path in paths:
        inst = read_vrp_instance(path)
        bks = CVRPLIB_BKS[inst.name]
        pop = [repair_solution(s, inst) for s in generate_diverse_population(inst, proportion=prop)]
        feasible = [s for s in pop if s.is_feasible(inst)]

        c_init = min(s.total_cost for s in feasible)

        after_2opt = [apply_two_opt(s, inst) for s in feasible]
        c_2opt = min(s.total_cost for s in after_2opt)

        for s in after_2opt:
            relocate_inter_route(s, inst)
        c_reloc = min(s.total_cost for s in after_2opt)

        for s in after_2opt:
            swap_inter_route(s, inst)
        c_swap = min(s.total_cost for s in after_2opt)

        gap = (c_swap - bks) / bks * 100
        print(
            f"{inst.name:<10} | BKS={bks:4d} | "
            f"Init: {c_init:4d} -> 2-opt: {c_2opt:4d} -> Reloc: {c_reloc:4d} -> Swap: {c_swap:4d} (Gap: {gap:4.1f}%)"
        )


if __name__ == "__main__":
    main()