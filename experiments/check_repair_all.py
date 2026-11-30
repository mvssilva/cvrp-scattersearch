import time
from pathlib import Path
from src.cvrp.instance_reader import read_vrp_instance
from src.scatter_search.diversification import generate_diverse_population
from src.scatter_search.improvement import repair_solution


def main():
    prop = 0.5
    vrp_files = sorted(Path("data/raw").rglob("*.vrp"))

    print(f"=== CHECAGEM GERAL ({len(vrp_files)} instâncias | proportion={prop}) ===")
    print(
        f"{'Instância':<12} {'n':>3} {'K':>2} {'Ocup%':>6} | "
        f"{'P':>3} {'Antes':>5} {'Depois':>6} {'ViavUnic':>8} | {'Tempo(ms)':>9} {'Status'}"
    )
    print("-" * 82)

    low_feasible = []
    zero_feasible = []
    t_total = time.perf_counter()

    for path in vrp_files:
        inst = read_vrp_instance(path)
        ocup = (sum(inst.demand_list) / (inst.num_vehicles * inst.capacity)) * 100

        t0 = time.perf_counter()
        pop = generate_diverse_population(inst, proportion=prop)
        antes = sum(1 for s in pop if s.is_feasible(inst))

        repaired = [repair_solution(s, inst) for s in pop]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        feasible_list = [s for s in repaired if s.is_feasible(inst)]
        # Confere quantas continuam únicas após o reparo
        unique_feasible = len({frozenset(s.get_arcs()) for s in feasible_list})

        status = "OK"
        if unique_feasible == 0:
            status = "CRÍTICO (0)"
            zero_feasible.append(inst.name)
        elif unique_feasible < 10:
            status = "ATENÇÃO (<10)"
            low_feasible.append((inst.name, unique_feasible, len(pop)))

        print(
            f"{inst.name:<12} {inst.num_customers:>3} {inst.num_vehicles:>2} {ocup:>5.1f}% | "
            f"{len(pop):>3} {antes:>5} {len(feasible_list):>6} {unique_feasible:>8} | "
            f"{elapsed_ms:>9.1f} {status}"
        )

    total_sec = time.perf_counter() - t_total
    print("-" * 82)
    print(f"Tempo total nas {len(vrp_files)} instâncias: {total_sec:.2f}s")
    print(f"Instâncias zeradas (0 viáveis):      {len(zero_feasible)} -> {zero_feasible}")
    print(f"Instâncias com menos de 10 viáveis:  {len(low_feasible)} -> {low_feasible}")


if __name__ == "__main__":
    main()