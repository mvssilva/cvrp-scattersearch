from src.cvrp.instance_reader import read_vrp_instance
from src.scatter_search.diversification import generate_diverse_population

prop = 0.5

def main():
    # 1. Teste detalhado na instância toy
    toy = read_vrp_instance("data/toy/toy-n9-k3.vrp")
    print(f"=== TESTE TOY: {toy.name} (n={toy.num_customers}, K={toy.num_vehicles}, Q={toy.capacity}) ===")
    pop_toy = generate_diverse_population(toy, proportion=prop, verbose=True)
    print(f"Total na população P: {len(pop_toy)} soluções únicas\n")

    # 2. Teste rápido em 3 instâncias reais (fácil, média e muito apertada)
    real_paths = [
        "data/raw/A/A-n32-k5.vrp",
        "data/raw/B/B-n57-k7.vrp",
        "data/raw/F/F-n135-k7.vrp",
    ]

    print("=== TESTE EM INSTÂNCIAS REAIS (proportion={prop}) ===")
    for path in real_paths:
        inst = read_vrp_instance(path)
        pop = generate_diverse_population(inst, proportion=prop, verbose=False)
        feasible_count = sum(1 for s in pop if s.is_feasible(inst))
        max_routes = max((len(s.routes) for s in pop), default=0)
        best_cost = min((s.total_cost for s in pop), default=-1)
        print(
            f"{inst.name:<10} | n={inst.num_customers:3d} | K={inst.num_vehicles:2d} | "
            f"P={len(pop):2d} únicas | Viáveis: {feasible_count:2d}/{len(pop):2d} | "
            f"Máx rotas: {max_routes:2d} | Menor custo: {best_cost}"
        )


if __name__ == "__main__":
    main()