from pathlib import Path
import time
from src.cvrp.instance_reader import read_vrp_instance
from src.scatter_search.diversification import generate_diverse_population, get_start_indices


def avaliar_passo_1(paths: list[Path], proportion: float = 0.5, bidirectional: bool = True) -> dict:
    total_attempts = 0
    total_unique = 0
    total_feasible_direct = 0
    total_with_extra = 0
    unique_per_instance = []
    feasible_per_instance = []

    t0 = time.perf_counter()
    for path in paths:
        inst = read_vrp_instance(path)
        cuts = len(get_start_indices(inst.num_customers, proportion=proportion))
        attempts = cuts * (2 if bidirectional else 1)

        pop = generate_diverse_population(inst, proportion=proportion, bidirectional=bidirectional)
        feasible = sum(1 for sol in pop if sol.is_feasible(inst))
        extra = len(pop) - feasible

        total_attempts += attempts
        total_unique += len(pop)
        total_feasible_direct += feasible
        total_with_extra += extra
        unique_per_instance.append(len(pop))
        feasible_per_instance.append(feasible)

    elapsed = time.perf_counter() - t0
    dups = total_attempts - total_unique
    return {
        "modo": "Bidirecional" if bidirectional else "Apenas anti-horário",
        "instancias": len(paths),
        "tempo_s": elapsed,
        "tentativas": total_attempts,
        "unicas": total_unique,
        "duplicadas": dups,
        "taxa_unicas_pct": 100.0 * total_unique / total_attempts,
        "viaveis_diretas": total_feasible_direct,
        "com_rota_extra": total_with_extra,
        "taxa_extra_pct": 100.0 * total_with_extra / total_unique,
        "media_unicas": total_unique / len(paths),
        "min_unicas": min(unique_per_instance),
        "max_unicas": max(unique_per_instance),
        "min_viaveis_diretas": min(feasible_per_instance),
    }


def main():
    paths = sorted(Path("data/raw").glob("*/*.vrp"))
    for bidir in (False, True):
        res = avaliar_passo_1(paths, proportion=0.5, bidirectional=bidir)
        print(f"\n=== {res['modo']} ({res['instancias']} instâncias) ===")
        print(f"Tempo (leitura + geração): {res['tempo_s']:.2f} s")
        print(f"Únicas / Tentativas:       {res['unicas']} / {res['tentativas']} ({res['taxa_unicas_pct']:.1f}%)")
        print(f"Duplicadas descartadas:    {res['duplicadas']}")
        print(f"Viáveis direto na coleta:  {res['viaveis_diretas']} ({100 - res['taxa_extra_pct']:.1f}%)")
        print(f"Com veículo extra (reparo):{res['com_rota_extra']} ({res['taxa_extra_pct']:.1f}%)")
        print(f"Únicas por instância:      média {res['media_unicas']:.1f} (mín {res['min_unicas']} | máx {res['max_unicas']})")
        print(f"Mínimo viáveis diretas:    {res['min_viaveis_diretas']}")


if __name__ == "__main__":
    main()