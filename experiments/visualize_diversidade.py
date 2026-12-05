from pathlib import Path
from itertools import combinations
from src.cvrp.instance_reader import read_vrp_instance
from src.scatter_search.diversification import generate_diverse_population


def get_undirected_edges(sol) -> frozenset[tuple[int, int]]:
    return frozenset((min(u, v), max(u, v)) for u, v in sol.get_arcs())


def avaliar_diversidade(paths: list[Path], proportion: float = 0.5) -> None:
    stats = {
        False: {"jaccard": [], "edges_cov": []},
        True: {"jaccard": [], "edges_cov": []},
    }
    ganho_arestas_pct = []

    for path in paths:
        inst = read_vrp_instance(path)
        cov_by_mode = {}

        for bidir in (False, True):
            pop = generate_diverse_population(inst, proportion=proportion, bidirectional=bidir)
            sigs = [get_undirected_edges(sol) for sol in pop]

            # 1. Distância de Jaccard média par a par na instância
            pair_dists = []
            for a, b in combinations(sigs, 2):
                inter = len(a & b)
                union = len(a) + len(b) - inter
                pair_dists.append(1.0 - (inter / union))

            mean_jaccard = 100.0 * sum(pair_dists) / len(pair_dists)
            stats[bidir]["jaccard"].append(mean_jaccard)

            # 2. Cobertura de arestas distintas em toda a população P
            all_edges = set().union(*sigs)
            stats[bidir]["edges_cov"].append(len(all_edges))
            cov_by_mode[bidir] = len(all_edges)

        ganho = 100.0 * (cov_by_mode[True] - cov_by_mode[False]) / cov_by_mode[False]
        ganho_arestas_pct.append(ganho)

    for bidir, label in [(False, "Apenas anti-horário"), (True, "Bidirecional")]:
        j_list = stats[bidir]["jaccard"]
        e_list = stats[bidir]["edges_cov"]
        print(f"\n=== {label} ({len(paths)} instâncias) ===")
        print(
            f"Diversidade média (Jaccard): "
            f"{sum(j_list)/len(j_list):.1f}% (mín {min(j_list):.1f}% | máx {max(j_list):.1f}%)"
        )
        print(
            f"Arestas distintas por inst.: "
            f"{sum(e_list)/len(e_list):.1f} (mín {min(e_list)} | máx {max(e_list)})"
        )

    print(
        f"\nGanho médio de novas arestas (bidirecional vs. anti-horário): "
        f"+{sum(ganho_arestas_pct)/len(ganho_arestas_pct):.1f}%"
    )


if __name__ == "__main__":
    paths = sorted(Path("data/raw").glob("*/*.vrp"))
    avaliar_diversidade(paths, proportion=0.5)