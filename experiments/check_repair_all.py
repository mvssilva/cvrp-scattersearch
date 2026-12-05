import time
from pathlib import Path
from src.cvrp.instance_reader import read_vrp_instance
from src.scatter_search.diversification import (
    generate_diverse_population,
    get_start_indices,
)
from src.scatter_search.improvement import repair_solution


def undirected_signature(sol) -> frozenset:
    """Assinatura não-direcionada: trata uma rota e sua versão invertida como idênticas."""
    return frozenset((min(u, v), max(u, v)) for u, v in sol.get_arcs())


def main():
    prop = 0.5
    bidirectional = True
    vrp_files = sorted(Path("data/raw").rglob("*.vrp"))
    modo = "BIDIRECIONAL (anti-horário + horário)" if bidirectional else "UNIDIRECIONAL (anti-horário)"

    print(f"=== DIAGNÓSTICO DA DIVERSIFICAÇÃO E REPARO ({len(vrp_files)} instâncias) ===")
    print(f"Configuração: proportion={prop} | modo={modo}\n")
    print("Legenda das etapas:")
    print("  [1. DIVERSIFICAÇÃO]  Tent = varreduras tentadas | P = únicas geradas | Dup = descartadas por repetição")
    print("  [2. REPARO]          Dir  = já nasceram viáveis | Ext = com rota extra | Rec = extras recuperadas")
    print("  [3. SAÍDA P/ REFSET] Unic = viáveis únicas finais (descontando colisões pós-reparo e espelhadas)\n")

    header = (
        f"{'Instância':<12} {'n':>3} {'K':>2} {'Ocup%':>6} | "
        f"{'Tent':>4} {'P':>3} {'Dup':>3} | "
        f"{'Dir':>3} {'Ext':>3} {'Rec':>3} | "
        f"{'Unic':>4} | {'ms':>6}  {'Status'}"
    )
    print(header)
    print("-" * len(header))

    low_feasible = []
    zero_feasible = []

    # Acumuladores do resumo geral
    tot_tent = 0
    tot_p = 0
    tot_dir = 0
    tot_ext = 0
    tot_rec = 0
    tot_colisoes_reparo = 0
    tot_unic = 0
    min_unic = (float("inf"), "")
    max_unic = (-1, "")

    t_total = time.perf_counter()

    for path in vrp_files:
        inst = read_vrp_instance(path)
        ocup = (sum(inst.demand_list) / (inst.num_vehicles * inst.capacity)) * 100

        num_cuts = len(get_start_indices(inst.num_customers, proportion=prop))
        tentativas = num_cuts * (2 if bidirectional else 1)

        t0 = time.perf_counter()
        pop = generate_diverse_population(
            inst, proportion=prop, bidirectional=bidirectional
        )
        repaired = [repair_solution(s, inst) for s in pop]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        dup_gen = tentativas - len(pop)
        diretas = sum(1 for s in pop if s.is_feasible(inst))
        extras = len(pop) - diretas
        recuperadas = sum(
            1
            for orig, rep in zip(pop, repaired)
            if not orig.is_feasible(inst) and rep.is_feasible(inst)
        )

        feasible_list = [s for s in repaired if s.is_feasible(inst)]
        unique_feasible = len({undirected_signature(s) for s in feasible_list})
        colisoes_reparo = len(feasible_list) - unique_feasible

        # Atualiza acumuladores
        tot_tent += tentativas
        tot_p += len(pop)
        tot_dir += diretas
        tot_ext += extras
        tot_rec += recuperadas
        tot_colisoes_reparo += colisoes_reparo
        tot_unic += unique_feasible

        if unique_feasible < min_unic[0]:
            min_unic = (unique_feasible, inst.name)
        if unique_feasible > max_unic[0]:
            max_unic = (unique_feasible, inst.name)

        status = "OK"
        if unique_feasible == 0:
            status = "CRÍTICO (0)"
            zero_feasible.append(inst.name)
        elif unique_feasible < 10:
            status = "ATENÇÃO (<10)"
            low_feasible.append((inst.name, unique_feasible, len(pop)))

        print(
            f"{inst.name:<12} {inst.num_customers:>3} {inst.num_vehicles:>2} {ocup:>5.1f}% | "
            f"{tentativas:>4} {len(pop):>3} {dup_gen:>3} | "
            f"{diretas:>3} {extras:>3} {recuperadas:>3} | "
            f"{unique_feasible:>4} | {elapsed_ms:>6.1f}  {status}"
        )

    total_sec = time.perf_counter() - t_total
    taxa_aprov_div = (tot_p / tot_tent * 100) if tot_tent else 0.0
    taxa_rec = (tot_rec / tot_ext * 100) if tot_ext else 0.0
    media_unic = tot_unic / len(vrp_files)

    print("-" * len(header))
    print(f"Tempo total nas {len(vrp_files)} instâncias: {total_sec:.2f}s")
    print(
        f"1. Diversificação: {tot_p}/{tot_tent} soluções únicas geradas "
        f"({taxa_aprov_div:.1f}% de aproveitamento; {tot_tent - tot_p} duplicadas descartadas)"
    )
    print(
        f"2. Reparo:         {tot_dir} já nasceram viáveis | "
        f"{tot_rec}/{tot_ext} com rota extra foram recuperadas ({taxa_rec:.1f}%)"
    )
    print(
        f"3. Saída RefSet:   média de {media_unic:.1f} viáveis únicas/instância "
        f"(mín={min_unic[0]} em {min_unic[1]} | máx={max_unic[0]} em {max_unic[1]})"
    )
    print(f"   Colisões pós-reparo (soluções diferentes que viraram iguais): {tot_colisoes_reparo}")
    print(f"   Instâncias zeradas (0 viáveis):     {len(zero_feasible)} -> {zero_feasible}")
    print(f"   Instâncias com menos de 10 viáveis: {len(low_feasible)} -> {low_feasible}")


if __name__ == "__main__":
    main()