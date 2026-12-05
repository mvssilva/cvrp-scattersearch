from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from src.cvrp.models import Solution


EdgeSet = frozenset[Tuple[int, int]]


def solution_edges(sol: Solution) -> EdgeSet:
    """
    Retorna a assinatura canônica de arestas não-direcionadas da solução.
    Evita tratar rotas invertidas como estruturas distintas no CVRP simétrico.
    """
    return frozenset((min(u, v), max(u, v)) for u, v in sol.get_arcs())


def edge_distance(edges_a: EdgeSet, edges_b: EdgeSet) -> int:
    """Diferença simétrica entre conjuntos de arestas (métrica de dissimilaridade)."""
    return len(edges_a ^ edges_b)


@dataclass
class RefSetEntry:
    """Elemento armazenado no Reference Set com metadados para rastreio no Método 4."""
    entry_id: int
    solution: Solution
    edges: EdgeSet
    tier: str  # "quality" | "diversity" | "offspring"


class RefSet:
    """
    Método 3 do Scatter Search (Laguna & Martí, 2003):
    Mantém um conjunto compacto de b = b1 + b2 soluções de alta qualidade e diversidade.
    """

    def __init__(self, b: int = 10, b1_ratio: float = 0.5):
        if b < 2:
            raise ValueError(f"O tamanho b do RefSet deve ser >= 2 (recebido: {b}).")
        if not (0.0 < b1_ratio < 1.0):
            raise ValueError(f"b1_ratio deve estar no intervalo (0, 1) (recebido: {b1_ratio}).")

        self.b: int = b
        self.b1_ratio: float = b1_ratio
        self.b1: int = max(1, min(b - 1, round(b * b1_ratio)))
        self.b2: int = b - self.b1

        self.entries: List[RefSetEntry] = []
        self._signatures: Set[EdgeSet] = set()
        self._next_id: int = 0

    @property
    def size(self) -> int:
        return len(self.entries)

    @property
    def best(self) -> Optional[RefSetEntry]:
        return self.entries[0] if self.entries else None

    @property
    def worst(self) -> Optional[RefSetEntry]:
        return self.entries[-1] if self.entries else None

    def _allocate_id(self) -> int:
        eid = self._next_id
        self._next_id += 1
        return eid

    def _deduplicate(self, population: List[Solution]) -> List[Tuple[Solution, EdgeSet]]:
        """Remove duplicatas estruturais mantendo a ordem de menor custo."""
        unique_map: Dict[EdgeSet, Solution] = {}
        for sol in population:
            edges = solution_edges(sol)
            if edges not in unique_map or sol.total_cost < unique_map[edges].total_cost:
                unique_map[edges] = sol

        items = [(sol, edges) for edges, sol in unique_map.items()]
        items.sort(key=lambda item: item[0].total_cost)
        return items

    def _fill_diverse_max_min(
        self,
        candidates: List[Tuple[Solution, EdgeSet]],
        count: int,
    ) -> List[Solution]:
        """
        Seleciona até 'count' soluções de 'candidates' pelo critério Max-Min iterativo.
        Retorna as soluções não selecionadas (pool remanescente para eventual rebuild).
        """
        if count <= 0 or not candidates:
            return [sol for sol, _ in candidates]

        # Inicializa a distância mínima de cada candidato até o RefSet atual
        remaining: Dict[int, Tuple[Solution, EdgeSet]] = {
            idx: item for idx, item in enumerate(candidates)
        }
        min_dists: Dict[int, int] = {
            idx: min(edge_distance(edges, e.edges) for e in self.entries)
            for idx, (_, edges) in remaining.items()
        }

        for _ in range(min(count, len(remaining))):
            # Maximiza a distância mínima; em empate, prefere menor custo
            best_idx = max(
                remaining.keys(),
                key=lambda idx: (min_dists[idx], -remaining[idx][0].total_cost),
            )
            chosen_sol, chosen_edges = remaining.pop(best_idx)
            min_dists.pop(best_idx)

            self.entries.append(
                RefSetEntry(
                    entry_id=self._allocate_id(),
                    solution=chosen_sol.copy(),
                    edges=chosen_edges,
                    tier="diversity",
                )
            )
            self._signatures.add(chosen_edges)

            # Atualiza incrementalmente a distância mínima dos candidatos restantes
            for idx, (_, cand_edges) in remaining.items():
                d = edge_distance(cand_edges, chosen_edges)
                if d < min_dists[idx]:
                    min_dists[idx] = d

        return [sol for sol, _ in remaining.values()]

    def build(self, population: List[Solution], verbose: bool = False) -> List[Solution]:
        """
        Constrói o RefSet inicial a partir da população melhorada P:
          1. Deduplica P por assinatura de arestas não-direcionadas.
          2. Seleciona as b1 melhores soluções por custo (Qualidade).
          3. Seleciona as b2 soluções mais diversas via Max-Min (Diversidade).
        Retorna o pool de soluções únicas não utilizadas (útil para rebuild).
        """
        self.entries.clear()
        self._signatures.clear()

        unique_items = self._deduplicate(population)
        if not unique_items:
            return []

        # Proteção para instâncias pequenas (ex: A-n34-k5 quando |P_unico| < b)
        eff_b = min(self.b, len(unique_items))
        if eff_b == 1:
            eff_b1, eff_b2 = 1, 0
        else:
            eff_b1 = max(1, min(eff_b - 1, round(eff_b * self.b1_ratio)))
            eff_b2 = eff_b - eff_b1

        # 1. Subconjunto de Qualidade (RefSet_1)
        for sol, edges in unique_items[:eff_b1]:
            self.entries.append(
                RefSetEntry(
                    entry_id=self._allocate_id(),
                    solution=sol.copy(),
                    edges=edges,
                    tier="quality",
                )
            )
            self._signatures.add(edges)

        # 2. Subconjunto de Diversidade (RefSet_2)
        leftover_pool = self._fill_diverse_max_min(unique_items[eff_b1:], eff_b2)

        # Mantém o RefSet ordenado por custo crescente (entries[0]=melhor, entries[-1]=pior)
        self.entries.sort(key=lambda e: e.solution.total_cost)

        if verbose:
            stats = self.diversity_stats()
            print(
                f"  [RefSet] Construído: {self.size}/{self.b} "
                f"(alvo b1={self.b1}, b2={self.b2} | efetivo b1={eff_b1}, b2={eff_b2}) | "
                f"melhor={self.best.solution.total_cost} | pior={self.worst.solution.total_cost} | "
                f"dist_media={stats['avg_dist']:.1f} | dist_min={stats['min_dist']}"
            )

        return leftover_pool

    def try_add(self, sol: Solution) -> bool:
        """
        Tenta inserir uma solução candidata no RefSet (critério de qualidade + unicidade).
        Retorna True se o RefSet foi modificado.
        """
        edges = solution_edges(sol)
        if edges in self._signatures:
            return False

        # Caso o RefSet tenha começado abaixo do alvo b (instâncias pequenas), preenche primeiro
        if len(self.entries) < self.b:
            self.entries.append(
                RefSetEntry(
                    entry_id=self._allocate_id(),
                    solution=sol.copy(),
                    edges=edges,
                    tier="offspring",
                )
            )
            self._signatures.add(edges)
            self.entries.sort(key=lambda e: e.solution.total_cost)
            return True

        # Substitui a pior solução se a candidata for estritamente melhor
        if sol.total_cost < self.entries[-1].solution.total_cost:
            removed = self.entries.pop()
            self._signatures.remove(removed.edges)

            self.entries.append(
                RefSetEntry(
                    entry_id=self._allocate_id(),
                    solution=sol.copy(),
                    edges=edges,
                    tier="offspring",
                )
            )
            self._signatures.add(edges)
            self.entries.sort(key=lambda e: e.solution.total_cost)
            return True

        return False

    def update_static(self, candidates: List[Solution]) -> int:
        """
        Atualização estática do RefSet ao final de um ciclo de combinações.
        Ordena os candidatos por custo para inserir primeiro os melhores e retorna
        quantas novas soluções entraram no RefSet.
        """
        ordered = sorted(candidates, key=lambda s: s.total_cost)
        accepted = 0
        for sol in ordered:
            if self.try_add(sol):
                accepted += 1
        return accepted

    def rebuild(
        self,
        pool: List[Solution],
        exclude_signatures: Optional[Set[EdgeSet]] = None,
        verbose: bool = False,
    ) -> Tuple[int, List[Solution]]:
        """
        RefSet Rebuilding (Laguna & Martí, 2003):
        Preserva as b1 melhores soluções e substitui as demais pelas b2 mais diversas
        do pool que ainda não participaram do RefSet.
        """
        if not self.entries or not pool:
            return 0, pool

        keep = min(self.b1, len(self.entries))
        self.entries = self.entries[:keep]
        self._signatures = {e.edges for e in self.entries}

        blocked = self._signatures if exclude_signatures is None else (self._signatures | exclude_signatures)

        unique_pool = [
            (sol, edges)
            for sol, edges in self._deduplicate(pool)
            if edges not in blocked
        ]

        before = len(self.entries)
        slots_to_fill = self.b - before
        remaining_pool = self._fill_diverse_max_min(unique_pool, slots_to_fill)
        self.entries.sort(key=lambda e: e.solution.total_cost)
        added = len(self.entries) - before

        if verbose:
            print(f"  [RefSet Rebuild] Mantidas={keep} | Novas diversas={added} | Total={self.size}")

        return added, remaining_pool

    def diversity_stats(self) -> Dict[str, float]:
        """Calcula estatísticas de dissimilaridade entre todos os pares do RefSet."""
        n = len(self.entries)
        if n < 2:
            return {"min_dist": 0, "avg_dist": 0.0, "max_dist": 0}

        dists = [
            edge_distance(self.entries[i].edges, self.entries[j].edges)
            for i in range(n - 1)
            for j in range(i + 1, n)
        ]
        return {
            "min_dist": min(dists),
            "avg_dist": sum(dists) / len(dists),
            "max_dist": max(dists),
        }