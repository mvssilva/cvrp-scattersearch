from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from src.scatter_search.refset import RefSet, RefSetEntry


@dataclass(frozen=True)
class SolutionPair:
    """
    Par de soluções-pai gerado pelo Método 4.
    Por convenção, parent_a.solution.total_cost <= parent_b.solution.total_cost.
    """
    parent_a: RefSetEntry
    parent_b: RefSetEntry
    group: str  # "QQ" | "QD" | "DD"

    @property
    def key(self) -> Tuple[int, int]:
        a, b = self.parent_a.entry_id, self.parent_b.entry_id
        return (a, b) if a < b else (b, a)


class SubsetGenerator:
    """
    Método 4 do Scatter Search (Geração de Subconjuntos - Tipo 1: pares).

    Gera todos os pares inéditos do RefSet priorizados em três grupos:
      1. QQ (Qualidade x Qualidade): intensificação entre as b1 melhores soluções.
      2. QD (Qualidade x Diversidade): equilíbrio entre elite e novas estruturas.
      3. DD (Diversidade x Diversidade): exploração entre soluções mais distantes.
    """

    VALID_GROUPS = ("QQ", "QD", "DD")

    def __init__(self, group_priority: Tuple[str, ...] = ("QQ", "QD", "DD")):
        for g in group_priority:
            if g not in self.VALID_GROUPS:
                raise ValueError(f"Grupo inválido '{g}'. Use valores de {self.VALID_GROUPS}.")

        self.group_priority: Tuple[str, ...] = group_priority
        self._combined_pairs: Set[Tuple[int, int]] = set()
        self.generated_counts: Dict[str, int] = {g: 0 for g in self.VALID_GROUPS}

    def reset(self) -> None:
        """Limpa o histórico de pares combinados (para reiniciar uma nova execução)."""
        self._combined_pairs.clear()
        self.generated_counts = {g: 0 for g in self.VALID_GROUPS}

    def generate(self, refset: RefSet, verbose: bool = False) -> List[SolutionPair]:
        """
        Retorna a lista de pares ainda não combinados presentes no RefSet atual,
        ordenados conforme self.group_priority (padrão: QQ -> QD -> DD).

        Retorna lista vazia quando não há mais pares inéditos (critério de parada
        do ciclo interno do Scatter Search).
        """
        entries = refset.entries
        n = len(entries)
        if n < 2:
            return []

        # Partição posicional consistente com RefSet.build (entries já vem ordenado por custo)
        split = max(1, min(n - 1, round(n * refset.b1_ratio)))

        buckets: Dict[str, List[SolutionPair]] = {g: [] for g in self.group_priority}

        for i in range(n - 1):
            e1 = entries[i]
            for j in range(i + 1, n):
                e2 = entries[j]

                pair_key = (
                    (e1.entry_id, e2.entry_id)
                    if e1.entry_id < e2.entry_id
                    else (e2.entry_id, e1.entry_id)
                )
                if pair_key in self._combined_pairs:
                    continue

                if i < split and j < split:
                    group = "QQ"
                elif i < split:
                    group = "QD"
                else:
                    group = "DD"

                if group not in buckets:
                    continue

                # Como entries está ordenado por custo crescente e i < j,
                # e1 já é garantidamente melhor ou igual a e2.
                buckets[group].append(SolutionPair(parent_a=e1, parent_b=e2, group=group))
                self._combined_pairs.add(pair_key)

        pairs: List[SolutionPair] = []
        for g in self.group_priority:
            pairs.extend(buckets[g])
            self.generated_counts[g] += len(buckets[g])

        if verbose:
            summary = " | ".join(f"{g}={len(buckets[g])}" for g in self.group_priority)
            print(f"  [Subsets] Novos pares: {len(pairs)} ({summary})")

        return pairs