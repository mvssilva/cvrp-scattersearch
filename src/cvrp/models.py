from dataclasses import dataclass, field
from typing import List, Set, Tuple
import numpy as np

@dataclass(frozen=True)
class CVRPInstance:
    name: str
    dimension: int          # Quantidade total de pontos no mapa (depósito + clientes)
    num_vehicles: int       # Quantidade de caminhoes disponiveis (K)
    capacity: int           # Quanto peso cada caminhão consegue aguentar(Q)
    edge_weight_type: str   # Como a distancia é calculado (Tem que mapear essa informação no readme, basicamente ver quais são utilizadas nas instancias do problema e descobrir como elas se comportam no código, algo tipo EUC_2D = distancia euclidiana arredondada para o inteiro mais próximo)
    coords: np.ndarray      # Shape: (dimension, 2); Coordenadas (X,Y) de cada ponto
    demands: np.ndarray     # Shape: (dimension,) -> índice 0 é o depósito (demanda 0); Vetor de tamanho dimension com o pedido de cada cliente
    dist_matrix: np.ndarray # Shape: (dimension, dimension); Matriz de distancias, a posição [i][j] guarda a distância já calculada entre o ponto i e o ponto j.
    nearest_neighbors: List[List[int]] # Para cada nó, lista dos clientes mais próximos
    
    # Espelhos em listas nativas do Python (até 5x mais rápido que numpy em loops escalares)
    dist_list: List[List[int]] = field(repr=False, default_factory=list)
    demand_list: List[int] = field(repr=False, default_factory=list)
    depot: int = 0 # Definição do indice que corresponde ao indice do deposito

    @property
    def num_customers(self) -> int:
        return self.dimension - 1

class Route:
    """Representa a rota de um único veículo (sem armazenar o depósito nas pontas)."""
    __slots__ = ("customers", "load", "cost")

    def __init__(self, customers: List[int] = None, load: int = 0, cost: int = 0):
        # Armazena apenas os clientes [c1, c2, ..., ck]; o depósito (0) é implícito no início e fim
        self.customers: List[int] = customers if customers is not None else []
        self.load: int = load
        self.cost: int = cost

    def copy(self) -> "Route":
        return Route(self.customers.copy(), self.load, self.cost)

    def recalculate(self, instance: CVRPInstance) -> None:
        """Recalcula carga e distância da rota em O(k)."""
        if not self.customers:
            self.load = 0
            self.cost = 0
            return

        dist = instance.dist_list
        demands = instance.demand_list
        depot = instance.depot

        c_list = self.customers
        total_load = 0
        # Arco de saída do depósito para o primeiro cliente
        total_cost = dist[depot][c_list[0]]

        for idx in range(len(c_list) - 1):
            u = c_list[idx]
            v = c_list[idx + 1]
            total_load += demands[u]
            total_cost += dist[u][v]

        # Último cliente e retorno ao depósito
        last = c_list[-1]
        total_load += demands[last]
        total_cost += dist[last][depot]

        self.load = total_load
        self.cost = total_cost

    def is_feasible(self, capacity: int) -> bool:
        return self.load <= capacity

class Solution:
    """Representa uma solução completa do CVRP para o Scatter Search."""
    __slots__ = ("routes", "total_cost", "_arcs_cache")

    def __init__(self, routes: List[Route] = None, total_cost: int = 0):
        self.routes: List[Route] = routes if routes is not None else []
        self.total_cost: int = total_cost
        self._arcs_cache: Set[Tuple[int, int]] | None = None

    def copy(self) -> "Solution":
        sol = Solution([r.copy() for r in self.routes], self.total_cost)
        if self._arcs_cache is not None:
            sol._arcs_cache = self._arcs_cache.copy()
        return sol

    def invalidate_cache(self) -> None:
        """Deve ser chamado sempre que uma busca local alterar as rotas."""
        self._arcs_cache = None

    def evaluate(self, instance: CVRPInstance) -> int:
        """Recalcula todas as rotas e atualiza o custo total."""
        total = 0
        for route in self.routes:
            route.recalculate(instance)
            total += route.cost
        self.total_cost = total
        self.invalidate_cache()
        return total

    def is_feasible(self, instance: CVRPInstance) -> bool:
        """Valida as restrições fundamentais do CVRP."""
        if len(self.routes) > instance.num_vehicles:
            return False

        visited = set()
        for route in self.routes:
            if route.load > instance.capacity:
                return False
            for cust in route.customers:
                if cust in visited or cust == instance.depot:
                    return False
                visited.add(cust)

        return len(visited) == instance.num_customers

    def get_arcs(self, depot: int = 0) -> Set[Tuple[int, int]]:
        """Retorna o conjunto de arcos (u, v) ativos na solução ($x_{ij} = 1$)."""
        if self._arcs_cache is None:
            arcs = set()
            for route in self.routes:
                if not route.customers:
                    continue
                prev = depot
                for cust in route.customers:
                    arcs.add((prev, cust))
                    prev = cust
                arcs.add((prev, depot))
            self._arcs_cache = arcs
        return self._arcs_cache

    def distance_to(self, other: "Solution") -> int:
        """
        Mede a dissimilaridade entre duas soluções para o RefSet.
        Retorna a quantidade de arcos que não são compartilhados entre ambas.
        """
        arcs_a = self.get_arcs()
        arcs_b = other.get_arcs()
        return len(arcs_a.symmetric_difference(arcs_b))


# NÃO VALIDEI ESSES VALORES AINDA, TALVEZ SEJA MELHOR PROCURAR OS RESULTADOS EXATOS
# NO SITE QUE CAPTUREI AS INSTANCIAS DE ENTRADA
# Valores ótimos conhecidos (BKS) oficiais da CVRPLIB para os conjuntos A, B e F
CVRPLIB_BKS: dict[str, int] = {
    # Set A
    "A-n32-k5": 784, "A-n33-k5": 661, "A-n33-k6": 742, "A-n34-k5": 778,
    "A-n36-k5": 799, "A-n37-k5": 669, "A-n37-k6": 949, "A-n38-k5": 730,
    "A-n39-k5": 822, "A-n39-k6": 831, "A-n44-k6": 937, "A-n45-k6": 944,
    "A-n45-k7": 1146, "A-n46-k7": 914, "A-n48-k7": 1073, "A-n53-k7": 1010,
    "A-n54-k7": 1167, "A-n55-k9": 1073, "A-n60-k9": 1354, "A-n61-k9": 1034,
    "A-n62-k8": 1288, "A-n63-k10": 1314, "A-n63-k9": 1616, "A-n64-k9": 1401,
    "A-n65-k9": 1174, "A-n69-k9": 1159, "A-n80-k10": 1763,
    # Set B
    "B-n31-k5": 672, "B-n34-k5": 788, "B-n35-k5": 955, "B-n38-k6": 805,
    "B-n39-k5": 549, "B-n41-k6": 829, "B-n43-k6": 742, "B-n44-k7": 909,
    "B-n45-k5": 751, "B-n45-k6": 678, "B-n50-k7": 741, "B-n50-k8": 1312,
    "B-n51-k7": 1032, "B-n52-k7": 747, "B-n56-k7": 707, "B-n57-k7": 1153,
    "B-n57-k9": 1598, "B-n63-k10": 1496, "B-n64-k9": 861, "B-n66-k9": 1316,
    "B-n67-k10": 1032, "B-n68-k9": 1272, "B-n78-k10": 1221,
    # Set F
    "F-n45-k4": 724, "F-n72-k4": 237, "F-n135-k7": 1162,
}