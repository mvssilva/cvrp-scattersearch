# Contexto de Desenvolvimento: CVRP via Scatter Search (Atividade T2)

## 1. Visão Geral do Projeto
Implementação da meta-heurística **Scatter Search** em Python para resolver o **Problema de Roteamento de Veículos Capacitados (CVRP)** utilizando 53 instâncias da biblioteca **CVRPLIB** (Conjuntos A, B e F).

### Regras de Negócio e Formulação (CVRP)
- **Grafo e Vértices:** Depósito central normalizado no índice `0` ($q_0 = 0$) e $n$ clientes nos índices `1` a `N-1`, com demandas conhecidas $q_i$.
- **Frota Homogênea:** Exatamente $K$ veículos disponíveis, cada um com capacidade máxima $Q$.
- **Restrições Rígidas:**
  1. Cada cliente deve ser atendido exatamente uma vez por um único veículo.
  2. Todas as rotas iniciam e terminam no depósito (`0`).
  3. A carga total de cada rota não pode ultrapassar $Q$.
  4. O número total de rotas ativas não pode ultrapassar $K$.
- **Função Objetivo:** Minimizar a distância total percorrida. Convenção `EUC_2D` da CVRPLIB aplica arredondamento para o inteiro mais próximo: $\lfloor d_{ij} + 0.5 \rfloor$.

---

## 2. Estrutura de Diretórios do Repositório
```text
cvrp-scattersearch/
├── data/
│   ├── raw/
│   │   ├── A/ (27 instâncias .vrp)
│   │   ├── B/ (23 instâncias .vrp)
│   │   └── F/ (3 instâncias .vrp)
│   └── instances_summary.csv (Gerado e validado)
├── docs/
├── experiments/
│   ├── calibration.py
│   └── runner.py
├── scatter_search/ (ou src/scatter_search/)
│   ├── combination.py
│   ├── diversification.py
│   ├── improvement.py
│   ├── refset.py
│   ├── scatter_search.py
│   └── subset_generation.py
└── src/
    └── cvrp/
        ├── instance_reader.py
        └── models.py

```

---

## 3. O Que Já Foi Implementado e Validado

### 3.1. `src/cvrp/models.py` (Concluído)

Estruturas de dados otimizadas para $O(1)$ na avaliação de movimentos e $O(n)$ no cálculo de dissimilaridade:

* **`CVRPInstance` (dataclass frozen):**
* Atributos: `name`, `dimension` ($N$), `num_vehicles` ($K$), `capacity` ($Q$), `edge_weight_type`, `coords` (`np.ndarray`), `demands` (`np.ndarray`), `dist_matrix` (`np.ndarray` int32), `nearest_neighbors` (`List[List[int]]` contendo apenas clientes `1..N-1` ordenados por proximidade).
* Espelhos em listas puras do Python para velocidade em loops: `dist_list: List[List[int]]`, `demand_list: List[int]`, `depot: int = 0`, property `num_customers` ($N-1$).


* **`Route` (`__slots__ = ("customers", "load", "cost")`):**
* Armazena apenas os clientes `[c1, c2, ..., ck]` (depósito `0` implícito nas pontas).
* Métodos: `copy()`, `recalculate(instance)`, `is_feasible(capacity)`.


* **`Solution` (`__slots__ = ("routes", "total_cost", "_arcs_cache")`):**
* Métodos: `copy()`, `invalidate_cache()`, `evaluate(instance)`, `is_feasible(instance)`, `get_arcs(depot=0) -> Set[Tuple[int, int]]`, `distance_to(other) -> int` (diferença simétrica de arcos ativos para medir diversidade no RefSet).


* **`CVRPLIB_BKS`:** Dicionário estático com os valores ótimos conhecidos (BKS) das 53 instâncias dos conjuntos A, B e F.

### 3.2. `src/cvrp/instance_reader.py` (Concluído)

* Função `read_vrp_instance(file_path, round_distances=True) -> CVRPInstance`.
* Extrai $K$ do nome da instância (`-k(\d+)`) quando não explícito no cabeçalho, reordena nós garantindo o depósito no índice `0`, calcula matriz `EUC_2D` arredondada e pré-processa `nearest_neighbors`.

### 3.3. `experiments/runner.py` (Validação de Instâncias Concluída)

* Leitura recursiva (`rglob("*.vrp")`) validada nas **53 instâncias** (Sets A, B e F) com `STATUS = OK`.
* **Insight crítico dos dados:** Muitas instâncias possuem folga de capacidade extremamente apertada (ex: `B-n57-k7` com **99,6%** de ocupação da frota, `A-n45-k6` com **98,8%**, `B-n45-k6` com **98,7%**). Construtores e operadores de combinação precisam lidar com empacotamento restrito em $K$ veículos.

### 3.4. `scatter_search/diversification.py` (Código Base Em Análise - Falta Integrar/Testar)

* Função principal: `generate_diverse_population(instance, pop_size=40, seed=42) -> List[Solution]`.
* Combina 3 heurísticas construtivas (`generate_sweep_solution`, `generate_SeedCluster_solution` com ordenação First-Fit Decreasing perturbada, e `generate_grasp_nn_solution`) + reparador `_try_pack_customers` com troca `1-1` entre rotas para garantir viabilidade em instâncias com >98% de ocupação + filtro de unicidade por assinatura de arcos (`frozenset(sol.get_arcs())`).

---

## 4. Ponto de Parada e Próximos Passos (Roadmap)

1. **[PRÓXIMO PASSO IMEDIATO] Testar `diversification.py` ou Implementar o Método 2 (`scatter_search/improvement.py`):**
* Criar busca local (VND / First-Improvement ou Best-Improvement) combinando movimentos:
* **Intra-rota:** `2-opt`, `Or-opt` (realocação de 1 ou 2 clientes na mesma rota).
* **Entre-rotas (Inter-route):** `Relocate` (1-0) e `Swap` (1-1) respeitando a capacidade $Q$ (usando avaliação incremental $\Delta$ em $O(1)$ via `instance.dist_list` e `instance.demand_list`).




2. **Implementar Método 3 (`scatter_search/refset.py`):**
* Construção e atualização do `RefSet` de tamanho $b = b_1 + b_2$ ($b_1$ melhores soluções por custo + $b_2$ soluções mais diversas usando `sol.distance_to()`).


3. **Implementar Método 4 (`scatter_search/subset_generation.py`):**
* Geração de pares de soluções do `RefSet` (controlando pares já combinados para evitar retrabalho).


4. **Implementar Método 5 (`scatter_search/combination.py`):**
* Combinação estruturada de soluções-pai (preservando arcos comuns e utilizando reparo de capacidade para manter $\le K$ veículos) seguida pelo Método de Melhoramento.


5. **Orquestrador e Experimentos (`scatter_search/scatter_search.py`, `calibration.py`, `runner.py`):**
* Loop principal do Scatter Search, calibração de parâmetros e bateria de testes nas 53 instâncias comparando com `CVRPLIB_BKS`.



```

```