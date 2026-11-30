```markdown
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

### Decisões de Arquitetura e Identidade do Projeto
- **Simplicidade explicável e fidelidade ao Scatter Search:** Em vez de misturar múltiplas heurísticas aleatórias na geração inicial, o Método 1 usa um único gerador sistemático e 100% determinístico baseado em varredura polar proporcional ao número de clientes $n$.
- **Separação de responsabilidades (Reparo no Método 2):** O Método 1 permite a criação de veículos fictícios provisórios ($> K$) quando a capacidade aperta, delegando o reparo estrutural para a Fase 1 do Método 2 (`improvement.py`), que também será reaproveitado após a Combinação (Método 5).
- **Reparo barato + filtro por diversidade:** Em instâncias com ocupação extrema (>98%), soluções que continuam inviáveis após o reparo leve são descartadas, confiando no tamanho da população inicial $P$ para suprir soluções viáveis suficientes para o `RefSet`.

---

## 2. Estrutura de Diretórios do Repositório
```text
cvrp-scattersearch/
├── data/
│   ├── raw/
│   │   ├── A/ (27 instâncias .vrp)
│   │   ├── B/ (23 instâncias .vrp)
│   │   └── F/ (3 instâncias .vrp)
│   ├── toy/
│   │   └── toy-n9-k3.vrp (Instância didática criada para validação passo a passo)
│   └── instances_summary.csv (Gerado e validado)
├── docs/
├── experiments/
│   ├── calibration.py
│   ├── check_repair_all.py (Validação do Método 1 + Reparo nas 53 instâncias)
│   ├── debug_diversification.py (Testes unitários/visuais do Método 1)
│   ├── debug_improvement.py (Testes passo a passo do Método 2)
│   └── runner.py
└── src/
    ├── cvrp/
    │   ├── instance_reader.py
    │   └── models.py
    └── scatter_search/
        ├── combination.py
        ├── diversification.py
        ├── improvement.py
        ├── refset.py
        ├── scatter_search.py
        └── subset_generation.py

```

*Ambiente de execução:* Windows (PowerShell), executando módulos a partir da raiz do repositório via `python -m experiments.<nome_do_script>`.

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
* **Insight crítico dos dados:** Muitas instâncias possuem folga de capacidade extremamente apertada (ex: `B-n57-k7` com **99,6%** de ocupação da frota, `A-n45-k6` com **98,8%**, `B-n45-k6` com **98,7%**).

### 3.4. `src/scatter_search/diversification.py` — Método 1 (Concluído e Validado)

Implementação determinística e sistemática baseada em varredura polar com corte direto por cliente:

* `get_polar_angles(instance, verbose=False)`: Ordena os clientes no ciclo trigonométrico padrão $[0^\circ, 360^\circ)$ em sentido anti-horário (Q1 $\to$ Q2 $\to$ Q3 $\to$ Q4).
* `get_start_indices(num_customers, proportion=0.5)`: Seleciona $m = \min(n, \max(1, \lfloor \text{proportion} \cdot n \rfloor))$ clientes igualmente espaçados no anel polar como pontos de partida. Isso evita desperdício de cortes em quadrantes vazios quando o depósito não é central (como observado na `A-n32-k5`).
* `build_solution_from_order(customer_order, instance)`: Aloca clientes sequencialmente mantendo coesão angular; ao atingir $K$ veículos abertos, tenta reaproveitar folga no veículo real mais próximo antes de abrir veículo fictício provisório ($> K$).
* `generate_diverse_population(instance, proportion=0.5, verbose=False) -> List[Solution]`: Gera população inicial $P$ filtrando soluções duplicadas por `frozenset(sol.get_arcs())`.

### 3.5. `src/scatter_search/improvement.py` — Método 2 (Em Andamento)

Estruturado em duas fases (Reparo + Busca Local):

* **Fase 1 — Reparo (`repair_solution`) [Concluída e Validada nas 53 instâncias]:**
* Esvazia a rota extra mais leve tentando acomodar seus clientes (do mais pesado ao mais leve) em 3 níveis progressivos:
1. `_try_direct_insert`: Encaixe direto na melhor posição (`_best_insertion`) de uma rota com folga.
2. `_try_make_room_relocate`: Move 1 cliente entre duas rotas reais (`1-0`) para abrir espaço.
3. `_try_lighten_extra`: Troca o cliente pesado da rota extra por um cliente estritamente mais leve de uma rota real (redução estrita de carga garante convergência sem loops).


* **Resultado da validação (`experiments/check_repair_all.py`, `proportion=0.5`):**
* Tempo total nas 53 instâncias (Método 1 + Reparo): **0,48s**.
* **0 instâncias zeradas**; 52 de 53 instâncias com $\ge 10$ soluções viáveis únicas (apenas `A-n34-k5` teve 9/9 viáveis únicas).
* Recuperação em instâncias críticas: `B-n57-k7` (0/28 $\to$ 19/28), `A-n45-k6` (0/22 $\to$ 21/22), `A-n61-k9` (0/30 $\to$ 28/30), `B-n64-k9` (0/31 $\to$ 30/31), `F-n135-k7` (32/67 $\to$ 67/67).




* **Fase 2 — Operadores de Busca Local [Código Inserido — Pendente de Revisão Conceitual e Testes]:**
* Intra-rota: `two_opt_route` e `apply_two_opt` (First-Improvement, $\Delta$ em $O(1)$).
* Entre-rotas: `relocate_inter_route` (`1-0`) e `swap_inter_route` (`1-1`) (First-Improvement, $\Delta$ em $O(1)$ com checagem de capacidade $Q$, atualização incremental *in-place*).
* **Pendente:** Revisar e entender linha a linha a lógica dos três operadores (`2-opt`, `Relocate`, `Swap`), rodar a auditoria de custo incremental vs. exato em `experiments/debug_improvement.py` e implementar o orquestrador VND (`improve_solution`).



---

## 4. Ponto de Parada e Próximos Passos (Roadmap)

1. **[PRÓXIMO PASSO IMEDIATO] Revisar e Finalizar o Método 2 (`src/scatter_search/improvement.py`):**
* Destrinchar passo a passo o funcionamento real no código dos 3 operadores já inseridos (`two_opt_route`, `relocate_inter_route` e `swap_inter_route`), possivelmente usando a instância toy `toy-n9-k3.vrp` com prints.
* Executar `experiments/debug_improvement.py` para validar auditoria (`incremental == exact` e `is_feasible == True`) e medir o ganho de gap.
* Implementar a função orquestradora `improve_solution(solution, instance)` encadeando **Fase 1 (Reparo)** $\to$ **Fase 2 (VND combinando `2-opt`, `Relocate` e `Swap` até ótimo local)**.


2. **Implementar Método 3 (`src/scatter_search/refset.py`):**
* Construção e atualização do `RefSet` de tamanho $b = b_1 + b_2$ ($b_1$ melhores soluções por custo + $b_2$ soluções mais diversas via `sol.distance_to()`), com proteção `min(b, len(feasible_pop))` para casos como `A-n34-k5`.


3. **Implementar Método 4 (`src/scatter_search/subset_generation.py`):**
* Geração de pares de soluções do `RefSet` (controlando pares já combinados para evitar retrabalho).


4. **Implementar Método 5 (`src/scatter_search/combination.py`):**
* Combinação estruturada de soluções-pai (preservando arcos comuns; rotas excedentes que surgirem serão reparadas pelo próprio Método 2).


5. **Orquestrador e Experimentos (`src/scatter_search/scatter_search.py`, `calibration.py`, `runner.py`):**
* Loop principal do Scatter Search, calibração de parâmetros (incluindo `proportion` do Método 1 e tamanhos $b_1, b_2$ do `RefSet`) e bateria de testes nas 53 instâncias comparando com `CVRPLIB_BKS`.



```

```