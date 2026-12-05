```markdown
# Contexto de Desenvolvimento: CVRP via Scatter Search (Atividade T2)

## 1. Visão Geral do Projeto
Implementação completa da meta-heurística **Scatter Search** em Python (baseada em **Laguna & Martí, 2003**) para resolver o **Problema de Roteamento de Veículos Capacitados (CVRP)** nas **53 instâncias** da biblioteca **CVRPLIB** (Conjuntos A, B e F).

### Regras de Negócio e Formulação (CVRP)
- **Grafo e Vértices:** Depósito central normalizado no índice `0` ($q_0 = 0$) e $n = N-1$ clientes nos índices `1` a `N-1`, com demandas conhecidas $q_i$.
- **Frota Homogênea:** Exatamente $K$ veículos disponíveis, cada um com capacidade máxima $Q$.
- **Restrições Rígidas:**
  1. Cada cliente deve ser atendido exatamente uma vez por um único veículo.
  2. Todas as rotas iniciam e terminam no depósito (`0`).
  3. A carga total de cada rota não pode ultrapassar $Q$.
  4. O número total de rotas ativas não pode ultrapassar $K$.
- **Função Objetivo:** Minimizar a distância total percorrida. Convenção `EUC_2D` oficial TSPLIB/CVRPLIB: $\lfloor d_{ij} + 0.5 \rfloor$.

### Decisões de Arquitetura e Identidade do Projeto
- **Diversificação sistemática + Reconstrução guiada por memória:** O Método 1 combina varredura polar **bidirecional** determinística (população inicial $P$) com re-invocação para *RefSet Rebuilding* via *Ruin-and-Recreate* guiado por memória de frequência de arestas (**Glover**) e vizinhança espacial (**Shaw, 1998**).
- **Separação de responsabilidades (Reparo centralizado no Método 2):** Tanto o Método 1 (varredura e rebuild) quanto o Método 5 (combinação) podem empacotar clientes excedentes em rotas provisórias ($> K$, respeitando `load <= Q`), delegando o reparo estrutural para a Fase 1 do Método 2 (`repair_solution`).
- **Métrica de diversidade simétrica:** Como o CVRP (`EUC_2D`) é não-direcionado, deduplicação, distância no `RefSet` e memória de frequência utilizam conjuntos canônicos de arestas `(min(u, v), max(u, v))`, evitando tratar rotas invertidas como soluções distintas.
- **Reprodutibilidade:** Controle explícito de aleatoriedade via `random.Random(seed)` no `ScatterSearchConfig`.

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
│   │   └── toy-n9-k3.vrp
│   └── instances_summary.csv
├── docs/
├── outputs/
│   ├── calibration_results.csv (81 execuções oficiais de calibração)
│   ├── benchmark_runs_raw.csv (265 rodadas individuais: 53 instâncias x 5 seeds)
│   ├── benchmark_summary.csv (Resumo estatístico consolidado das 53 instâncias)
│   ├── validation_<inst>.png / .sol (Auditoria independente e mapa de rotas)
│   ├── story_pipeline_<inst>.png / story_combination_<inst>.png (Visualização didática)
│   ├── convergence_<inst>.png / .csv (Evolução das iterações da melhor execução)
│   └── ttt_plot_<inst>.png / ttt_times_<inst>.csv (TTT-plot para alvo = BKS)
├── experiments/
│   ├── benchmark.py (Experimento oficial: 53 instâncias x 5 execuções em paralelo)
│   ├── calibration.py (Calibração fatorial 3x3x3 em T_CVRP)
│   ├── check_repair_all.py (Validação do Método 1 + Reparo)
│   ├── debug_diversification.py (Testes unitários/visuais do Método 1)
│   ├── debug_improvement.py (Benchmark e auditoria do Método 2 / VND nas 53 instâncias)
│   ├── plot_evaluation.py (Gráfico de convergência por iteração + TTT-plot)
│   ├── runner.py (Validação inicial de leitura das instâncias)
│   ├── validate_solution.py (Auditor independente caixa-preta + mapa de rotas 300 DPI)
│   └── visualize_pipeline.py (Storyboard visual M1 -> M2 -> M5 -> Final)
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

*Ambiente de execução:* Windows (PowerShell), executando módulos a partir da raiz via `python -m experiments.<nome_do_script>`.

---

## 3. Implementação Concluída e Validada

### 3.1. Núcleo CVRP (`src/cvrp/models.py` e `instance_reader.py`) — Concluído

* **`CVRPInstance` (frozen dataclass):** `coords`, `demands`, `dist_matrix`, `nearest_neighbors` (clientes `1..N-1` ordenados por proximidade) e espelhos em listas puras Python (`dist_list`, `demand_list`) para loops rápidos em $O(1)$.
* **`Route` e `Solution` (`__slots__`):** Avaliação exata (`evaluate`), checagem de restrições (`is_feasible`), cache de arcos (`get_arcs`) e tabela `CVRPLIB_BKS` com os 53 ótimos oficiais.
* **`read_vrp_instance`:** Leitura TSPLIB/CVRPLIB validada nas 53 instâncias, normalizando o depósito no índice `0` e extraindo $K$ do cabeçalho ou nome do arquivo.

### 3.2. Método 1 — Diversificação e Reconstrução (`src/scatter_search/diversification.py`) — Concluído

* **População inicial (`generate_diverse_population`):** Varredura polar **bidirecional** (anti-horária e horária) com cortes diretamente sobre clientes igualmente espaçados (`proportion`) e deduplicação por arestas não-direcionadas.
* **Pool de Reconstrução (`generate_rebuild_pool`):** Re-invocação do Método 1 para o *RefSet Rebuilding* sobre os $b_1$ elites, alternando:
1. *Remoção por Frequência* (`_select_customers_frequency`): remove fração `destroy_rate` dos clientes com peso proporcional à frequência das arestas no histórico do `RefSet`.
2. *Remoção Espacial/Radial* (`_select_customers_radial`, **Shaw, 1998**): remove vizinhança geográfica a partir de `nearest_neighbors`.
3. *Reconstrução por Regret-2 Penalizado* (`_reconstruct_regret2_penalized`): penalidade proporcional à frequência normalizada e escalada pelo custo médio das arestas da solução (`freq_alpha`), empacotando excedentes em rotas provisórias para o reparo.



### 3.3. Método 2 — Reparo e Melhoria via VND (`src/scatter_search/improvement.py`) — Concluído

* **Fase 1 (`repair_solution`):** Esvazia rotas excedentes (`> K`) em 3 níveis progressivos: inserção direta (`best_insertion`, exposta como função pública), abertura de espaço `1-0` (`_try_make_room_relocate`) e alívio por troca com cliente estritamente mais leve (`_try_lighten_extra`).
* **Fase 2 (`vnd_local_search`):** **Variable Neighborhood Descent** (**Hansen & Mladenović, 2001**) determinístico, *First-Improvement* com atualização incremental $O(1)$ *in-place*, encadeando:

$$N_1\ (\text{2-opt intra-rota}) \to N_2\ (\text{Relocate 1-0 inter-rotas}) \to N_3\ (\text{Swap 1-1 inter-rotas})$$



reiniciando em $N_1$ a cada melhora até ótimo local conjunto.
* **Orquestrador (`improve_solution`):** Executa Fase 1 $\to$ checagem de viabilidade $\to$ `evaluate()` $\to$ Fase 2 (VND).

### 3.4. Método 3 — Reference Set (`src/scatter_search/refset.py`) — Concluído

* Classe `RefSet(b, b1_ratio)` mantendo $b_1$ soluções de **qualidade** e $b_2 = b - b_1$ de **diversidade** via seleção **Max-Min iterativa** sobre diferença simétrica de arestas não-direcionadas (`EdgeSet`).
* Proteção automática `eff_b = min(b, len(unique_items))` para instâncias menores, atribuição de `entry_id` monotônico por entrada, atualização estática (`try_add` / `update_static`) e reconstrução (`rebuild`) preservando os $b_1$ elites e bloqueando assinaturas já visitadas (`exclude_signatures`).

### 3.5. Método 4 — Geração de Subconjuntos (`src/scatter_search/subset_generation.py`) — Concluído

* Classe `SubsetGenerator` (Subconjunto Tipo 1 — pares inéditos) particionando dinamicamente o `RefSet` ordenado por custo em três grupos priorizados: **`QQ`** (Qualidade × Qualidade), **`QD`** (Qualidade × Diversidade) e **`DD`** (Diversidade × Diversidade).
* Memória de pares já combinados por `(min_id, max_id)` evita retrabalho inclusive após *rebuilds*.

### 3.6. Método 5 — Combinação (`src/scatter_search/combination.py`) — Concluído

* **Combinação por Rotas + Regret-2** (**Potvin & Bengio, 1996**; **Ropke & Pisinger, 2006**):
1. `_inherit_routes`: herança alternada de até $K$ rotas entre os pais priorizando menor taxa de sobreposição e menor custo médio por cliente, removendo duplicatas.
2. `_reinsert_regret2`: reinserção iterativa dos clientes órfãos por arrependimento ($\Delta_2 - \Delta_1$), dando prioridade máxima a clientes críticos que cabem em apenas uma rota (essencial em instâncias com $>98\%$ de ocupação).
3. `_pack_overflow_routes`: empacota eventuais excedentes em rotas provisórias (`<= Q`) para o `repair_solution`.


* `combine_pair(..., symmetric=True)` gera até 2 filhos complementares por par (`(A,B)` e `(B,A)`), descartando duplicatas estruturais antes do VND.

### 3.7. Orquestrador (`src/scatter_search/scatter_search.py`) — Concluído

* Integra M1 $\to$ M2 $\to$ M3 $\to$ Loop `[M4 -> M5 -> M2 -> M3 + RefSet Rebuilding]` mantendo memória de longo prazo (`edge_freq`, `historical_sigs`).
* Suporte flexível a critérios de parada (`max_iterations`, `max_no_improve_iterations`, `max_rebuilds`, `max_no_improve_rebuilds`, `time_limit`, `target_cost` exclusivo para TTT-plot) e histórico completo por iteração (`result.history`).

---

## 4. Resultados Experimentais Consolidados

### 4.1. Baseline do Método 2 — Multi-Start + VND (`experiments/debug_improvement.py`)

* **Configuração:** `prop=0.5`, `bidirectional=True` nas 53 instâncias.
* **Resultado:** Gap médio caiu de **37,33% $\to$ 4,16%** em **9,01s** totais (`0/53` BKS, pior gap `B-n57-k7` com 13,96%, menor diversidade pós-VND `A-n34-k5` com 15 soluções únicas, **0 falhas de auditoria**).

### 4.2. Calibração Manual de Parâmetros (`experiments/calibration.py`)

Protocolo da disciplina sobre $T_{\text{CVRP}} = \{\text{A-n32-k5, A-n80-k10, B-n78-k10}\}$ com limite de 180s por execução:

* **Rodada Exploratória (sem Rebuild, 81 execuções em 137,5s):** Identificou domínio de **`b = 16`** (5 das 6 melhores configurações; Rank 1 fechou em **1,18%** de gap médio em 7,94s) e grande folga computacional frente aos 180s.
* **Calibração Oficial (com Rebuild, `b = 16` fixo, `max_rebuilds = 36`, `estagnação = 12`, `t_max = 180s`, `seed = 42`):**
* Grade $3 \times 3 \times 3 = 27$ combinações por instância (**81 execuções** em **1679,7s**, **0 falhas de auditoria**):
* `proportion` $\in \{0.35, 0.65, 1.00\}$ (efeito médio: `0.51%`, `0.75%`, `0.63%`)
* `b1_ratio` $\in \{0.3, 0.5, 0.7\}$ (efeito médio: **`0.34%`**, `0.69%`, `0.85%`)
* `destroy_rate` $\in \{0.20, 0.35, 0.50\}$ (efeito médio: `0.92%`, `0.56%`, **`0.40%`**)


* **Configuração Vencedora (Rank 1):** `proportion = 1.00`, `b = 16`, `b1_ratio = 0.3`, `destroy_rate = 0.50` $\to$ **0,00% de gap médio** (`A-n32-k5 = 784`, `A-n80-k10 = 1763`, `B-n78-k10 = 1221`, tempo somado `108,29s`).



### 4.3. Experimentos Finais — 53 Instâncias × 5 Execuções (`experiments/benchmark.py`)

* **Protocolo:** Parâmetros calibrados (Rank 1), 5 seeds (`[42, 101, 202, 303, 404]`), `workers = 5`, critério de parada estrito por iterações (`max_iterations = 200` ou `max_no_improve_iterations = 50`).
* **Resultados (265 rodadas, todas encerradas por `stagnation_iter`, 0 falhas de auditoria):**
* **Conjunto A (27 instâncias):** Gap Best **0,07%** | Gap Avg **0,18%** | BKS **23/27** | $\le 1\%$ **27/27** | Tempo médio/run **18,6s**.
* **Conjunto B (23 instâncias):** Gap Best **0,01%** | Gap Avg **0,10%** | BKS **21/23** | $\le 1\%$ **23/23** | Tempo médio/run **18,1s**.
* **Conjunto F (3 instâncias):** Gap Best **0,03%** | Gap Avg **0,13%** | BKS **2/3** | $\le 1\%$ **3/3** | Tempo médio/run **91,6s**.
* **GERAL (53 instâncias | 265 rodadas):** Gap Best **0,04%** | Gap Avg **0,14%** | **BKS atingido em 46/53 instâncias** | **53/53 abaixo de 1%** | Pior Gap Best: `A-n53-k7` (**0,59%**) | Tempo total *wall-clock*: **25,8 min (1547,0s)**.
* **Instâncias sem BKS exato (7 de 53, todas $< 0,60\%$):** `A-n53-k7` (0,59%), `A-n64-k9` (0,57%), `A-n69-k9` (0,43%), `A-n61-k9` (0,29%), `F-n135-k7` (0,09%), `B-n50-k8` (0,08%), `B-n68-k9` (0,08%).



### 4.4. Auditoria e Ferramentas de Avaliação

* **Auditoria de código + Validador Caixa-Preta (`experiments/validate_solution.py`):** Relê o `.vrp` bruto de forma independente, valida todas as restrições (frota, capacidade, unicidade, cobertura), recalcula `EUC_2D` diretamente das coordenadas originais e exporta `.sol` + mapa 300 DPI. Zero divergências e zero soluções abaixo dos BKS provados nas 265 rodadas.
* **Storyboard do Pipeline (`experiments/visualize_pipeline.py`):** Gera figuras didáticas `story_pipeline_<inst>.png` (2×2: M1 $\to$ M2 $\to$ M5 $\to$ Final) e `story_combination_<inst>.png` (1×4: Pai 1 + Pai 2 $\to$ Filho Bruto $\to$ Pós-VND).
* **Avaliação de Convergência e TTT-Plot (`experiments/plot_evaluation.py`):** Implementado para gerar na mesma instância média (padrão recomendado: `B-n57-k7`, $N=57$, $K=7$, BKS=1153) o gráfico de evolução por iteração com linha do ótimo e o TTT-plot empírico + exponencial deslocada (**Aiex, Resende & Ribeiro, 2007**).

---

## 5. Ponto de Parada e Próximos Passos (Entrega Final)

1. **[EM ANDAMENTO] Gerar e revisar as figuras de avaliação final em `outputs/`:**
* Executar `python -m experiments.plot_evaluation` (instância média `B-n57-k7`, definindo `NUM_WORKERS = 1` ou `5` conforme preferência de medição *single-thread* no TTT-plot) e conferir a aderência da curva empírica à exponencial deslocada.
* Executar `python -m experiments.visualize_pipeline` (ex.: `A-n32-k5`) e `python -m experiments.validate_solution` para gerar os mapas finais em 300 DPI.


2. **Higiene final do código (opcional, baixo risco):**
* Remover o comentário obsoleto `# NÃO VALIDEI ESSES VALORES AINDA` em `src/cvrp/models.py` e, opcionalmente, fazer `Solution.is_feasible()` recalcular a soma das demandas diretamente de `instance.demand_list` para independência total de `route.load`.
* Garantir que `calibration_results.csv` esteja centralizado em `outputs/` junto aos demais artefatos.


3. **Redação do Relatório Técnico e Slides (LaTeX / Apresentação):**
* Documentar os 5 métodos do Scatter Search + Rebuild com referências (**Laguna & Martí, 2003**; **Hansen & Mladenović, 2001**; **Shaw, 1998**; **Ropke & Pisinger, 2006**; **Aiex et al., 2007**).
* Incluir tabela completa de calibração (`T_CVRP`), tabela consolidada das 53 instâncias (`Best`, `Avg`, `Worst`, `Std`, `Gap`, `BKS#`, `Tempo`), definição explícita de iteração vs. rebuild, ambiente computacional (`workers=5`) e os gráficos gerados (pipeline, convergência e TTT-plot).



```

Todas as métricas, nomes de arquivos, módulos e critérios de parada estão alinhados com o estado atual do repositório e com os resultados das rodadas de VND, calibração e benchmark nas 53 instâncias.

```