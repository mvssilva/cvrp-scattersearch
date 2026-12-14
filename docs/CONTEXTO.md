# Documentação Técnica e Contexto — Scatter Search para CVRP (Versão 2)

Referência técnica completa da implementação atual da **Versão 2** do **Scatter Search** aplicado ao **CVRP** (*Capacitated Vehicle Routing Problem*), estruturada para conferência direta no código-fonte e apoio à apresentação oral.

---

## 1. Visão Geral do Fluxo Completo (V2)

### 1.1. Passo a Passo Cronológico
1. **Leitura e pré-computação da instância (`src/cvrp/instance_reader.py :: read_vrp_instance`):**
   - Lê cabeçalho (`NAME`, `DIMENSION`, `CAPACITY`, `EDGE_WEIGHT_TYPE`, `VEHICLES`) e seções (`NODE_COORD_SECTION`, `DEMAND_SECTION`, `DEPOT_SECTION`) do arquivo `.vrp`. Se `VEHICLES` não estiver explícito, extrai $K$ por regex `-k(\d+)` no nome do arquivo (fallback seguro: `dimension - 1`).
   - Reordena os nós para que o depósito seja sempre o índice interno `0` (`demand = 0`) e os clientes ocupem os índices `1..N-1`.
   - Calcula a matriz de distâncias euclidianas de forma vetorizada com NumPy aplicando a convenção oficial TSPLIB/CVRPLIB para `EUC_2D`: $d_{ij} = \lfloor \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0{,}5 \rfloor$ (`int32`).
   - Pré-computa `nearest_neighbors` (lista de todos os clientes `1..N-1` ordenados por distância crescente para cada vértice) e gera espelhos em listas puras Python (`dist_list`, `demand_list`) para consultas $O(1)$ rápidas nos loops escalares.
2. **Inicialização do otimizador (`src/scatter_search/scatter_search.py :: run_scatter_search`):**
   - Inicia cronômetro (`time.perf_counter()`) e gerador pseudoaleatório isolado `rng = random.Random(config.seed)`.
3. **Fase Inicial — Passo 1 + Passo 2 + Passo 3:**
   - **Geração Diversificada (`diversification.py :: generate_diverse_population`):** constrói a população bruta `raw_pop` via varredura polar bidirecional determinística.
   - **Método de Melhoramento (`improvement.py :: improve_solution`):** aplica Reparo + VND em cada solução de `raw_pop`, retendo apenas as viáveis em `feasible_pop`. Se `feasible_pop` resultar vazia, retorna `ScatterSearchResult(best_solution=None, best_cost=-1)`.
   - **Conjunto de Referência (`refset.py :: RefSet.build`):** deduplica `feasible_pop`, seleciona $b_1$ melhores por custo e $b_2 = b - b_1$ mais diversas via Max-Min, e ordena o `RefSet` por custo crescente (`RefSet[0]` é a melhor). As soluções excedentes de $P$ são descartadas (o retorno `leftover_pool` de `RefSet.build` não é capturado em `scatter_search.py`).
   - Inicializa `init_best_cost`, `best_global_cost`, `edge_freq` (`Counter`), `historical_sigs` (`set`), chama `record_refset_memory()` e instancia `SubsetGenerator`.
4. **Loop Principal (`while` em `scatter_search.py :: run_scatter_search`):**
   - **Geração de Subconjuntos (`subset_generation.py :: SubsetGenerator.generate`):** gera todos os pares inéditos do `RefSet` atual na ordem `QQ` $\to$ `QD` $\to$ `DD`.
   - **Ramo A — Há pares inéditos (`pairs` não vazio = 1 iteração):**
     1. Incrementa `iterations += 1`.
     2. Para cada par, chama o **Método de Combinação (`combination.py :: combine_pair`)** gerando até 2 filhos inéditos; cada filho passa pelo **Método de Melhoramento (`improvement.py :: improve_solution`)** e, se viável, entra no lote `candidates`.
     3. **Atualização estática do `RefSet`:** ordena `candidates` por custo crescente e tenta inserir cada um via `refset.py :: RefSet.try_add`. Se ao menos 1 entrou (`accepted_iter > 0`), atualiza a memória de longo prazo (`record_refset_memory()`).
     4. **Atualização de `no_improve_iterations`:** compara `refset.best.solution.total_cost` com `best_global_cost`. Se houve melhora global estrita, atualiza `best_global_cost` e **zera** `no_improve_iterations = 0`; caso contrário, incrementa `no_improve_iterations += 1`. Registra o ponto em `history`.
     5. Checa critérios de parada de iteração (`max_iterations` e `max_no_improve_iterations`).
   - **Ramo B — Não há pares inéditos (`if not pairs:` = Reconstrução do RefSet):**
     1. Atualiza `no_improve_rebuilds` (se `rebuilds_done > 0`) e checa limites de rebuild (`max_rebuilds <= 0`, `max_no_improve_rebuilds`, `max_rebuilds`).
     2. Registra memória atual (`record_refset_memory()`), gera até $2b$ candidatas sobre as $b_1$ elites via `diversification.py :: generate_rebuild_pool` (destruição alternada Frequência/Radial + Regret-2 Penalizado), melhora cada candidata via `improvement.py :: improve_solution` e chama `refset.py :: RefSet.rebuild` bloqueando `historical_sigs`.
     3. Se `added == 0`, encerra a busca com `stop_reason = "converged"`.
     4. Se a nova `refset.best` melhorar `best_global_cost`, atualiza `best_global_cost` e **zera** `no_improve_iterations = 0`.
     5. Chama `record_refset_memory()`, incrementa `rebuilds_done += 1` e executa `continue` (**não** incrementa `iterations` nem `no_improve_iterations`).
5. **Retorno:** devolve cópia da melhor solução (`refset.best.solution.copy()`) e métricas completas em `ScatterSearchResult`.

### 1.2. Critérios de Parada e Regra de `no_improve_iterations`
Todos os critérios configuráveis em `scatter_search.py :: ScatterSearchConfig`:

| `stop_reason` | Condição exata no código (`scatter_search.py :: run_scatter_search`) | Configuração oficial (`experiments/benchmark.py :: BASE_CONFIG`) |
|---|---|---|
| `max_iterations` | `iterations >= config.max_iterations` | **Ativo (`200`)** |
| `stagnation_iter` | `no_improve_iterations >= config.max_no_improve_iterations` | **Ativo (`50`)** — 100% das 265 rodadas encerraram por este critério |
| `converged` | `not pairs` com `max_rebuilds <= 0` (V1) **ou** `refset.rebuild(...)` retorna `added == 0` | **Ativo** (fallback de esgotamento) |
| `stagnation` | `no_improve_rebuilds >= config.max_no_improve_rebuilds` | Desativado (`None`; usado na calibração = `12`) |
| `max_rebuilds` | `rebuilds_done >= config.max_rebuilds` | Desativado (`None`; usado na calibração = `36`) |
| `time_limit` | `(perf_counter() - t_start) >= config.time_limit` | Desativado (`None`; calibração e TTT-plot = `180s`) |
| `target_reached` | `cost <= config.target_cost` | Desativado (`None`; exclusivo para TTT-plot) |

- **Regra exata de `no_improve_iterations`:** só é zerado quando a **melhor solução global** (`refset.best.solution.total_cost`, ou seja, `RefSet[0]`) cai estritamente abaixo de `best_global_cost`. A entrada de novos filhos em posições intermediárias do `RefSet` (`RefSet[1..b-1]`) **não** zera esse contador.

### 1.3. Mapa de Determinismo vs. Aleatoriedade
- **100% Determinísticos:** leitura da instância, **Geração Diversificada** (Passo 1), **Método de Melhoramento** (Reparo e VND *First-Improvement* em ordem fixa, Passo 2), **Conjunto de Referência** (`build`, `try_add`, `rebuild`, Passo 3), **Geração de Subconjuntos** (Passo 4) e **Método de Combinação** (Herança Alternada + Regret-2, Passo 5). Sem reconstrução (`max_rebuilds=0`, V1), o algoritmo inteiro é determinístico.
- **Únicos pontos com sorteio (`rng = random.Random(config.seed)`):** exclusivamente dentro da **Reconstrução do RefSet** (`diversification.py :: generate_rebuild_pool`):
  1. `diversification.py :: _select_customers_frequency`: sorteio ponderado por roleta (`rng.random()`) dos clientes a remover.
  2. `diversification.py :: _select_customers_radial`: sorteio uniforme do cliente semente (`rng.randint(1, num_customers)`) e filtro probabilístico de 80% (`rng.random() < 0.8`) sobre os vizinhos mais próximos.

---

## 2. Representação da Solução e Controle de Duplicadas (`frozenset`)

### 2.1. Estrutura de Dados (`src/cvrp/models.py`)
- **`CVRPInstance` (`@dataclass(frozen=True)`):** armazena `coords`, `demands`, `dist_matrix`, `nearest_neighbors`, além de `dist_list` e `demand_list` (listas nativas Python) e `depot = 0`.
- **`Route` (`__slots__ = ("customers", "load", "cost")`):** guarda apenas a lista de clientes visitados `[c1, c2, ..., ck]`; o depósito `0` é implícito no início e no fim. `Route.recalculate` calcula `load` e `cost` em $O(k)$.
- **`Solution` (`__slots__ = ("routes", "total_cost", "_arcs_cache")`):** lista de objetos `Route`, `total_cost` agregado e cache preguiçoso `_arcs_cache` invalidado via `Solution.invalidate_cache()` sempre que um operador altera as rotas.
  - `Solution.evaluate`: recalcula todas as rotas e atualiza `total_cost`.
  - `Solution.is_feasible`: valida `len(routes) <= K`, `route.load <= Q` em cada rota, ausência do depósito dentro de `customers`, ausência de clientes duplicados e cobertura exata de todos os `num_customers` clientes.

### 2.2. Assinatura Canônica com `frozenset` de Arestas Não Direcionadas
- Implementada em `refset.py :: solution_edges` (e de forma equivalente em `diversification.py :: generate_diverse_population` e `generate_rebuild_pool`):
  ```python
  frozenset((min(u, v), max(u, v)) for u, v in sol.get_arcs())
  ```
- Como `Solution.get_arcs` (`models.py`) extrai os arcos direcionados `(u, v)` de cada rota (incluindo saída e retorno ao depósito `0`), ordenar cada par como `(min(u, v), max(u, v))` converte arcos direcionados em **arestas não direcionadas**, e o `frozenset` é imutável, sem ordem interna e *hashable* — permitindo busca de pertinência (`sig in conjunto`) em $O(1)$ médio.
- **Miniexemplo (invariância à inversão e à ordem das rotas):**
  - Solução A: `R1 = [2, 5, 8]`, `R2 = [4, 7]` $\to$ arcos `{(0,2), (2,5), (5,8), (8,0), (0,4), (4,7), (7,0)}` $\to$ `frozenset({(0,2), (2,5), (5,8), (0,8), (0,4), (4,7), (0,7)})`.
  - Solução B (rotas em ordem trocada e `R1` invertida): `R1 = [4, 7]`, `R2 = [8, 5, 2]` $\to$ arcos `{(0,4), (4,7), (7,0), (0,8), (8,5), (5,2), (2,0)}` $\to$ exatamente o **mesmo** `frozenset({(0,2), (2,5), (5,8), (0,8), (0,4), (4,7), (0,7)})` e o **mesmo hash**.
- *(Nota: `models.py :: Solution.distance_to` ainda opera sobre arcos direcionados, mas não é utilizado pelo Scatter Search; todo o `RefSet` usa `refset.py :: edge_distance` sobre `EdgeSet` não direcionado.)*

### 2.3. Mapa Completo de Verificação de Duplicadas

| Local no Código | Estrutura Consultada | O que acontece em caso de duplicata/colisão |
|---|---|---|
| **População inicial $P$** (`diversification.py :: generate_diverse_population`) | `seen_signatures: set[frozenset]` | Solução descartada imediatamente antes de entrar em `population` (filtra inclusive rotas espelhadas entre sentidos horário e anti-horário). |
| **Pós-VND na construção do `RefSet`** (`refset.py :: RefSet._deduplicate` via `RefSet.build`) | `unique_map: Dict[EdgeSet, Solution]` | Soluções diferentes de $P$ que convergiram para o mesmo ótimo local no VND são colapsadas em uma única entrada (mantendo a de menor custo). |
| **Filhos da Combinação** (`combination.py :: combine_pair`) | `seen_sigs = {parent_a.edges, parent_b.edges}` | Descarta qualquer filho idêntico a `parent_a`, a `parent_b` ou ao 1º filho **antes** de acionar o Método de Melhoramento (evita custo de VND inútil). |
| **Atualização estática do `RefSet`** (`refset.py :: RefSet.try_add`) | `self._signatures: Set[EdgeSet]` (apenas `RefSet` atual) | Retorna `False` e descarta o candidato. *(Não consulta `historical_sigs`.)* |
| **Pares já combinados** (`subset_generation.py :: SubsetGenerator.generate`) | `self._combined_pairs: Set[Tuple[int, int]]` (chaves `(min_id, max_id)`) | Pula o par para nunca recombinar as mesmas duas entradas, mesmo após reconstruções do `RefSet`. |
| **Lote da Reconstrução (pré-VND)** (`diversification.py :: generate_rebuild_pool`) | `seen_sigs: Set[frozenset]` (escopo do lote atual) | Descarta candidatas idênticas geradas dentro do mesmo lote de $2b$ perturbações antes de enviar ao VND. |
| **Inserção na Reconstrução (pós-VND)** (`refset.py :: RefSet.rebuild`) | `blocked = self._signatures \| historical_sigs` + `_deduplicate(pool)` | Deduplica o pool pós-VND e bloqueia qualquer solução cuja assinatura já tenha passado pelo `RefSet` em algum momento da execução. |

---

## 3. Passo 1 — Geração Diversificada (Varredura Polar Bidirecional)

Implementada em `src/scatter_search/diversification.py`:

1. **Ordenação Polar (`diversification.py :: get_polar_angles`):**
   - Para cada cliente $c \in \{1, \dots, N-1\}$, calcula $\theta_c = \text{degrees}(\text{atan2}(y_c - y_0, x_c - x_0)) \bmod 360^\circ$ e ordena crescentemente (sentido anti-horário, de $0^\circ$ a $360^\circ$).
2. **Papel do parâmetro $\rho$ (`diversification.py :: get_start_indices`):**
   - Calcula `num_cuts = min(num_customers, max(1, int(num_customers * proportion)))`.
   - Gera os índices iniciais uniformemente espaçados no anel polar: `[int(i * num_customers / num_cuts) for i in range(num_cuts)]`.
   - Na configuração oficial ($\rho = 1{,}00$), **todos** os clientes servem como ponto de corte.
3. **Varredura Bidirecional (`diversification.py :: generate_diverse_population`):**
   - Para cada índice inicial `idx`, constrói duas ordens circulares completas de $360^\circ$:
     - **Anti-horário:** `ordered_customers[idx:] + ordered_customers[:idx]`
     - **Horário** (`bidirectional=True`): `ordered_customers[idx::-1] + ordered_customers[:idx:-1]`
   - Dobra a diversidade estrutural (novas fronteiras entre setores) com custo computacional mínimo, filtrando eventuais espelhamentos idênticos via `seen_signatures`.
4. **Alocação de Clientes em Rotas (`diversification.py :: build_solution_from_order`):**
   Para cada cliente `cust` de demanda `q` na ordem gerada, aplica 4 regras em cascata:
   1. **Mantém na rota atual:** se `routes` não está vazia, `len(routes) <= K` e `routes[-1].load + q <= Q`, insere no fim de `routes[-1]`.
   2. **Abre novo veículo real:** caso contrário, se `len(routes) < K`, abre nova `Route([cust], load=q)`.
   3. **Reaproveita folga em rotas reais anteriores:** já com os $K$ veículos abertos, busca `real_feasible = [r for r in routes[:K] if r.load + q <= Q]`; se existir, escolhe a rota cujo **último cliente** está mais próximo de `cust` (`min` de `dist[r.customers[-1]][cust]`).
   4. **Abre/usa veículo extra provisório:** se não couber em nenhum dos $K$ veículos reais, tenta encaixar em algum veículo extra já aberto (`routes[K:]`) com folga `load + q <= Q` (também pelo último cliente mais próximo); se não couber em nenhum, cria uma nova rota extra `Route([cust], load=q)`.
   - **Garantia importante:** toda rota criada já nasce respeitando $Q$; a inviabilidade eventual é **exclusivamente de frota** (`len(routes) > K`), delegada ao Passo 2.

---

## 4. Passo 2 — Método de Melhoramento (Reparo + VND)

Orquestrado por `src/scatter_search/improvement.py :: improve_solution`: executa `repair_solution` $\to$ checa `sol.is_feasible(instance)` $\to$ `sol.evaluate(instance)` $\to$ `vnd_local_search`. Retorna uma nova `Solution` sem alterar a original.

### 4.1. Mapa Completo de Chamadas do Reparo
`improvement.py :: repair_solution` é chamado automaticamente dentro de `improvement.py :: improve_solution` nos **3 pontos** onde novas soluções nascem em `scatter_search.py :: run_scatter_search`:
1. **Fase Inicial:** cada solução da população bruta da **Geração Diversificada** (L91).
2. **Loop Principal:** cada filho único produzido pelo **Método de Combinação** (L246).
3. **Reconstrução do RefSet:** cada candidata gerada por `generate_rebuild_pool` (L196).

*(Se a solução já chega com `len(routes) <= K`, `repair_solution` retorna imediatamente uma cópia sem executar nenhum nível.)*

### 4.2. Passo a Passo dos 3 Níveis do Reparo (`improvement.py :: repair_solution`)
Enquanto `len(sol.routes) > K`:
- **Escolha da rota:** remove de `sol.routes` a rota **mais leve** (`min` por `route.load`) como rota `extra`.
- **Escolha do cliente:** enquanto `extra.customers` não esvaziar, seleciona sempre o cliente **mais pesado** (`max` por `demand_list[c]`) e tenta, em ordem:
  1. **Nível 1 — Inserção Direta (`improvement.py :: _try_direct_insert`):** testa todas as rotas restantes com `r.load + q_c <= Q` usando `improvement.py :: best_insertion` (testa as `len(r) + 1` posições e retorna o menor aumento de distância $\Delta$) e insere `cust` na melhor posição da melhor rota.
  2. **Nível 2 — Abrir Espaço 1-0 (`improvement.py :: _try_make_room_relocate`):** para cada rota `r1`, calcula a folga necessária `needed = (r1.load + q_c) - Q`. Busca um cliente `a` em `r1` com `q_a >= needed` que caiba em alguma outra rota `r2` (`r2.load + q_a <= Q`). Na primeira combinação viável encontrada, move `a` para a melhor posição em `r2` e insere `cust` na melhor posição em `r1` *(prioridade é viabilidade de capacidade, mesmo que o custo aumente)*.
  3. **Nível 3 — Alívio na Rota Extra (`improvement.py :: _try_lighten_extra`):** busca em todas as rotas o cliente `a` **estritamente mais leve possível** (`min q_a`) tal que `q_a < q_c` e `r1.load - q_a + q_c <= Q`. Move `cust` para a melhor posição em `r1` e coloca `a` no lugar de `cust` na rota `extra`. Isso reduz estritamente `extra.load` (impedindo ciclos infinitos) e repete o `while extra.customers`.
- **Falha e Descarte:** se os 3 níveis retornarem `False` para `cust`, o loop interno interrompe (`break`), a rota `extra` (com os clientes que ainda restam) é devolvida a `sol.routes` para não perder clientes, e o loop externo encerra. Como a solução continua com `len(routes) > K`:
  - `improve_solution` detecta `not sol.is_feasible(instance)` e **não desperdiça busca local (VND)**;
  - `run_scatter_search` verifica `if improved.is_feasible(instance)` e **descarta definitivamente** a solução.

### 4.3. Busca Local VND (`improvement.py :: vnd_local_search`)
Antes de iniciar o VND, `improve_solution` executa `sol.evaluate(instance)` para assegurar consistência exata dos custos antes das atualizações incrementais $O(1)$. O VND explora 3 vizinhanças determinísticas em ordem crescente de custo computacional, todas em regime ***First-Improvement*** (aplica imediatamente o primeiro movimento com $\Delta < 0$ e reinicia a varredura interna `while True` até esgotar melhorias naquela vizinhança):

1. **$N_1$ — `2-opt` Intra-rota (`improvement.py :: _two_opt_in_place` $\to$ `two_opt_route`):**
   - Percorre todas as rotas da solução; em cada rota com $n \ge 2$ clientes, testa pares $(i, j)$ com $0 \le i < j < n$.
   - Sejam $u$ o predecessor de $c_i$ (ou depósito `0` se $i=0$), $a = c_i$, $b = c_j$ e $v$ o sucessor de $c_j$ (ou `0` se $j = n-1$).
   - **Arestas removidas:** $(u, a)$ e $(b, v)$ $\to$ **Arestas inseridas:** $(u, b)$ e $(a, v)$.
   - **Avaliação $O(1)$:** $\Delta = (d_{u,b} + d_{a,v}) - (d_{u,a} + d_{b,v})$.
   - Se $\Delta < 0$, inverte `c_list[i : j+1]` *in-place* (`reversed`), atualiza `route.cost += delta` e recomeça a varredura na rota. **Não altera a carga** (dispensa checagem de $Q$).
2. **$N_2$ — `Relocate 1-0` Inter-rotas (`improvement.py :: relocate_inter_route`):**
   - Para cada cliente $c$ na posição $i$ da rota $r_1$ (entre $u_1$ e $v_1$), calcula o ganho de remoção $\Delta_{\text{rem}} = d_{u_1,v_1} - (d_{u_1,c} + d_{c,v_1})$.
   - Testa toda outra rota $r_2 \neq r_1$ **pulando imediatamente se `r2.load + q_c > Q`**. Em cada posição $j \in \{0, \dots, n_2\}$ (entre $u_2$ e $v_2$), calcula $\Delta_{\text{ins}} = (d_{u_2,c} + d_{c,v_2}) - d_{u_2,v_2}$ e $\Delta = \Delta_{\text{rem}} + \Delta_{\text{ins}}$ em $O(1)$.
   - Se $\Delta < 0$, faz `pop(i)` em $r_1$, `insert(j, c)` em $r_2$, atualiza `load`, `cost`, `total_cost`, invalida cache, **elimina $r_1$ caso fique vazia** (`if not c_list1: sol.routes.pop(idx1)`) e reinicia a varredura.
3. **$N_3$ — `Swap 1-1` Inter-rotas (`improvement.py :: swap_inter_route`):**
   - Percorre pares não repetidos de rotas (`idx1 < idx2`) e todos os pares de clientes $(c_1 \in r_1, c_2 \in r_2)$.
   - **Validação de capacidade $Q$ nos dois veículos:** pula se `r1.load - q1 + q2 > Q` ou `r2.load - q2 + q1 > Q`.
   - **Avaliação $O(1)$:** troca direta nas posições atuais (sem buscar nova posição):
     $$\Delta_1 = (d_{u_1,c_2} + d_{c_2,v_1}) - (d_{u_1,c_1} + d_{c_1,v_1}), \quad \Delta_2 = (d_{u_2,c_1} + d_{c_1,v_2}) - (d_{u_2,c_2} + d_{c_2,v_2}), \quad \Delta = \Delta_1 + \Delta_2$$
   - Se $\Delta < 0$, efetua a troca direta (`c_list1[i] = c2`, `c_list2[j] = c1`), atualiza cargas, custos e reinicia a varredura.

- **Regra de retorno do VND:** `if operator(sol, instance): k = 0 else: k += 1`. Sempre que qualquer vizinhança retorna `True`, o índice volta para `k = 0` (`2-opt`). *(Nuance de implementação: quando o próprio `2-opt` em `k = 0` retorna `True`, `k = 0` faz o `_two_opt_in_place` ser chamado mais uma vez imediatamente, retornando `False` e avançando para `Relocate`.)* O VND termina somente quando $N_1$, $N_2$ e $N_3$ falham consecutivamente (**ótimo local conjunto**).

---

## 5. Passo 3 — Conjunto de Referência (`RefSet`) e Métrica de Diversidade

Implementado em `src/scatter_search/refset.py`:

### 5.1. Construção Inicial (`refset.py :: RefSet.build`)
- Com $b = 16$ e `b1_ratio = 0.3`: $b_1 = \max(1, \min(b-1, \text{round}(b \cdot 0{,}3))) = 5$ e $b_2 = b - b_1 = 11$.
- Possui proteção automática para instâncias pequenas: `eff_b = min(self.b, len(unique_items))`.
- Após `_deduplicate(population)` (ordenado por custo crescente):
  1. As `eff_b1` melhores soluções entram em `RefSet` (`tier="quality"`).
  2. As `eff_b2` vagas restantes são preenchidas por `_fill_diverse_max_min` (`tier="diversity"`).
  3. Ao final, `self.entries` é ordenado por `total_cost` crescente (`entries[0]` = melhor, `entries[-1]` = pior $x^b$). Cada entrada recebe um `entry_id` inteiro monotônico (`_allocate_id`).

### 5.2. Métrica de Diversidade e Critério Max-Min (`refset.py :: edge_distance` e `_fill_diverse_max_min`)
- **Distância entre duas soluções:** diferença simétrica entre seus conjuntos de arestas não direcionadas:
  $$d(A, B) = |E_A \triangle E_B| = \texttt{len(edges\_a \^{} edges\_b)}$$
- **Critério Max-Min iterativo:**
  1. Para cada candidata $x$ fora do `RefSet`, calcula-se inicialmente sua menor distância até qualquer solução já presente: $d_{\min}(x) = \min_{y \in \text{RefSet}} d(x, y)$.
  2. A cada vaga de $b_2$, seleciona-se a candidata que **maximiza** `(min_dists[idx], -cost)` — isto é, a mais distante do elemento mais parecido do `RefSet`, desempatando pelo **menor custo**.
  3. Após inserir a escolhida, atualiza-se incrementalmente `min_dists[idx] = min(min_dists[idx], d(x, escolhida))` para as candidatas restantes, impedindo escolher duas soluções diversas muito parecidas entre si.

### 5.3. Atualização Estática (`scatter_search.py` L266–274 + `refset.py :: RefSet.try_add`)
- Durante a iteração, o `RefSet` permanece congelado enquanto todos os pares são combinados e melhorados.
- Ao fim do ciclo, `candidates` é ordenado por `total_cost` crescente e cada solução passa por `refset.try_add(cand_sol)`:
  1. Se `edges in self._signatures` $\to$ rejeita (`False`).
  2. Se `len(self.entries) < self.b` (caso o `RefSet` esteja incompleto) $\to$ insere diretamente com novo `entry_id` e reordena.
  3. Se `cand.total_cost < self.entries[-1].solution.total_cost` (estritamente melhor que o pior elemento $x^b$) $\to$ remove `entries.pop()`, remove sua assinatura de `_signatures`, insere a candidata (`tier="offspring"`, novo `entry_id`) e reordena por custo crescente.

### 5.4. Mapa de Frequência de Arestas (`edge_freq`) e Histórico (`historical_sigs`)
- Mantidos em `scatter_search.py :: run_scatter_search` via função interna `record_refset_memory()`, que percorre todas as `refset.entries`, adiciona `entry.edges` em `historical_sigs` e soma `+1` em `edge_freq` para cada aresta de cada solução atualmente no `RefSet`.
- **Chamado em 4 momentos exatos:**
  1. Logo após `refset.build(feasible_pop)` (L131).
  2. No início de cada reconstrução, antes de chamar `generate_rebuild_pool` (L178).
  3. Ao fim de cada reconstrução bem-sucedida (`added > 0`), após `refset.rebuild` (L221).
  4. Ao fim de cada iteração normal **somente se `accepted_iter > 0`** (L273–274).
- **Uso posterior:** `edge_freq` guia a **Destruição por Frequência** e o **Regret-2 Penalizado** na Reconstrução do RefSet; `historical_sigs` é passado como `exclude_signatures` em `refset.rebuild`.

---

## 6. Passo 4 — Geração de Subconjuntos (Pares QQ, QD, DD)

Implementado em `src/scatter_search/subset_generation.py :: SubsetGenerator`:

- **Tipo de subconjunto:** apenas pares (Tipo 1), sem triplas ou grupos maiores.
- **Partição posicional dinâmica:** como `refset.entries` está ordenado por custo crescente, define `split = max(1, min(n - 1, round(n * refset.b1_ratio)))` e percorre todos os pares `(i, j)` com `0 <= i < j < n` (garantindo `parent_a.total_cost <= parent_b.total_cost`):
  - `i < split` e `j < split` $\to$ **`QQ`** (intensificação: Qualidade $\times$ Qualidade);
  - `i < split` e `j >= split` $\to$ **`QD`** (equilíbrio: Qualidade $\times$ Diversidade);
  - `i >= split` e `j >= split` $\to$ **`DD`** (exploração: Diversidade $\times$ Diversidade).
- Os três baldes são concatenados na ordem de `group_priority = ("QQ", "QD", "DD")`.
- **Memória de pares combinados:** armazena `pair_key = (min(id_a, id_b), max(id_a, id_b))` no conjunto `self._combined_pairs`. Qualquer par cuja chave já esteja em `_combined_pairs` é ignorado; todo par novo gerado é imediatamente adicionado a `_combined_pairs`.

### Contagem Real de Pares (para $b = 16$, $b_1 = 5$, $b_2 = 11$)
- **1ª iteração (todos os pares são inéditos):**
  - `QQ`: $\binom{5}{2} = \mathbf{10}$ pares
  - `QD`: $5 \times 11 = \mathbf{55}$ pares
  - `DD`: $\binom{11}{2} = \mathbf{55}$ pares
  - **Total:** $\binom{16}{2} = \mathbf{120}$ pares (gerando até $240$ filhos na combinação simétrica).
- **Iterações seguintes após atualização parcial de $m$ entradas novas:**
  $$\text{Pares inéditos} = m(b - m) + \binom{m}{2}$$
  - $m = 1$ entrada nova $\implies 1 \times 15 + 0 = \mathbf{15}$ pares (até 30 filhos).
  - $m = 2$ entradas novas $\implies 2 \times 14 + 1 = \mathbf{29}$ pares (até 58 filhos).
  - $m = 0$ entradas novas $\implies \mathbf{0}$ pares $\to$ dispara a **Reconstrução do RefSet** na volta seguinte.
- **Logo após uma reconstrução completa de $b_2$** (mantém $b_1 = 5$ já combinadas entre si e entram $m = 11$ novas entradas com novos `entry_id`):
  - `QQ`: **0** pares | `QD`: $5 \times 11 = \mathbf{55}$ pares | `DD`: $\binom{11}{2} = \mathbf{55}$ pares $\implies$ **110 pares inéditos** (até 220 filhos).

---

## 7. Passo 5 — Método de Combinação (Herança Alternada + Regret-2)

Implementado em `src/scatter_search/combination.py`:

- **Chamada e simetria (`combination.py :: combine_pair`):** invocado no loop principal para cada par retornado pelo `SubsetGenerator`. Com `symmetric=True`, executa `combine_solutions(sol_a, sol_b)` (ancorado em $A$) e `combine_solutions(sol_b, sol_a)` (ancorado em $B$), gerando **até 2 filhos complementares**. Antes de retornar, compara a assinatura `solution_edges(child)` com `{parent_a.edges, parent_b.edges}` e com o 1º filho, descartando duplicatas antes do VND.

### 7.1. Herança Alternada de Rotas (`combination.py :: _inherit_routes` e `_select_next_route`)
1. Alterna turnos entre os dois pais (`turn = 0` $\to$ `1` $\to$ `0` $\dots$) até formar $K$ rotas parciais. Se o pai da vez não possuir mais nenhuma rota com clientes ainda não cobertos, tenta o outro pai; se ambos se esgotarem, encerra o laço.
2. Em cada turno, `_select_next_route` avalia todas as rotas ainda não utilizadas do pai ativo que tenham pelo menos 1 cliente fora de `covered` e escolhe a que **minimiza** a chave lexicográfica:
   $$\text{key} = \left(\text{overlap\_ratio},\ \text{efficiency},\ -|\text{uncovered}|\right)$$
   - `overlap_ratio` $= 1 - \frac{|\text{uncovered}|}{|\text{route.customers}|}$ (prioriza blocos limpos com menor sobreposição de clientes já herdados);
   - `efficiency` $= \frac{\text{route.cost}}{|\text{route.customers}|}$ (`_route_efficiency`: custo médio por cliente da rota original do pai, favorecendo rotas compactas);
   - `-len(uncovered)` (desempata preferindo herdar mais clientes inéditos).
3. Remove os clientes já em `covered`, cria a nova `Route(customers=uncovered)`, recalcula carga/custo e adiciona os clientes a `covered`.
4. Ao final, identifica os **órfãos**: todos os clientes em `1..N-1` que não estão em `covered`.

### 7.2. Raio-X Completo do Regret-2 (`combination.py :: _reinsert_regret2`)
- **Onde é chamado:** na combinação, atua **somente sobre os clientes órfãos** de cada filho. *(Na reconstrução do RefSet existe uma variante própria, `diversification.py :: _reconstruct_regret2_penalized`, que incorpora penalidade de frequência de arestas.)*
- **Passo a passo interno:**
  1. Mantém `remaining = list(orphans)` e `unplaceable = []`.
  2. Em cada passo do `while remaining`, para **cada** cliente `cust` ainda em `remaining`:
     - Testa todas as rotas existentes em `routes` com folga `route.load + q_c <= Q`, chamando `improvement.py :: best_insertion(route, cust, instance)` (varre todas as `len(c_list) + 1` posições e obtém o menor aumento de distância $\Delta$ e a melhor posição).
     - Se `len(routes) < K`, inclui também a opção de abrir uma nova rota real (`new_route_delta = dist[0][cust] + dist[cust][0]`, `route_idx = None`).
     - Se `options` estiver vazia, transfere `cust` para `unplaceable` e segue.
     - Ordena `options` por $\Delta$ crescente (`options[0]` = melhor rota $\Delta_1$; `options[1]` = 2ª melhor rota $\Delta_2$).
  3. **Cálculo da prioridade (maximizada via `priority > best_pick[0]`):**
     - **Caso especial — cliente crítico (`len(options) == 1`):** só cabe em uma única rota. Recebe prioridade máxima `(1, q_c, -delta_1)` (flag `1 > 0` supera qualquer cliente com 2+ opções; desempata por **maior demanda `q_c`** e depois **menor custo `-delta_1`**). Crucial em instâncias com ocupação $> 98\%$.
     - **Caso geral (`len(options) >= 2`):** calcula `regret = delta_2 - delta_1` e usa a tupla `(0, regret, -delta_1)`. Quem teria o maior prejuízo ao perder sua melhor rota entra primeiro; em caso de **empate no regret**, entra quem tiver o **menor $\Delta_1$**.
  4. Insere o cliente vencedor na rota/posição escolhida, atualiza `load` e `cost` da rota e remove-o de `remaining`.
  5. **Recálculo dinâmico:** na iteração seguinte do `while remaining`, todas as folgas de capacidade, melhores posições e regrets são **recalculados do zero** para os órfãos restantes (pois a inserção acabou de reduzir a folga da rota escolhida e alterar seus arcos).
- **Quando o Regret-2 não dá certo (clientes `unplaceable`):**
  - Se algum órfão não couber em nenhuma das $K$ rotas reais, `combination.py :: _pack_overflow_routes` ordena `unplaceable` por **demanda decrescente** (*First-Fit Decreasing*) e empacota cada um em rotas extras provisórias ($\le Q$, usando `best_insertion` nas extras já abertas ou abrindo nova rota extra).
  - O filho completo (com $> K$ rotas) segue então para `improve_solution` $\to$ `repair_solution` tenta eliminar as rotas extras; se falhar, o filho é descartado.

---

## 8. Passo 6 — Reconstrução do RefSet (Versão 2)

Implementada em `scatter_search.py :: run_scatter_search` (L157–223), `diversification.py :: generate_rebuild_pool` e `refset.py :: RefSet.rebuild`:

### 8.1. Condição de Disparo e Preservação
- **Gatilho exato:** `if not pairs:` logo após `subset_gen.generate(refset)`. Quando uma iteração normal termina com `accepted_iter == 0`, nenhum novo `entry_id` entra no `RefSet`; na volta seguinte do `while`, todos os pares possíveis já constam em `_combined_pairs`, `generate` retorna `[]` e a reconstrução é acionada.
- **Preservação vs. Descarte:** preserva as **$b_1$ melhores soluções** (`refset.entries[:refset.b1]`, elite de qualidade) e descarta as $b_2$ restantes.

### 8.2. Montagem do Lote de $2b$ Candidatas (`diversification.py :: generate_rebuild_pool`)
- Gera `pool_size = max(b, rebuild_pool_mult * b)` candidatas (com $b=16$ e `rebuild_pool_mult=2`, são **32 candidatas**).
- Percorre `idx` de `0` a `pool_size - 1` selecionando a solução-base em rodízio circular sobre cópias da elite: `base = elite_solutions[idx % len(elite_solutions)]`.
- Quantidade de clientes removidos: `num_remove = max(3, min(n - 2, round(n * destroy_rate)))` (com `destroy_rate = 0.50`, remove 50% dos clientes).
- **Alternância entre dois modos de destruição (complementares):**
  - **Índices pares (`idx % 2 == 0`) — Modo Frequência (`diversification.py :: _select_customers_frequency`):**
    - *Por que existe:* quebra ligações estruturais "viciadas" que se repetem excessivamente no histórico do `RefSet` (memória de longo prazo de Glover).
    - *Como funciona:* para cada cliente $c$ entre seus vizinhos $(u, c, v)$ na solução base, calcula o peso $w(c) = \text{edge\_freq}[(u,c)] + \text{edge\_freq}[(c,v)] + 1$. Executa `num_remove` sorteios **sem reposição** por roleta proporcional aos pesos (`rng.random() * sum(weights)`).
  - **Índices ímpares (`idx % 2 == 1`) — Modo Radial / Espacial (`diversification.py :: _select_customers_radial`, Shaw 1998):**
    - *Por que existe:* remove um bloco geograficamente contíguo (uma "cratera" no mapa) para permitir reorganizar fronteiras inteiras entre rotas adjacentes.
    - *Como funciona:* sorteia uniformemente 1 cliente semente (`rng.randint(1, num_customers)`) e percorre `instance.nearest_neighbors[seed_cust]` (já pré-ordenados por distância `EUC_2D`), adicionando cada vizinho ao conjunto removido com probabilidade 80% (`rng.random() < 0.8`) para variar o formato do recorte, até atingir `num_remove`. Se o filtro probabilístico não completar `num_remove`, faz uma segunda passada determinística nos vizinhos restantes até completar.

### 8.3. Regret-2 Penalizado e Fluxo Pós-Reconstrução
- **Fórmula da penalização (`diversification.py :: generate_rebuild_pool`, `_reconstruct_regret2_penalized`, `_best_insertion_penalized`):**
  - Escala invariante à instância baseada no custo médio de aresta da solução elite:
    $$\text{avg\_edge\_cost} = \frac{\text{base.total\_cost}}{\max(1, |\text{arcos}(\text{base})|)}, \qquad \text{penalty\_unit} = \frac{\text{freq\_alpha} \cdot \text{avg\_edge\_cost}}{\max(1, \max(\text{edge\_freq}))}$$
    *(com `freq_alpha = 0.35`).*
  - Para inserir o cliente `cust` entre `prev_node` e `next_node`, o escore penalizado é:
    $$\text{score} = \Delta_{\text{real}} + \text{penalty\_unit} \cdot \big(\text{edge\_freq}[e_1] + \text{edge\_freq}[e_2]\big)$$
    onde $e_1 = (\min(\text{prev}, c), \max(\text{prev}, c))$ e $e_2 = (\min(c, \text{next}), \max(c, \text{next}))$. Para abrir nova rota ($< K$): $\text{score} = 2 \cdot (d_{0,c} + \text{penalty\_unit} \cdot \text{edge\_freq}[(0,c)])$.
  - A lógica de prioridade do Regret-2 (cliente crítico com 1 opção $\to$ maior arrependimento $s_2 - s_1$ $\to$ menor $s_1$) e o empacotamento de eventuais `unplaceable` em rotas extras ($\le Q$) seguem o mesmo padrão da combinação.
- **Pipeline pós-reconstrução (`scatter_search.py` L191–223 + `refset.py :: RefSet.rebuild`):**
  1. Deduplicação interna do lote (`seen_sigs` em `generate_rebuild_pool`).
  2. **Método de Melhoramento (`improve_solution`):** Reparo + VND em cada candidata; inviáveis são descartadas.
  3. **`RefSet.rebuild(improved_rebuild, exclude_signatures=historical_sigs)`:** mantém os `keep = min(b1, len(entries))` elites, bloqueia `blocked = self._signatures | historical_sigs`, deduplica o pool viável filtrando `edges not in blocked` e seleciona até `b - keep` candidatas mais diversas via **Max-Min** (`_fill_diverse_max_min`), atribuindo novos `entry_id` e reordenando o `RefSet` por custo.
- **Caso de borda (menos de $b_2$ soluções inéditas válidas):**
  - Se `0 < added < b2`: o `RefSet` opera temporariamente com menos de $b$ soluções ($b_1 + \text{added}$), e nas iterações seguintes `RefSet.try_add` preenche primeiro as vagas faltantes (`if len(self.entries) < self.b`).
  - Se `added == 0` (nenhuma candidata inédita válida): **encerra a busca imediatamente** com `stop_reason = "converged"`.

---

## 9. Matriz Resumo: "Quem Chama Quem?"

| Componente | Onde é chamado (`arquivo :: função`) | Entrada | Saída | O que faz se falhar |
|---|---|---|---|---|
| **Reparo** (`repair_solution`) | `improvement.py :: improve_solution` (acionado em M1 inicial, M5 combinação e Reconstrução) | `Solution` (possivelmente com $> K$ rotas, cada rota $\le Q$) | Nova `Solution` reparada ($\le K$ rotas) ou ainda inviável | Devolve a rota extra restante para `sol.routes`; `improve_solution` pula o VND e `run_scatter_search` descarta a solução. |
| **VND** (`vnd_local_search`) | `improvement.py :: improve_solution` (somente após viabilidade confirmada) | `Solution` viável avaliada (`evaluate`) | Mesma `Solution` em ótimo local conjunto (`2-opt`, `Relocate`, `Swap`) | Se nenhuma vizinhança encontrar $\Delta < 0$, mantém a solução inalterada e encerra normalmente. |
| **Regret-2** (`_reinsert_regret2`) | `combination.py :: combine_solutions` (via `combine_pair`) | `routes` herdadas ($\le K$) + lista `orphans` | Altera `routes` *in-place* e retorna lista `unplaceable` | Clientes sem folga nos $K$ veículos vão para `unplaceable` $\to$ `_pack_overflow_routes` cria rotas extras ($\le Q$) $\to$ segue ao Reparo. |
| **Regret-2 Penalizado** (`_reconstruct_regret2_penalized`) | `diversification.py :: generate_rebuild_pool` (exclusivo da Reconstrução) | `partial_routes` + `removed` + `edge_freq` + `penalty_unit` | Nova `Solution` reconstruída e avaliada | Clientes `unplaceable` são empacotados em rotas extras provisórias ($\le Q$) no fim da função $\to$ segue ao Reparo. |
| **Max-Min** (`_fill_diverse_max_min`) | `refset.py :: RefSet.build` (inicial) e `refset.py :: RefSet.rebuild` (reconstrução) | Candidatas únicas + `count` ($b_2$ vagas) | Preenche até `count` entradas diversas no `RefSet` e retorna sobras | Se houver menos candidatas válidas que `count`, insere quantas existirem (`min(count, len(remaining))`); no `rebuild`, se `added == 0`, encerra com `converged`. |
| **Assinatura `frozenset`** (`solution_edges` / inline) | `diversification.py` (M1 e rebuild), `combination.py` (`combine_pair`), `refset.py` (`_deduplicate`, `try_add`, `rebuild`), `scatter_search.py` (`record_refset_memory`) | `Solution` (via `get_arcs()`) | `frozenset` imutável de arestas `(min(u,v), max(u,v))` | Em colisão (duplicata encontrada em $O(1)$), descarta o candidato/filho ou bloqueia sua reentrada no `RefSet`. |

---

## 10. Cola de Revisão para a Apresentação (Perguntas Difíceis da Banca)

1. **Qual é a complexidade por varredura de cada operador do VND (`2-opt`, `Relocate`, `Swap`)?**
   - Como cada teste de movimento calcula $\Delta$ em $O(1)$ consultando `dist_list`: uma varredura completa sem melhoria do `2-opt` intra-rota custa $O(\sum_r n_r^2) \le O(N^2)$ (na prática bem menor por dividir em $K$ rotas); `Relocate 1-0` custa $O(N^2)$ (cada um dos $N$ clientes testado em até $N$ posições de outras rotas, pulando rotas sem folga $Q$); `Swap 1-1` custa $O(N^2)$ (todos os pares de clientes em rotas distintas, com rejeição imediata por capacidade).

2. **O que garante que o VND e o Reparo nunca entram em loop infinito?**
   - **No VND:** toda distância em `EUC_2D` é inteira (`int32`) e todo movimento aceito exige redução estrita ($\Delta < 0$, ou seja, pelo menos $-1$ unidade de custo). Como o custo total é limitado inferiormente ($> 0$), o número de melhorias é obrigatoriamente finito.
   - **No Reparo:** Níveis 1 e 2 diminuem estritamente o número de clientes na rota `extra`; o Nível 3 (`_try_lighten_extra`) exige `q_a < q_c`, reduzindo estritamente a carga inteira `extra.load` a cada troca. Logo, tanto o loop de clientes quanto o loop de rotas extras terminam em número finito de passos.

3. **Por que vocês não recalculam a distância inteira da rota no `2-opt`, `Relocate` e `Swap`?**
   - Recalcular uma rota inteira custaria $O(n_r)$ a cada vizinho avaliado, elevando cada varredura para $O(N^3)$. No CVRP simétrico (`EUC_2D`), inverter um segmento `[i..j]` no `2-opt` preserva o comprimento interno do segmento e altera apenas **2 arestas de fronteira**; `Relocate` altera no máximo 5 arestas locais e `Swap` altera 4 pares de arestas adjacentes. Assim, cada avaliação cai para $O(1)$ exato (auditado com `evaluate()` sem divergências nas 265 rodadas).

4. **O que garante que nenhuma solução final viole a capacidade $Q$ ou o limite de $K$ veículos?**
   - Duas barreiras independentes: (i) todos os operadores construtivos (`build_solution_from_order`, `_reinsert_regret2`, `_pack_overflow_routes`, `_reconstruct_regret2_penalized`) e de busca local (`relocate_inter_route`, `swap_inter_route`) verificam explicitamente `load <= Q` antes de aceitar qualquer inserção/troca; (ii) qualquer solução com mais de $K$ rotas passa por `repair_solution` e, se ainda falhar em `Solution.is_feasible(instance)` (que checa $\le K$, $\le Q$, unicidade e cobertura de todos os $N-1$ clientes), é descartada antes mesmo do VND e nunca entra no `RefSet`.

5. **Por que gerar um lote de $2b$ ($32$) candidatas na Reconstrução do RefSet se só precisamos preencher $b_2$ ($11$) vagas?**
   - Porque várias candidatas podem ser descartadas ao longo do funil: algumas falham no reparo (instâncias de alta ocupação), outras convergem no VND para ótimos locais duplicados entre si ou bloqueados por `historical_sigs`. Gerar o dobro do tamanho do `RefSet` ($2b = 32$) cria margem para que o critério **Max-Min** escolha as 11 estruturas realmente mais diversas entre as sobreviventes inéditas.

6. **Qual é a diferença exata entre o `Regret-2` da Combinação e o `Regret-2 Penalizado` da Reconstrução?**
   - O `Regret-2` da Combinação (`combination.py :: _reinsert_regret2`) usa apenas o aumento real de distância $\Delta_{\text{real}}$, visando qualidade ao completar o filho herdado de dois pais. Já o `Regret-2 Penalizado` (`diversification.py :: _reconstruct_regret2_penalized`) soma uma penalidade proporcional à frequência histórica das arestas (`penalty_unit * (freq[e1] + freq[e2])`), desencorajando remontar exatamente as mesmas rotas da elite que acabou de ser destruída — promovendo diversificação genuína em vez de apenas reconstruir a solução original.

7. **Por que combinar destruição por Frequência e destruição Radial em vez de usar só uma?**
   - Elas atacam causas diferentes de estagnação: a **Frequência** remove clientes presos às arestas mais repetidas no histórico global do `RefSet` (quebrando padrões cristalizados em várias rotas ao mesmo tempo), enquanto a **Radial** (Shaw) remove uma região espacial contígua (permitindo redesenhar fronteiras entre rotas vizinhas). Alterná-las (`idx % 2`) garante diversidade entre as próprias candidatas do lote.

8. **Por que a assinatura `frozenset` usa `(min(u, v), max(u, v))` em vez dos arcos `(u, v)` diretamente?**
   - Porque o CVRP `EUC_2D` é simétrico ($d_{ij} = d_{ji}$). Se armazenássemos arcos direcionados, uma rota invertida (`0-2-5-0` vs. `0-5-2-0`) pareceria diferente, poluindo o `RefSet` com cópias espelhadas de mesmo custo e distorcendo a distância de diversidade e a contagem de `edge_freq`.

9. **Uma Reconstrução do RefSet conta como uma iteração? E ela pode zerar o contador de estagnação (`sem_melhora`)?**
   - **Não conta como iteração:** em `scatter_search.py :: run_scatter_search`, o bloco `if not pairs:` incrementa `rebuilds_done += 1` e executa `continue` antes de `iterations += 1`. **Sim, pode zerar `no_improve_iterations`:** se alguma candidata gerada na reconstrução e refinada pelo VND bater `best_global_cost`, `no_improve_iterations` é zerado (L217–219), dando mais 50 iterações de exploração a partir do novo recorde.

10. **Por que vocês escolheram atualização estática do `RefSet` em vez de dinâmica?**
    - Na atualização estática (`scatter_search.py` L266–274), todos os pares inéditos da iteração são combinados contra o mesmo `RefSet`, e os filhos viáveis são ordenados por custo antes de entrar via `try_add`. Isso evita que filhos medíocres gerados no início da iteração expulsem soluções diversas cedo demais e garante determinismo na ordem de aceitação dos melhores filhos do ciclo.
