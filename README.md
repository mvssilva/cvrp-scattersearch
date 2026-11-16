# Atividade T2 - Roteamento de Veículos Capacitados (CVRP) via Scatter Search

Este repositório contém a implementação da meta-heurística Scatter Search para resolver o Problema de Roteamento de Veículos Capacitados (CVRP). O projeto engloba a modelagem do problema, a implementação do algoritmo, a calibração de parâmetros e a execução de testes computacionais utilizando as instâncias da CVRPLIB.

## O Problema: CVRP (Capacitated Vehicle Routing Problem)

O CVRP é um problema clássico de otimização combinatória NP-difícil que modela a logística de distribuição. O objetivo central é encontrar um conjunto de trajetos que minimize a distância total percorrida pela frota.

**Definições e Restrições Fundamentais:**

* **Componentes:** O cenário é composto por um depósito central, um conjunto de clientes com demandas numéricas conhecidas ($q_i$) e uma frota disponível de $K$ veículos, sendo que cada veículo possui uma capacidade de carga máxima $Q$.


* **Atendimento Exclusivo:** Todo cliente deve ser visitado e ter sua demanda atendida exatamente uma vez por um único veículo.


* **Trajeto:** Todas as rotas devem, obrigatoriamente, iniciar no depósito central e terminar retornando ao mesmo depósito.


* **Limite de Carga:** A soma total das demandas de todos os clientes alocados para um mesmo veículo não pode, em nenhuma hipótese, ultrapassar a capacidade máxima $Q$ daquele veículo.



## A Meta-heurística: Scatter Search

A Busca por Dispersão (Scatter Search) é uma meta-heurística evolutiva que se baseia na premissa de que a engenharia estratégica e regras de combinação determinísticas são mais eficientes do que mutações puramente aleatórias. O algoritmo trabalha na evolução de um pequeno conjunto de soluções, equilibrando a exploração global e o refinamento local.

**O Template de 5 Métodos:**

1. **Método de Geração de Diversificação:** Responsável por criar um conjunto inicial amplo de soluções focando exclusivamente na alta variabilidade espacial, sem focar na qualidade (função objetivo) da solução neste primeiro momento.


2. **Método de Melhoramento:** Aplica heurísticas de busca local às soluções recém-geradas ou combinadas, otimizando-as e transformando-as em ótimos locais.


3. **Método de Atualização do Conjunto de Referência (RefSet):** Filtra e mantém um grupo seleto de soluções (o RefSet) dividindo as vagas iterativamente para garantir um balanço exato entre soluções de alta qualidade (menor distância) e soluções de máxima diversidade espacial.


4. **Método de Geração de Subconjuntos:** Combina os indivíduos do RefSet em grupos (tipicamente pares, cruzando qualidade com qualidade, qualidade com diversidade e diversidade com diversidade).


5. **Método de Combinação de Soluções:** Mescla os pares selecionados, geralmente utilizando cálculos e caminhos que criam novos pontos interpolados e extrapolados a partir das soluções-pai, gerando novos "filhos" que passarão novamente pelo Método de Melhoramento.