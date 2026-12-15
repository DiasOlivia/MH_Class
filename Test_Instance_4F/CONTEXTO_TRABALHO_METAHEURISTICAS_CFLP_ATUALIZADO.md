# Contexto do trabalho de Metaheurísticas — CFLP com conflitos

> **Documento histórico.** Este texto registra o início do trabalho, em 20/11/2026. Depois disso as metaheurísticas foram implementadas e executadas: veja o [README](../README.md), os scripts em `Test_Instance_MultiF/` e `Test_Instance_MultiF_PR_FINAL/` e os notebooks `Trabalho_MH_Colab_Final*.ipynb`.

**Atualizado em:** 20/11/2026  
**Status:** formulação e `toy.txt` documentados; exemplo completo da professora para Mochila 0-1 reconstruído em 24 células (1 Markdown + 23 Python), mas não executado/validado nesta conversa. O exemplo de leitura de `toy.txt` também foi examinado. As metaheurísticas para CFLP ainda não foram implementadas.

## 1. Objetivo do trabalho

Resolver o **Problema de Localização de Facilidades Capacitado (CFLP)**, na versão **múltiplas fontes**, com **conflitos entre pares de clientes**. Cada cliente pode receber quantidades inteiras de mais de uma facilidade, mas clientes conflitantes não podem ser atendidos por uma mesma facilidade.

**Metaheurísticas escolhidas pela estudante:**
- **GRASP com Simulated Annealing (GRASP + SA):** construção gulosa randomizada e SA como mecanismo de busca local/intensificação (proposta, sujeita aos requisitos dos exemplos).
- **Algoritmo Genético (GA):** abordagem populacional com seleção, cruzamento e mutação (detalhes ainda a definir).

## 2. Formulação matemática fornecida

Conjuntos: `I` = clientes; `J` = facilidades; `P` = pares de clientes conflitantes.

Parâmetros: `d_i` demanda inteira do cliente `i`; `C_j` capacidade da facilidade `j`; `f_j` custo fixo de abertura; `c_ij` custo unitário de transporte da facilidade `j` para o cliente `i`.

Variáveis: `x_ij` = quantidade inteira não negativa transportada de `j` para `i`; `y_j` = variável binária de abertura.

Minimizar:

\[
Z=\sum_{j\in J} f_j y_j + \sum_{i\in I}\sum_{j\in J}c_{ij}x_{ij}.
\]

Sujeito a:

1. **Atendimento integral:** `sum_j x_ij = d_i`, para todo `i`.
2. **Capacidade e abertura:** `sum_i x_ij <= C_j*y_j`, para todo `j`.
3. **Conflitos:** para cada `(i,k) in P` e cada `j`, `x_ij = 0 OU x_kj = 0`.
4. **Domínios:** `y_j in {0,1}`; `x_ij` inteiro, `0 <= x_ij <= d_i`.

Uma linearização possível, **não exigida até aqui**, introduz `z_ij` binária indicando atendimento: `x_ij <= d_i*z_ij` e `z_ij + z_kj <= 1` para pares conflitantes em cada facilidade.

## 3. Instância de teste `toy.txt` (conteúdo exato)

```text
Facilidades = 4;
Clientes = 10;

Capacidades = [95, 30, 30, 35];
CustosFixos = [600, 250, 430, 590];
Demandas = [10, 20, 8, 12, 23, 25, 16, 18, 13, 21];
CustosTransporte = [|23, 70, 45, 65
                    |43, 39, 37, 36
                    |57, 80, 38, 90
                    |30, 78, 54, 88
                    |36, 78, 70, 68
                    |47, 65, 39, 41
                    |99, 98, 80, 26
                    |40, 36, 19, 65
                    |86, 50, 53, 39
                    |72, 97, 89, 29|];
 
Conflitos = 3;
ParesConflitantes = [| 2, 5 | 1, 7 | 4, 6 |];
```

**Checagens:** capacidade total = `190`; demanda total = `166`; folga total = `24`; 3 conflitos `(2,5)`, `(1,7)`, `(4,6)`. A condição capacidade total >= demanda total é necessária, **não suficiente**, para viabilidade com conflitos.

**Dedução para esta instância:** todas as 4 facilidades devem abrir: mesmo excluindo apenas a facilidade de menor capacidade (30), a capacidade restante seria `160 < 166`. Assim, o custo fixo de qualquer solução viável é `600+250+430+590 = 1870`; a otimização nesta instância se concentra na distribuição e nos custos de transporte. Isso **não** se generaliza para outras instâncias.

## 4. Orientação adicional da professora: solução inicial gulosa

A professora descreveu a seguinte heurística:

1. Abrir facilidades **uma a uma**, em ordem crescente da razão `CustoFixo_j / Capacidade_j`, até que a capacidade total aberta seja >= demanda total.
2. Para decidir se um cliente `i` pode ser atendido pela facilidade aberta `j`, verificar:
   - demanda residual de `i` > 0;
   - capacidade residual de `j` > 0;
   - nenhum cliente já atendido por `j` conflita com `i`.
3. Se possível, alocar `min(demanda_residual_i, capacidade_residual_j)`.

Razões para `toy.txt`:

| Facilidade | Capacidade | Custo fixo | Custo fixo / capacidade |
|---|---:|---:|---:|
| 1 | 95 | 600 | 6.316 |
| 2 | 30 | 250 | 8.333 |
| 3 | 30 | 430 | 14.333 |
| 4 | 35 | 590 | 16.857 |

Ordem gulosa de abertura: **1 → 2 → 3 → 4**. Após abrir 1, 2 e 3, há capacidade `155 < 166`; é preciso abrir a 4ª.

**Atenção:** a professora ainda não especificou, no material recebido, a ordem de processamento dos clientes. A construção gulosa descrita pode bloquear clientes devido aos conflitos e não garante encontrar uma solução viável mesmo quando ela existe. Verificar os exemplos antes de decidir sobre reinícios, reparação ou retrocesso.

## 5. Código de leitura de `toy.txt` fornecido pela professora

O notebook `.ipynb` compartilhado contém **uma célula Python**, com:

- `import random`, `import re`, `import numpy as np`;
- `CAMINHO_INSTANCIA = "toy.txt"`;
- classe `Instance`, que valida dimensões, não negatividade, capacidade total >= demanda total e pares conflitantes; armazena `J`, `I`, vetores/matriz e estruturas de conflitos;
- função `load_instance_from_txt(filepath)`, que lê campos de texto via expressões regulares e instancia `Instance`;
- bloco final que carrega e imprime as dimensões.

**Não** gera instâncias e **não** implementa a otimização. A saída registrada no notebook original é:

```text
Instância carregada com sucesso (toy.txt).
Facilidades: 4, Clientes: 10, Conflitos: 3
```

O notebook usa índices **0-based** internamente para os pares conflitantes, embora `toy.txt` use clientes numerados de 1 a 10.

## 6. Google Colab e repositório

Repositório público informado: `https://github.com/diasluciana/toy_txt_metaheuristica.git`.

Foi sugerida uma célula **anterior à célula do professor** para clonar o repositório e copiar `toy.txt` para `/content/toy.txt`, mantendo `CAMINHO_INSTANCIA = "toy.txt"` no código original:

```python
import subprocess
from pathlib import Path
import shutil

REPOSITORIO = "https://github.com/diasluciana/toy_txt_metaheuristica.git"
subprocess.run(["git", "clone", REPOSITORIO, "/content/toy_repo"], check=True)
shutil.copy("/content/toy_repo/toy.txt", "/content/toy.txt")
print("Arquivo toy.txt carregado com sucesso!")
```

**Observação operacional:** a clonagem falhará se `/content/toy_repo` já existir; a célula foi concebida para uma execução por sessão. O caminho supõe que `toy.txt` esteja na raiz do repositório. Não há confirmação registrada de teste do acesso remoto nesta conversa.

## 7. Exemplo completo da professora: Mochila 0-1 (reconstruído)

**Título:** Metaheurísticas para o Problema da Mochila 0-1 — Profa. Laura Bahiense (2026). O notebook JSON foi fornecido em trechos e reconstruído para Google Colab em **24 células** (1 Markdown + 23 Python). O código original foi preservado; a reconstrução **não constitui teste de execução**. Este exemplo resolve **outro problema** (mochila, maximização), não o CFLP (minimização com conflitos).

### 7.1 Inventário das células

1. Título Markdown.
2. Imports: `random`, `math`, `time`, `matplotlib.pyplot`, `numpy`, `deque`.
3. Classe `Item(peso, valor)`.
4. Geradores de instâncias: aleatória, fortemente correlacionada, soma-subconjunto.
5. `calcular_valor_peso`: avaliação e penalização por excesso de peso (valor 0).
6. `gerar_solucao_inicial`: solução aleatória viável.
7. `gerar_solucao_gulosa`: seleção por razão valor/peso.
8. `programacao_dinamica_mochila`: valor ótimo de referência.
9. `busca_local_swap` e `busca_local_vnd`.
10. `shake`: perturbação por inversão de bits.
11. `simulated_annealing_mochila` (SA).
12. `iterated_local_search_mochila` (ILS).
13. `variable_neighborhood_search` (VNS).
14. `adaptive_large_neighborhood_search_mochila` (ALNS), com operadores destroy/repair e aceitação SA.
15. `tabu_search_mochila` (TS).
16. `construcao_gulosa_randomizada` e `grasp_mochila`.
17. `algoritmo_genetico_mochila` e operadores do GA.
18. `ant_colony_optimization_mochila` (ACO).
19. `pso_mochila` (PSO).
20. `executar_analise_estatistica`.
21. `plotar_box_plot`.
22. `imprimir_tabela_comparativa`.
23. `plotar_resultados` (curvas de convergência).
24. Script principal: gera instância, calcula ótimo por programação dinâmica, executa nove métodos, plota resultados, executa repetições, calcula métricas e tempo.

### 7.2 GRASP: detalhes observados

- Construção gulosa randomizada usa RCL e `alpha=0.5`.
- Critério guloso da mochila: **maior valor/peso**; candidatos elegíveis respeitam capacidade.
- Regra RCL para maximização: `ratio >= c_max - alpha*(c_max-c_min)`.
- Seleção uniforme de um item da RCL; repetição até não haver candidatos.
- `grasp_mochila`: **100 iterações**; em cada uma, construção RCL seguida de `busca_local_swap`; atualiza melhor solução global.
- **Não há GRASP+SA no exemplo**: SA e GRASP são algoritmos separados. A hibridização para CFLP será uma decisão de projeto, não reprodução literal.

### 7.3 SA: detalhes observados

- `simulated_annealing_mochila`: temperatura inicial 100, final 0.1, fator 0.95, 100 iterações por temperatura e parada antecipada após 600 iterações sem melhoria.
- O SA de exemplo sorteia **novas soluções aleatórias viáveis independentes** durante o processo, em vez de gerar necessariamente vizinhos da solução atual. Para o CFLP, o SA integrado ao GRASP deve ser projetado explicitamente com vizinhança adequada.
- Para **minimização**, aceitar piora de custo `delta = custo_novo - custo_atual > 0` com probabilidade `exp(-delta/T)`; melhoria é aceita diretamente. Não copiar sinais de maximização sem adaptar.

### 7.4 GA: detalhes observados

- População inicial: **100** soluções; **200** gerações; mutação bit a bit com taxa **0.01**.
- Seleção por **torneio de dois** (ativa); roleta existe mas está comentada.
- Crossover de **dois pontos** (ativo); de um ponto existe mas está comentado.
- Mutação: inversão `0 ↔ 1` de cada gene com probabilidade `0.01`.
- Elitismo: conserva **um** melhor indivíduo da geração.
- A mochila codifica indivíduos como vetores binários; **essa codificação não representa diretamente os fluxos inteiros e múltiplas fontes do CFLP**.
- Crossover e mutação podem gerar indivíduos inviáveis na mochila, que recebem valor 0 na avaliação. Para CFLP é necessário projetar reparação/decodificação/penalização e preservar conflitos.
- O histórico `valores_melhores` do GA só recebe novos pontos quando há melhoria, diferentemente de outros algoritmos; não interpretar diretamente os eixos como orçamentos equivalentes.

### 7.5 Estatística, reprodutibilidade e gráfico

- Exemplo executa **uma vez** cada método para curvas e **5 vezes** cada método para estatística.
- Métricas: média, desvio padrão (`np.std`, populacional), mínimo, máximo, tempo médio; gap contra ótimo exato da programação dinâmica.
- Seed inicial é sorteada de `[0,999]`; a função estatística sorteia uma seed para cada execução e redefine `random.seed`, mas **não** `np.random.seed` (relevante para PSO). Seeds distintas por algoritmo prejudicam comparação pareada.
- Tempo medido por `time.time()`; para comparações rigorosas, considerar `time.perf_counter()` e mesmo orçamento de avaliações.
- **Inconsistência de plotagem no original:** `plotar_resultados` recebe ao final `(ag_data, aco_data, pso_data)`, mas o script principal passa `(pso_data, ag_data, aco_data)`. Corrigir **apenas na versão de trabalho** para `(ag_data, aco_data, pso_data)`; manter registro do original.
- Em `pso_mochila`, o vetor binário reportado como melhor pode ser amostrado novamente e não corresponder exatamente ao valor `gbest_valor`; não tomar esse comportamento como modelo de verificação.
- `random_destroy`/`worst_destroy` só removem se o número de itens presentes for **maior** que `num_remover`; `randint(1,num_itens//5)` requer `num_itens>=5`.

### 7.6 Resultado armazenado no notebook da professora (não reproduzido aqui)

Instância aleatória, 100 itens, capacidade 6112, ótimo PD = **1838**, tempo PD = **0.3355 s**, tempo total = **268.8358 s**. São dados de **uma execução registrada** no arquivo; o código principal sorteia seed, portanto nova execução pode produzir instância/resultados diferentes.

| Método | Melhor valor | Gap (%) | Média | Desvio padrão | Tempo médio (s) |
|---|---:|---:|---:|---:|---:|
| SA | 1524 | 17.08 | 1498.80 | 19.50 | 0.0684 |
| ILS | 1836 | 0.11 | 1834.60 | 1.02 | 2.3584 |
| VNS | 1836 | 0.11 | 1823.20 | 11.25 | 1.5654 |
| ALNS | 1838 | 0.00 | 1838.00 | 0.00 | 0.0349 |
| TS | 1783 | 2.99 | 1740.40 | 35.62 | 18.5916 |
| GRASP | 1838 | 0.00 | 1837.80 | 0.40 | 0.5422 |
| PSO | 1776 | 3.37 | 1616.60 | 101.69 | 2.5321 |
| GA | 1834 | 0.22 | 1819.80 | 7.49 | 1.0427 |
| ACO | 1800 | 2.07 | 1795.80 | 2.93 | 17.2156 |

Não extrapolar o ranking da mochila para o CFLP.

## 8. Arquitetura candidata para CFLP (propostas, não requisitos formais)

- **Representação canônica:** matriz inteira `X[n_clientes,n_facilidades]` e vetor binário `y`; manter solução de múltiplas fontes (um cliente pode ter `x_ij>0` em várias colunas).
- **Funções compartilhadas:** parser `toy.txt`, avaliação de custo, validador rigoroso de demandas/capacidades/abertura/conflitos, gerador de solução viável, rastreio de avaliações e seeds.
- **Construção inicial:** seguir orientação da professora (ordem crescente `CustoFixo/Capacidade`, alocar `min(demanda_residual,capacidade_residual)` quando não houver conflito), com política explícita de ordem dos clientes e recuperação de bloqueios. A capacidade aberta agregada pode ser suficiente e ainda assim a alocação falhar por conflitos.
- **GRASP+SA:** introduzir RCL sobre escolhas **de minimização** (por exemplo, custo incremental com viabilidade), gerar solução inicial e usar SA como refinamento. Movimentos candidatos: transferência inteira/parcial de demanda, troca de atendimentos e reatribuições compostas, sempre com checagem de conflitos e capacidades.
- **GA:** definir cromossomo/decodificador que preserve múltiplas fontes; seleção por torneio, crossover, mutação, elitismo, com reparação ou decodificação viável. Não copiar mutação binária diretamente sobre `X`.
- **Experimentos:** mesmo conjunto de instâncias, seeds registradas, avaliação por orçamento comparável de função objetivo, métricas de custo (mínimo é melhor), tempo, viabilidade, média/desvio e convergência; referência exata MILP quando viável.
- **Gap para minimização** (se `Z* > 0`): `100*(Z_melhor-Z*)/Z*`; não usar fórmula da mochila de maximização.

## 9. Lacunas antes de programar — prioridade

### Bloqueios metodológicos a resolver

1. **Segundo exemplo:** confirmar se existe um segundo notebook de metaheurísticas ainda não enviado, ou se o segundo material é o notebook já analisado de leitura de `toy.txt`. Não pressupor material adicional.
2. **Especificação de entregáveis:** confirmar enunciado completo, linguagem/ambiente exigidos, critérios de avaliação, prazo, número/tamanho de instâncias, exigência de comparar exatamente dois algoritmos e eventual orçamento obrigatório.
3. **Viabilidade construtiva:** definir ordem de clientes, escolha de facilidade para cada alocação, desempates, tratamento de conflitos que bloqueiam atendimento e estratégia de reinício/reparação/backtracking; sem isso, a heurística da professora pode retornar solução parcial.
4. **Representação GA:** escolher entre codificação direta de fluxos e representação indireta com decodificador; definir operadores e reparação sem converter indevidamente para fonte única.
5. **GRASP+SA:** definir custo incremental/RCL para minimização, movimentos, escala e resfriamento de temperatura, iterações e condição de parada.
6. **Validação:** verificar parser real do notebook, índices 1-based→0-based, matriz de custos `clientes × facilidades`, integridade das soluções e, idealmente, referência ótima MILP da `toy.txt`.

### Decisões experimentais recomendadas (não impedem protótipo)

7. Fixar seeds de `random` e `numpy`, registrar configuração e separar geração de instância da execução dos métodos.
8. Fixar orçamento de avaliações, número de repetições (exemplo usa 5; 30 foi apenas sugestão anterior), protocolo de tempo e estatística; salvar resultados por execução.
9. Determinar se haverá instâncias adicionais e como medir escalabilidade; na `toy.txt`, **todas as 4 facilidades são obrigatórias**, então o custo fixo não diferencia soluções viáveis.
10. Definir formato final: Colab `.ipynb`, módulos Python, relatório, gráficos e/ou tabelas; organizar testes unitários e validação de restrições.

## 10. Sequência de trabalho proposta (ainda sem implementação)

1. Confirmar o material restante e requisitos formais da professora.
2. Fechar escolhas de representação, construção viável, operadores e protocolo experimental.
3. Validar parser e `toy.txt`; criar verificador independente de viabilidade.
4. Implementar e testar uma construção inicial viável; obter referência exata MILP se possível.
5. Implementar GRASP+SA e GA, reutilizando funções compartilhadas.
6. Realizar testes de viabilidade, comparação justa, repetições e análise estatística.
7. Preparar entrega no formato solicitado.

---

**Para retomar em outra conversa:** “Leia `CONTEXTO_TRABALHO_METAHEURISTICAS_CFLP.md`. O exemplo completo de Mochila 0-1 da Profa. Laura Bahiense (24 células) já foi reconstruído, mas ainda não validado por execução. O projeto é CFLP de múltiplas fontes com conflitos, comparando GRASP+SA e GA. Antes de implementar, confirme lacunas de requisitos e escolhas metodológicas.”
