# Referências dos métodos da V3

O trabalho trata do problema de localização capacitada de facilidades com incompatibilidades entre clientes e demanda divisível entre fornecedores (*Multi-Source Capacitated Facility Location Problem with Customer Incompatibilities*, MS-CFLP-CI). A referência principal para o problema é Maia et al. (2023). Para o uso de SA nessa mesma variante, a referência é Ceschia e Schaerf (2024). [Maia et al.](https://doi.org/10.1007/s00500-022-07600-z) · [Ceschia e Schaerf](https://doi.org/10.1016/j.cie.2023.109858)

## Como as referências se aplicam à V3

| Componente | Referência e aplicação |
|---|---|
| **GRASP** | Feo e Resende (1995) descrevem a construção gulosa aleatorizada seguida de busca local. A Seção 4.2 de Maia et al. (2023) apresenta um GRASP aplicado ao MS-CFLP-CI. [Feo e Resende](https://doi.org/10.1007/BF01096763) · [Maia et al.](https://doi.org/10.1007/s00500-022-07600-z) |
| **Simulated Annealing (SA)** | Kirkpatrick, Gelatt e Vecchi (1983) fundamentam a aceitação probabilística de pioras e o resfriamento. Ceschia e Schaerf (2024) aplicam SA com múltiplas vizinhanças ao MS-CFLP-CI e comparam seus resultados com o GRASP de Maia et al. [Kirkpatrick et al.](https://doi.org/10.1126/science.220.4598.671) · [Ceschia e Schaerf](https://doi.org/10.1016/j.cie.2023.109858) |
| **Grafos e fluxo de custo mínimo** | Király e Kovács (2012) descrevem algoritmos de fluxo de custo mínimo, incluindo o simplex de redes. Na V3, o grafo de conflitos orienta a definição das ligações permitidas entre clientes e facilidades. A partir dessas ligações, `network_simplex` do NetworkX resolve o subproblema de transporte. [Király e Kovács](https://arxiv.org/abs/1207.6381) · [Documentação do NetworkX](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.flow.network_simplex.html) |
| **Algoritmo genético (GA)** | Holland (1992) apresenta os fundamentos de seleção, recombinação e mutação. A Seção 4.3 de Maia et al. (2023) apresenta um algoritmo evolutivo com codificação por permutação para o MS-CFLP-CI, que serve de referência aplicada. O GA da V3 usa uma implementação própria com ordem de atendimento, preferências de instalações, seleção por torneio, elitismo, recombinação e mutação. [Holland](https://doi.org/10.1038/scientificamerican0792-66) · [Maia et al.](https://doi.org/10.1007/s00500-022-07600-z) · [Código do GA da V3](Trabalho_MH_MultiF_GA.py) |

## Texto para a metodologia

As variantes com grafos da V3 combinam a construção gulosa aleatorizada do GRASP (Feo e Resende, 1995) com uma rede de transporte. A cada configuração candidata, o simplex de redes calcula o fluxo de menor custo sobre as ligações permitidas (Király e Kovács, 2012). O GRASP com grafos aceita movimentos que reduzem o custo. O GRASP + SA com grafos também pode aceitar pioras temporárias durante o resfriamento, conforme o princípio do *simulated annealing* (Kirkpatrick et al., 1983). Essa combinação faz parte da implementação da V3 para o problema estudado por Maia et al. (2023) e Ceschia e Schaerf (2024). [Código da V3](Trabalho_MH_MultiF_v3.py)

O GA é a abordagem populacional avaliada na V3. Cada cromossomo codifica uma ordem de atendimento dos clientes e preferências de instalações. Um decodificador constrói a alocação respeitando demanda, capacidade e incompatibilidades. A população evolui por seleção, recombinação e mutação (Holland, 1992). Os parâmetros da V3 variam ao longo do orçamento, com fases de exploração, transição e intensificação. O algoritmo evolutivo de Maia et al. (2023) é um antecedente para o mesmo problema. [Código do GA](Trabalho_MH_MultiF_GA.py)

## Bibliografia

- FEO, Thomas A. e RESENDE, Mauricio G. C. **Greedy Randomized Adaptive Search Procedures**. *Journal of Global Optimization*, v. 6, p. 109–133, 1995. [DOI](https://doi.org/10.1007/BF01096763)
- KIRKPATRICK, S., GELATT JR., C. D. e VECCHI, M. P. **Optimization by Simulated Annealing**. *Science*, v. 220, n. 4598, p. 671–680, 1983. [DOI](https://doi.org/10.1126/science.220.4598.671)
- KIRÁLY, Zoltán e KOVÁCS, Péter. **Efficient Implementations of Minimum-Cost Flow Algorithms**. *Acta Universitatis Sapientiae, Informatica*, v. 4, n. 1, p. 67–118, 2012. [Texto dos autores](https://arxiv.org/abs/1207.6381)
- HOLLAND, John H. **Genetic Algorithms**. *Scientific American*, v. 267, n. 1, p. 66–73, 1992. [DOI](https://doi.org/10.1038/scientificamerican0792-66)
- MAIA, Marcelo R. H. et al. **Metaheuristic Techniques for the Capacitated Facility Location Problem with Customer Incompatibilities**. *Soft Computing*, v. 27, p. 4685–4698, 2023. [DOI](https://doi.org/10.1007/s00500-022-07600-z)
- CESCHIA, Sara e SCHAERF, Andrea. **Multi-Neighborhood Simulated Annealing for the Capacitated Facility Location Problem with Customer Incompatibilities**. *Computers & Industrial Engineering*, v. 188, artigo 109858, 2024. [DOI](https://doi.org/10.1016/j.cie.2023.109858)
