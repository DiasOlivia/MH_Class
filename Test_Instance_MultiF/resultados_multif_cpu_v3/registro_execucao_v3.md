# Registro de execução da V3

## Inicialização

Comando executado na pasta `MH` com [Trabalho_MH_MultiF_v3.py](../Trabalho_MH_MultiF_v3.py).

```bash
python3 Test_Instance_MultiF/Trabalho_MH_MultiF_v3.py --processos 10
```

- **Paralelismo** — 10 processos de trabalho em CPU, com uma rodada por tarefa e início de processos via `spawn`.
- **Instâncias** — `toy`, `I_50`, `I_100`, `I_150`, `I_200`, `I_250`, `I_300`, `I_400`, `I_500`, `I_600`, `I_700`, `I_800`, `I_900` e `I_1000`.
- **Sementes** — `42`, `101`, `202`, `303`, `404`, `505`, `606`, `707`, `808`, `909` para cada combinação de método e instância.
- **Limite por rodada** — um segundo por facilidade, de 4 s na `toy` a 1.000 s na `I_1000`.
- **Escopo** — 840 rodadas com custo registrado, correspondentes a 14 instâncias, seis métodos e dez sementes.

| Método | Parâmetros e comportamento inicial |
|---|---|
| Gulosa | Usa uma abertura inicial por razão custo fixo/capacidade no primeiro terço do orçamento. Depois, todas as facilidades ficam disponíveis para a construção. |
| GRASP | Perfil `ajustado` com rateio por capacidade, `alpha_construcao=0.05` e até 120 passos de busca local por reinício. Aceita apenas melhora de custo. |
| GRASP + SA | Mesma construção matricial, até 120 passos por reinício, temperatura inicial de 5% do custo da solução construída e fator de resfriamento `0.97`. |
| GRASP com grafos | Perfil `ajustado` com `alpha_construcao=0.05` e `alpha_arcos=0.05`. Usa rede de transporte, até 80 passos por reinício e aceitação por melhora estrita. |
| GRASP + SA com grafos | Mesma construção e vizinhança com grafos, até 80 passos por reinício, temperatura inicial `100.0` e fator de resfriamento `0.97`. |
| GA | População de 32 indivíduos e até 12 preferências por cliente. Exploração até 35% do orçamento, transição até 75% e intensificação no restante. |

Os quatro métodos GRASP usam a vizinhança da V3 de fechamento ou troca de facilidades, com probabilidade de tentativa `0.25` antes do movimento padrão e amostras de até quatro origens e oito candidatas à reposição. O perfil GRASP e a Gulosa vêm de [Trabalho_MH_MultiF_v2.py](../Trabalho_MH_MultiF_v2.py). A implementação do GA vem de [Trabalho_MH_MultiF_GA.py](../Trabalho_MH_MultiF_GA.py).

## Tempos observados

| Medida | Tempo ou horário |
|---|---|
| Início aproximado da retomada | 07/12/2026 às 20h58 UTC |
| Gravação do resumo final | 08/12/2026 às 04h30 UTC |
| Tempo de parede da retomada, com 700 rodadas pendentes | Aproximadamente **7h32min** |
| Execução completa em duas sessões, incluindo as 140 rodadas já gravadas | Cerca de **10 h**, sem horário exato da primeira interrupção |
| Soma de `Tempo_s` das 840 rodadas | **357.241,695 s** (99h14min01,695s de tempo acumulado de rodadas) |

A soma de `Tempo_s` conta separadamente as rodadas simultâneas. O tempo de parede é a duração da execução no relógio.

## CSVs usados nas métricas

- [rodadas_multif.csv](rodadas_multif.csv) registra cada rodada, sua semente, `Limite_s`, custo inicial `Ini`, melhor custo `Best` e tempo medido `Tempo_s`.
- [resumo_multif.csv](resumo_multif.csv) consolida as dez sementes por instância e método. `BIni` é o menor custo inicial, `Best` é o menor dos melhores custos, `Gap` é `100 × (BIni − Best) / Best`, `Max` é o maior dos melhores custos, `AvgV` é a média desses custos, `StdV` é o desvio padrão amostral e `AvgT` é a média dos tempos.
- [comparativo_v2_v3.csv](comparativo_v2_v3.csv) usa o resumo da V3 e o [resumo da V2 ajustada](../resultados_multif_cpu_v2/ajustado/resumo_multif.csv) para os métodos presentes nas duas versões.
- [comparativo_V3_scipy.csv](../plots_V3_scipy/comparativo_V3_scipy.csv) contém 84 comparações de `Best` e `AvgV` com o SciPy. Foi gerado por [plotar_v3_scipy.py](../plotar_v3_scipy.py) a partir do resumo da V3.
