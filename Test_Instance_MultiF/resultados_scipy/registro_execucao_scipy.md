# Registro de execução do SciPy/HiGHS

## Inicialização do lote de 20 s por facilidade

O lote final foi iniciado do zero na pasta `MH` com [rodar_referencia_scipy_20x.sh](../../rodar_referencia_scipy_20x.sh). O Bash chamou [resolver_otimos_scipy.py](../resolver_otimos_scipy.py) uma vez por instância.

```bash
PROCESSOS=6 LOTE_SCIPY=referencia_20x_20261208 \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash rodar_referencia_scipy_20x.sh
```

- **Ambiente** — Python 3.11 e SciPy 1.17.1 no contêiner `lugpu1_qpetro`.
- **Paralelismo** — até seis processos simultâneos, um por instância. O limite de threads do HiGHS não foi configurado por uma opção do solver. `OPENBLAS_NUM_THREADS` e `OMP_NUM_THREADS` foram definidos como `1` na inicialização.
- **Instâncias** — 12 arquivos, de `I_100` a `I_1000`, enfileirados em ordem decrescente de tamanho.
- **Argumentos por processo** — `--instancias J --tempo 20×J --saida <pasta-do-lote>/I_J.csv`, com o valor de `20×J` passado em segundos.
- **Solver** — `scipy.optimize.milp` com HiGHS, `mip_rel_gap=0.0` e limite de tempo ajustado ao orçamento restante. O progresso detalhado `--log` não foi ativado.

## Tempos observados

O lote iniciou por volta das **00h44 UTC** e gravou o consolidado às **06h34min39s UTC de 08/12/2026**, totalizando aproximadamente **5h50min de tempo de parede**. A soma dos tempos das 12 instâncias foi de **118.033,676 s** (32h47min13,676s), contando separadamente as instâncias executadas em paralelo. A [saída do terminal](referencia_20x_20261208.log) registra o início da fila e a gravação do consolidado.

| Instância | Limite (s) | `Tempo_s` medido | Status |
|---|---:|---:|---|
| `I_100` | 2.000 | 2.000,067 | `OTIMO` |
| `I_150` | 3.000 | 3.000,113 | `LIMITE_TEMPO` |
| `I_200` | 4.000 | 4.000,312 | `LIMITE_TEMPO` |
| `I_250` | 5.000 | 5.000,348 | `LIMITE_TEMPO` |
| `I_300` | 6.000 | 6.001,183 | `LIMITE_TEMPO` |
| `I_400` | 8.000 | 8.001,918 | `LIMITE_TEMPO` |
| `I_500` | 10.000 | 10.002,164 | `LIMITE_TEMPO` |
| `I_600` | 12.000 | 12.001,735 | `LIMITE_TEMPO` |
| `I_700` | 14.000 | 14.003,850 | `LIMITE_TEMPO` |
| `I_800` | 16.000 | 16.005,274 | `LIMITE_TEMPO` |
| `I_900` | 18.000 | 18.006,984 | `LIMITE_TEMPO` |
| `I_1000` | 20.000 | 20.009,728 | `LIMITE_TEMPO` |

## CSVs usados nas métricas

- [I100_and_I1000.csv](referencia_20x_20261208/I100_and_I1000.csv) consolida os 12 arquivos `I_<J>.csv` desse lote. Registra o tempo, o status, o ótimo comprovado quando disponível, o custo viável validado pelo script e o limite inferior.
- Para completar as 14 instâncias no comparativo com a V3, [plotar_v3_scipy.py](../plotar_v3_scipy.py) também lê [I_4.csv](referencia_1000s/I_4.csv) e [I_50.csv](referencia_1000s/I_50.csv) do lote anterior, cujo orçamento registrado foi de 1.000 s por instância. Os tempos observados foram **0,026 s** para `toy` e **28,239 s** para `I_50`, ambas com ótimo comprovado. Esses tempos ficam fora do total do lote de 20 s por facilidade. O número de processos do lote anterior não consta nesses CSVs.
- [comparativo_V3_scipy.csv](../plots_V3_scipy/comparativo_V3_scipy.csv) cruza essas referências com [resumo_multif.csv](../resultados_multif_cpu_v3/resumo_multif.csv). O custo de referência é `Otimo` quando certificado ou `ViavelValidadoNoScript` nos demais casos. As diferenças relativas de `Best` e `AvgV` usam esse custo como denominador. A distância ao limite inferior usa `LimiteInferior` como denominador.

`MelhorCustoConhecido` no CSV do SciPy pode incluir resultados das meta-heurísticas. Para manter uma referência independente da V3, as métricas dos gráficos usam os campos próprios do solver indicados acima.
