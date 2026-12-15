# MH_Class: metaheurísticas para o CFLP com conflitos

Trabalho de metaheurísticas para o problema de localização de facilidades capacitadas (CFLP) com conflitos. Os métodos comparados são Gulosa, GRASP, GRASP + SA, GRASP + SA com grafos, GRASP com grafos e GA, mais as variantes com Path Relinking (GRASP + PR com grafos, GA + PR). Os ótimos e limites inferiores de referência vêm do SciPy/HiGHS.

## Estrutura

| Pasta / arquivo | Conteúdo |
|---|---|
| `Test_Instance_4F/` | Notebooks e pseudocódigos do exemplo com 4 facilidades |
| `Test_Instance_MultiF/` | Scripts dos experimentos (v1, v2, v3), solver SciPy, gráficos e resultados (`resultados_*`, `plots_*`) |
| `Test_Instance_MultiF_PR_FINAL/` | Experimento com Path Relinking |
| `Trabalho_MH_Colab_Final*.ipynb` | Notebooks finais, feitos para o Google Colab |
| `rodar_referencia_scipy*.sh` | Rodam o SciPy em lote e consolidam os CSVs |

As pastas `plots_V3_scipy/` e `plots_multif_v3/` guardam cópias dos scripts que geraram aqueles gráficos, como registro. Para rodar, use os scripts da raiz de `Test_Instance_MultiF/`.

## Ambiente local

Use Python 3.11 ou 3.12. Com o [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Sem o uv, use `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

No macOS, os scripts `.sh` também precisam do `flock`: `brew install flock`.

## Instâncias

As instâncias são os dados do problema: para cada facilidade, a capacidade e o custo de abertura; para cada cliente, a demanda; os custos de transporte; e os pares de clientes em conflito. Os 14 arquivos (`toy.txt` e `InstanciaI_50.txt` a `InstanciaI_1000.txt`) estão em `Test_Instance_MultiF/Instances_MH.zip`. Os scripts extraem o ZIP numa pasta `instancias_*`, ignorada pelo git. Se não acharem o ZIP, eles o baixam do Google Drive.

Os tamanhos aceitos em `--instancias` são `4` (a instância `toy`) e `50 100 150 200 250 300 400 500 600 700 800 900 1000`.

## Rodando os experimentos

Rode cada script de dentro da pasta dele. Todos aceitam `--help`.

**Teste rápido.** Antes do experimento completo, que leva horas, confira se o ambiente funciona. Este comando roda cada método uma vez, na menor instância (`toy`, 4 facilidades) e com uma só semente, e termina em segundos. Os CSVs vão para `/tmp/teste`, sem misturar com os resultados do repositório.

```bash
cd Test_Instance_MultiF
python Trabalho_MH_MultiF_v3.py --instancias 4 --sementes 42 --saida /tmp/teste --plots /tmp/teste
```

Se tudo estiver certo, cada método imprime uma linha como `toy | GA | semente 42 | Best 7932 | 4.00 s`. O ótimo da `toy` é 7932, e os métodos devem chegar nele ou ficar bem perto.

**Opções comuns** a todas as versões:

- `--instancias 50 100`: tamanhos a rodar (padrão: todos).
- `--metodos GA "GRASP + SA"`: métodos (padrão: todos).
- `--sementes 42 101`: sementes (padrão: as dez, de 42 a 909).
- `--processos N`: rodadas em paralelo (padrão: até 4 no v1, v2 e PR; até 8 no v3).
- `--saida PASTA`: onde gravar `rodadas_multif.csv` e `resumo_multif.csv`. Se você rodar de novo com a mesma pasta, o script só executa as rodadas que faltam.

Cada rodada dura tantos segundos quanto o número de facilidades: 50 s na instância de 50 facilidades, 1000 s na de 1000. Por isso a execução completa leva muitas horas. Para testar, use poucas instâncias e sementes.

| Versão | Comando (em `Test_Instance_MultiF/`) | Saída padrão |
|---|---|---|
| v1 (original) | `python Trabalho_MH_MultiF.py` | `resultados_multif_cpu/` |
| v2 (GRASP ajustado) | `python Trabalho_MH_MultiF_v2.py [--perfil original\|ajustado\|...]` | `resultados_multif_cpu_v2/<perfil>/` |
| v3 (seis métodos) | `python Trabalho_MH_MultiF_v3.py` | `resultados_multif_cpu_v3/` e `plots_multif_v3/` |

O v3 também aceita `--somente-plots`, que refaz tabelas e figuras sem rodar nada.

**Path Relinking** (em `Test_Instance_MultiF_PR_FINAL/`). O Path Relinking (PR) parte de uma solução boa e vai alterando-a, passo a passo, em direção a outra solução boa (a "guia"). No caminho, avalia as soluções intermediárias. Os métodos são `"GRASP + PR com grafos"` e `"GA + PR"`.

O script procura o ZIP das instâncias na própria pasta, mas ele fica em `Test_Instance_MultiF/`. Por isso, indique o caminho com `--zip`. Sem essa opção, o script baixa o mesmo ZIP do Google Drive.

```bash
cd Test_Instance_MultiF_PR_FINAL
python Trabalho_MH_MultiF_PR.py --zip ../Test_Instance_MultiF/Instances_MH.zip
```

Os resultados já versionados estão em `rodadas_multif_PR.csv` e `resumo_multif_PR.csv`, nesta pasta. Uma nova execução grava em `resultados_multif_cpu_pr/` e não altera esses dois arquivos.

## Referência exata (SciPy/HiGHS)

Em `Test_Instance_MultiF/`:

```bash
python resolver_otimos_scipy.py --instancias 4 50 --tempo 60 --saida /tmp/scipy.csv
python comparar_threads_highs.py --instancia 1000 --tempo 300   # 1 vs 10 threads do HiGHS
```

Para todas as instâncias em lote, rode da raiz do repositório:

```bash
PYTHON_BIN=.venv/bin/python bash rodar_referencia_scipy.sh --processos 4 --tempo 600
PYTHON_BIN=.venv/bin/python PROCESSOS=4 bash rodar_referencia_scipy_20x.sh   # 20 s por facilidade
```

O primeiro grava em `resultados_scipy/referencia_<tempo>s/`, e com `--somente-consolidar` só refaz os CSVs finais. O segundo grava em `resultados_scipy/referencia_20x/`, ou na pasta indicada por `LOTE_SCIPY`. Os dois retomam as instâncias pendentes se forem chamados de novo.

## Gráficos

Os scripts de gráficos leem os CSVs que já estão no repositório. Em `Test_Instance_MultiF/`:

```bash
python plotar_comparativo_multif.py          # v1 vs v2  -> plots_multif/, plots_multif_v2/
python plotar_comparativo_multif.py --v3     # plot 02 da v3
python plotar_v3_scipy.py                    # v3 vs SciPy -> plots_V3_scipy/
```

## Notebooks

`Trabalho_MH_Colab_Final.ipynb`, `Trabalho_MH_Colab_Final_comPR.ipynb`, `Test_Instance_MultiF/Trabalho_MH_MultiF_V3_Colab.ipynb` e `Test_Instance_4F/Trabalho_MH_Grafos.ipynb` usam caminhos e APIs do Colab (`google.colab`, `/content`), então rode-os no Colab. Os outros notebooks de `Test_Instance_4F/` rodam localmente com o mesmo ambiente, se você instalar o Jupyter (`uv pip install jupyter`).
