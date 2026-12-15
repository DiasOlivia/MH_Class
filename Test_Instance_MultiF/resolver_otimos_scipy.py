"""Calcula ótimos ou limites do CFLP com conflitos usando SciPy/HiGHS.

O CSV distingue custos viáveis validados, resultados das metaheurísticas e
ótimos comprovados pelo limite inferior. Use --tempo 0 para remover o limite.
O tempo total pode superar o orçamento informado ao HiGHS.
Use --atualizar-mh para incorporar rodadas novas a um CSV pronto, sem resolver novamente.
"""

import argparse
import csv
import math
import random
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import Trabalho_MH_MultiF as base
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, hstack

PASTA = Path(__file__).resolve().parent
SAIDA = PASTA / "resultados_scipy" / "custos_otimos.csv"
TAMANHOS = (4, *base.TAMANHOS_OFICIAIS)
TOLERANCIA = 1e-6
CAMPOS = (
    "Inst", "Status", "Otimo", "MelhorCustoConhecido", "OrigemMelhorCusto",
    "ViavelValidadoNoScript", "MelhorMH", "LimiteInferior", "GapComprovacaoPct",
    "Tempo_s", "ChamadasMILP", "CortesConflito",
)


def caminhos_instancias():
    """Reutiliza os arquivos originais já extraídos pelo experimento."""
    cache = PASTA / "instancias_scipy" / base.ID_DRIVE

    def arquivos_em(destino):
        return [(j, destino / ("toy.txt" if j == 4 else f"InstanciaI_{j}.txt")) for j in TAMANHOS]

    for destino in (base.PASTA_INSTANCIAS, PASTA / "instancias_multif_v2" / base.ID_DRIVE, cache):
        caminhos = arquivos_em(destino)
        if all(caminho.is_file() for _, caminho in caminhos):
            return caminhos
    with base.bloquear(cache.parent / ".instancias.lock", aguardar=True):
        caminhos = arquivos_em(cache)
        if all(caminho.is_file() for _, caminho in caminhos):
            return caminhos
        return base.preparar_instancias(destino=cache)


def melhores_mh():
    resultados = {}
    pastas = (
        ("MH original", PASTA / "resultados_multif_cpu"),
        ("MH ajustada", PASTA / "resultados_multif_cpu_v2" / "ajustado"),
        ("V3", PASTA / "resultados_multif_cpu_v3"),
    )
    for origem, pasta in pastas:
        caminho = pasta / "rodadas_multif.csv"
        if not caminho.is_file():
            continue
        with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
            for linha in csv.DictReader(arquivo):
                if not linha["Best"]:
                    continue
                nome, valor = linha["Inst"], int(linha["Best"])
                if nome not in resultados or valor < resultados[nome][0]:
                    resultados[nome] = valor, f"{origem} · {linha['MH']}"
    return resultados


def limite_analitico(instance):
    demanda = int(instance.demandas.sum())
    transporte = int(instance.demandas @ instance.custos_transporte.min(axis=1))
    # Relaxação fracionária das aberturas para cobrir a demanda agregada.
    # Os custos unitários de transporte também são relaxados por cliente.
    ativas = np.flatnonzero(instance.capacidades)
    razoes = {
        j: Fraction(int(instance.custos_fixos[j]), int(instance.capacidades[j]))
        for j in ativas
    }
    fixo = Fraction(0)
    for j in sorted(ativas, key=razoes.__getitem__):
        capacidade = int(instance.capacidades[j])
        quantidade = min(demanda, capacidade)
        if quantidade:
            fixo += quantidade * razoes[j]
            demanda -= quantidade
        if not demanda:
            break
    return float(fixo + transporte)


def viavel_gulosa(instance):
    rng = random.Random(42)
    ordem = sorted(range(instance.I), key=lambda i: (
        -len(instance.conflitos[i]), -instance.demandas[i], i
    ))
    opcoes = (base.facilidades_abertas_por_razao(instance), np.ones(instance.J, dtype=int))
    melhor = None
    for abertas in opcoes:
        x = base.tentativa_alocacao_gulosa(instance, abertas, ordem, rng)
        if x is not None:
            y = (x.sum(axis=0) > 0).astype(int)
            valor = base.custo_solucao(instance, x, y)[0]
            melhor = valor if melhor is None else min(melhor, valor)
    return melhor


class RelaxacaoCFLP:
    """Gera as variáveis binárias de conflito conforme as ligações são usadas.

    Para cada par conflitante encontrado em uma facilidade, impõe
    x[i,j] <= M[i,j] * z[i,j] e z[i,j] + z[k,j] <= y[j]. Até que todos
    os conflitos estejam satisfeitos, o limite do MILP continua sendo
    um limite inferior para o problema completo.
    """

    def __init__(self, instance):
        clientes, facilidades = instance.I, instance.J
        self.forma = clientes, facilidades
        self.n_fluxos = clientes * facilidades
        self.n_base = self.n_fluxos + facilidades
        arcos = np.arange(self.n_fluxos, dtype=np.int32)
        unidades = np.arange(facilidades, dtype=np.int32)
        self.limites_fluxo = np.minimum(
            instance.demandas[:, None], instance.capacidades
        ).ravel()
        self.custos = np.concatenate((instance.custos_transporte.ravel(), instance.custos_fixos))
        self.matriz_base = coo_matrix((
            np.concatenate((np.ones(2 * self.n_fluxos), -instance.capacidades)),
            (
                np.concatenate((arcos // facilidades, clientes + arcos % facilidades,
                                clientes + unidades)),
                np.concatenate((arcos, arcos, self.n_fluxos + unidades)),
            ),
        ), shape=(clientes + facilidades, self.n_base)).tocsc()
        self.lb = np.concatenate((instance.demandas, np.full(facilidades, -np.inf)))
        self.ub = np.concatenate((instance.demandas, np.zeros(facilidades)))
        capacidade_total = int(instance.capacidades.sum())
        demanda = int(instance.demandas.sum())
        self.abertura_min = (capacidade_total - instance.capacidades < demanda).astype(int)
        self.abertura_max = (instance.capacidades > 0).astype(int)
        self.z = {}
        self.cortes = set()

    def adicionar_conflitos(self, instance, x):
        for j, coluna in enumerate(x.T):
            atendidos = set(np.flatnonzero(coluna > TOLERANCIA).tolist())
            for i in atendidos:
                for k in instance.conflitos[i] & atendidos:
                    if i < k:
                        self.cortes.add((j, i, k))
                        for cliente in (i, k):
                            arco = cliente * instance.J + j
                            if arco not in self.z:
                                self.z[arco] = self.n_base + len(self.z)

    def restricoes(self):
        if not self.cortes:
            return LinearConstraint(self.matriz_base, self.lb, self.ub)

        n_variaveis = self.n_base + len(self.z)
        linhas, colunas, valores, ub = [], [], [], []
        for arco, indicador in self.z.items():
            linhas.extend((len(ub),) * 2)
            colunas.extend((arco, indicador))
            valores.extend((1, -self.limites_fluxo[arco]))
            ub.append(0)
        facilidades = self.forma[1]
        for j, i, k in sorted(self.cortes):
            linhas.extend((len(ub),) * 3)
            colunas.extend((self.z[i * facilidades + j], self.z[k * facilidades + j],
                            self.n_fluxos + j))
            valores.extend((1, 1, -1))
            ub.append(0)
        cortes = coo_matrix((valores, (linhas, colunas)), shape=(len(ub), n_variaveis)).tocsc()
        zeros = coo_matrix((self.matriz_base.shape[0], len(self.z)))
        original = hstack((self.matriz_base, zeros), format="csc")
        return [
            LinearConstraint(original, self.lb, self.ub),
            LinearConstraint(cortes, -np.inf, ub),
        ]

    def resolver(self, prazo, log, resolver_milp=milp):
        n_z = len(self.z)
        binarios = self.forma[1] + n_z
        restricoes = self.restricoes()
        custo = np.pad(self.custos, (0, n_z))
        integridade = np.concatenate((np.zeros(self.n_fluxos, dtype=np.uint8),
                                     np.ones(binarios, dtype=np.uint8)))
        lb = np.concatenate((np.zeros(self.n_fluxos), self.abertura_min, np.zeros(n_z)))
        ub = np.concatenate((self.limites_fluxo, self.abertura_max, np.ones(n_z)))
        opcoes = {"disp": log, "mip_rel_gap": 0.0}
        if math.isfinite(prazo):
            restante = prazo - perf_counter()
            if restante <= 0:
                return None
            opcoes["time_limit"] = restante
        return resolver_milp(custo, integrality=integridade, bounds=Bounds(lb, ub),
                    constraints=restricoes, options=opcoes)


def custo_validado(instance, x, y):
    x_int, y_int = np.rint(x).astype(int), np.rint(y).astype(int)
    if not base.validar_solucao(instance, x_int, y_int, detalhar=False):
        return None
    return base.custo_solucao(instance, x_int, y_int, exigir_viavel=False)[0]


def recuperar_fluxo_inteiro(instance, x, y, prazo):
    """Resolve o transporte no suporte livre de conflitos com y fixo.

    Para capacidades e demandas inteiras, a matriz de transporte é
    totalmente unimodular. O simplex devolve uma solução básica inteira,
    que ainda passa pelo validador antes de registrar o custo.
    """
    i, j = np.nonzero(x > TOLERANCIA)
    if not len(i):
        return None
    arcos = np.arange(len(i))
    forma = instance.I + instance.J, len(i)
    A = coo_matrix((np.ones(2 * len(i)),
                    (np.concatenate((i, instance.I + j)), np.tile(arcos, 2))),
                   shape=forma).tocsr()
    y = np.rint(y).astype(int)
    opcoes = {}
    if math.isfinite(prazo):
        restante = prazo - perf_counter()
        if restante <= 0:
            return None
        opcoes["time_limit"] = restante
    resultado = linprog(
        instance.custos_transporte[i, j], A_eq=A[:instance.I], b_eq=instance.demandas,
        A_ub=A[instance.I:], b_ub=instance.capacidades * y, method="highs-ds", options=opcoes,
    )
    if not resultado.success:
        return None
    transporte = np.zeros(x.shape)
    transporte[i, j] = resultado.x
    return custo_validado(instance, transporte, y)


def resolveu_otimo(viavel, limite):
    # Os custos originais são inteiros. Uma diferença inferior a uma
    # unidade exclui soluções inteiras melhores, dentro da tolerância.
    return viavel is not None and -1e-5 <= viavel - limite < 1 - 1e-5


def resolver_instancia(instance, segundos, log=False, *, resolver_milp=milp):
    inicio = perf_counter()
    prazo = inicio + segundos if segundos else math.inf
    inferior = limite_analitico(instance)
    viavel = viavel_gulosa(instance)
    chamadas = cortes = 0
    status = "OTIMO" if resolveu_otimo(viavel, inferior) else "LIMITE_TEMPO"
    if status != "OTIMO" and perf_counter() < prazo:
        modelo = RelaxacaoCFLP(instance)
        while perf_counter() < prazo:
            resultado = modelo.resolver(prazo, log, resolver_milp)
            if resultado is None:
                break
            chamadas += 1
            dual = resultado.get("mip_dual_bound")
            if dual is not None and math.isfinite(dual):
                inferior = max(inferior, float(dual))
            if resultado.status == 0 and resultado.fun is not None:
                inferior = max(inferior, float(resultado.fun))
            if resolveu_otimo(viavel, inferior):
                status = "OTIMO"
                break
            if resultado.status == 2:
                if viavel is not None:
                    raise RuntimeError("O MILP informou inviabilidade apesar de uma solução validada.")
                status, inferior = "INVIAVEL", None
                break
            if resultado.x is None:
                status = "LIMITE_TEMPO" if resultado.status == 1 else "SEM_CERTIFICADO"
                break

            x = resultado.x[:modelo.n_fluxos].reshape(modelo.forma)
            y = resultado.x[modelo.n_fluxos:modelo.n_base]
            valor = custo_validado(instance, x, y)
            if valor is not None:
                viavel = valor if viavel is None else min(viavel, valor)
                if resolveu_otimo(viavel, inferior):
                    status = "OTIMO"
                    break
            if resultado.status != 0:
                status = "LIMITE_TEMPO" if resultado.status == 1 else "SEM_CERTIFICADO"
                break

            anteriores = len(modelo.cortes)
            modelo.adicionar_conflitos(instance, x)
            cortes = len(modelo.cortes)
            if cortes == anteriores:
                fluxo = recuperar_fluxo_inteiro(instance, x, y, prazo)
                if fluxo is not None:
                    viavel = fluxo if viavel is None else min(viavel, fluxo)
                if resolveu_otimo(viavel, inferior):
                    status = "OTIMO"
                elif perf_counter() < prazo:
                    status = "SEM_CERTIFICADO"
                break

    if status == "OTIMO":
        inferior = float(viavel)
    elif viavel is not None and inferior is not None and inferior > viavel + 1e-5:
        raise RuntimeError("O limite inferior superou o custo de uma solução validada.")
    return {
        "Status": status, "Otimo": viavel if status == "OTIMO" else None,
        "ViavelValidadoNoScript": viavel, "LimiteInferior": inferior,
        "Tempo_s": round(perf_counter() - inicio, 3), "ChamadasMILP": chamadas,
        "CortesConflito": cortes,
    }


def linha_csv(nome, resultado, referencia):
    mh, origem_mh = referencia
    viavel = resultado["ViavelValidadoNoScript"]
    if mh is not None and (viavel is None or mh < viavel):
        melhor, origem = mh, origem_mh
    else:
        melhor, origem = viavel, "Solução validada pelo script" if viavel is not None else None

    inferior = resultado["LimiteInferior"]
    consistente = inferior is not None and melhor is not None and inferior <= melhor + 1e-5
    gap = (100 * max(0, melhor - inferior) / melhor if melhor else 0.0) if consistente else None
    if melhor is not None and inferior is not None and not consistente:
        print(f"{nome}: o custo registrado nas MHs é menor que o limite do solver; confira o CSV.", flush=True)
    return {
        "Inst": nome, **resultado, "MelhorCustoConhecido": melhor,
        "OrigemMelhorCusto": origem, "MelhorMH": mh, "GapComprovacaoPct": gap,
    }


def atualizar_mh(entrada, saida):
    referencias = melhores_mh()
    with entrada.open(newline="", encoding="utf-8-sig") as arquivo:
        leitor = csv.DictReader(arquivo)
        if tuple(leitor.fieldnames or ()) != CAMPOS:
            raise ValueError(f"Colunas inesperadas em {entrada}.")
        linhas = list(leitor)

    for linha in linhas:
        nome = linha["Inst"]
        mh, origem = referencias.get(nome, (None, None))
        if linha["MelhorMH"]:
            anterior = int(linha["MelhorMH"])
            if mh is None or anterior < mh:
                mh = anterior
                origem = (linha["OrigemMelhorCusto"] if linha["MelhorCustoConhecido"] == linha["MelhorMH"]
                          else "MH registrada na execução do SciPy")
        resultado = {
            "ViavelValidadoNoScript": int(linha["ViavelValidadoNoScript"]) if linha["ViavelValidadoNoScript"] else None,
            "LimiteInferior": float(linha["LimiteInferior"]) if linha["LimiteInferior"] else None,
        }
        atualizada = linha_csv(nome, resultado, (mh, origem))
        for campo in ("MelhorCustoConhecido", "OrigemMelhorCusto", "MelhorMH", "GapComprovacaoPct"):
            linha[campo] = atualizada[campo]
    base.gravar_csv(saida, CAMPOS, linhas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instancias", type=int, nargs="+", choices=TAMANHOS, metavar="J",
                        help="tamanhos escolhidos, ex.: 4 50 (padrão: as 14 instâncias)")
    parser.add_argument("--tempo", type=float, default=60, metavar="SEGUNDOS",
                        help="orçamento por instância, em segundos (padrão: 60; 0 sem limite; o HiGHS pode excedê-lo)")
    parser.add_argument("--saida", type=Path, help="caminho do CSV de resultados")
    parser.add_argument("--atualizar-mh", type=Path, metavar="CSV",
                        help="recalcula custo conhecido e gap em um CSV existente (saída padrão: sufixo _com_mh)")
    parser.add_argument("--log", action="store_true", help="exibe o progresso interno do HiGHS")
    args = parser.parse_args()
    if not math.isfinite(args.tempo) or args.tempo < 0:
        parser.error("--tempo precisa ser um número finito e não negativo.")
    if args.atualizar_mh is not None:
        entrada = args.atualizar_mh
        saida = args.saida or entrada.with_name(f"{entrada.stem}_com_mh.csv")
        if entrada.resolve() == saida.resolve():
            parser.error("Informe uma saída diferente do CSV original.")
        try:
            atualizar_mh(entrada, saida)
        except (OSError, ValueError) as erro:
            parser.error(str(erro))
        print(f"CSV atualizado: {saida.resolve()}", flush=True)
        return

    arquivos = caminhos_instancias()
    tamanhos = set(args.instancias or TAMANHOS)
    saida = args.saida or SAIDA
    linhas = []
    for j, caminho in arquivos:
        if j not in tamanhos:
            continue
        instance = base.load_instance_from_txt(caminho)
        if instance.J != j:
            raise ValueError(f"{caminho.name}: declaradas {instance.J} facilidades, esperadas {j}.")
        print(f"{caminho.stem} | {instance.J} facilidades | {instance.I} clientes", flush=True)
        resultado = resolver_instancia(instance, args.tempo, args.log)
        linha = linha_csv(caminho.stem, resultado, melhores_mh().get(caminho.stem, (None, None)))
        linhas.append(linha)
        base.gravar_csv(saida, CAMPOS, linhas)
        print(f"  {linha['Status']} | ótimo {linha['Otimo']} | melhor custo {linha['MelhorCustoConhecido']}"
              f" | limite inferior {linha['LimiteInferior']} | {linha['Tempo_s']:.3f} s",
              flush=True)
    print(f"CSV: {saida.resolve()}", flush=True)


if __name__ == "__main__":
    main()
