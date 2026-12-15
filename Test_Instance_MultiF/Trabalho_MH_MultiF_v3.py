"""V3 do CFLP com conflitos e comparativo com a V2.

A Gulosa e os componentes comuns vêm da V2. O GA é o algoritmo em
Python puro de Trabalho_MH_MultiF_GA. Os métodos GRASP combinam
os movimentos existentes com fechamento ou troca de facilidades.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import partial
from itertools import count
from math import exp
import multiprocessing as mp
import os
from pathlib import Path
import random
from statistics import mean, stdev

import Trabalho_MH_MultiF_v2 as v2
import Trabalho_MH_MultiF_GA as ga
import numpy as np

PASTA = Path(__file__).resolve().parent
PASTA_RESULTADOS = PASTA / "resultados_multif_cpu_v3"
PASTA_PLOTS = PASTA / "plots_multif_v3"
REFERENCIA_V2 = PASTA / "resultados_multif_cpu_v2" / "ajustado" / "resumo_multif.csv"
PERFIL = v2.PERFIS["ajustado"]
PROBABILIDADE_ABERTURA = 0.25
AMOSTRA_ORIGENS = 4
AMOSTRA_DESTINOS = 8
CAMPOS_MOVIMENTOS = ("AberturaPropostas", "AberturaViaveis", "AberturaAceitas")
CAMPOS_RODADAS = (*ga.CAMPOS_RODADAS, *CAMPOS_MOVIMENTOS)
CAMPOS_COMPARATIVO = (
    "Inst", "MH", "BIni_V2", "BIni_V3", "Best_V2", "Best_V3", "AvgV_V2", "AvgV_V3",
    "ReducaoAvgV_pct",
)


@dataclass
class Reparo:
    X: np.ndarray
    y: np.ndarray
    fechada: int
    destinos_afetados: set[int]


def reparar_fechamento(instance, X, y, cargas, origem, reposicao=None):
    """Fecha uma facilidade e realoca só as entregas que saíam dela."""
    abertas = y.copy()
    abertas[origem] = 0
    carga_removida = int(cargas[origem])
    if carga_removida == 0:
        return Reparo(X, abertas, origem, set())
    penalidades = np.zeros(instance.J)
    if reposicao is not None:
        abertas[reposicao] = 1
        penalidades[reposicao] = instance.custos_fixos[reposicao] / instance.capacidades[reposicao]

    residual = (instance.capacidades - cargas) * abertas
    if int(residual.sum()) < carga_removida:
        return None

    clientes = sorted(np.flatnonzero(X[:, origem]), key=lambda i: (
        -len(instance.indices_conflitos[i]), -X[i, origem], i
    ))
    candidato = X.copy()
    candidato[:, origem] = 0
    destinos_afetados = set()
    for i in clientes:
        falta = int(X[i, origem])
        destinos = np.flatnonzero(residual)
        conflitos = instance.indices_conflitos[i]
        if conflitos.size and destinos.size:
            permitido = ~np.any(candidato[np.ix_(conflitos, destinos)] > 0, axis=0)
            destinos = destinos[permitido]
        if int(residual[destinos].sum()) < falta:
            return None

        custo = instance.custos_transporte[i, destinos] + penalidades[destinos]
        ordem = np.lexsort((-residual[destinos], custo))
        for j in destinos[ordem]:
            quantidade = min(falta, int(residual[j]))
            candidato[i, j] += quantidade
            residual[j] -= quantidade
            falta -= quantidade
            destinos_afetados.add(int(j))
            penalidades[j] = 0
            if falta == 0:
                break

    if reposicao is not None and reposicao not in destinos_afetados:
        abertas[reposicao] = 0
    return Reparo(candidato, abertas, origem, destinos_afetados)


def escolher_reposicao(instance, X, y, origem, capacidade_restante, rng):
    fechadas = np.flatnonzero(
        (y == 0) & (instance.capacidades > 0)
        & (capacidade_restante + instance.capacidades >= instance.demandas.sum())
    ).tolist()
    if not fechadas:
        return None
    candidatas = rng.sample(fechadas, min(AMOSTRA_DESTINOS, len(fechadas)))
    clientes = np.flatnonzero(X[:, origem])
    pesos = X[clientes, origem]
    custo_transporte = pesos @ instance.custos_transporte[np.ix_(clientes, candidatas)]
    capacidade = instance.capacidades[candidatas]
    custo_fixo = instance.custos_fixos[candidatas]
    nota = custo_transporte / max(1, int(pesos.sum())) + custo_fixo / capacidade
    return candidatas[int(nota.argmin())]


def propor_abertura(instance, X, y, rng):
    ativas = np.flatnonzero(y).tolist()
    if not ativas:
        return None
    cargas = X.sum(axis=0)
    candidatas = rng.sample(ativas, min(AMOSTRA_ORIGENS, len(ativas)))
    origem = max(candidatas, key=lambda j: instance.custos_fixos[j] / max(1, int(cargas[j])))
    demanda = int(instance.demandas.sum())
    restante = int(instance.capacidades @ y) - int(instance.capacidades[origem])

    tentar_fechar = restante >= demanda
    # Combina fechamento puro e troca. Cada proposta tenta no máximo
    # duas reparações e testa a capacidade agregada antes de copiar X.
    if tentar_fechar and (cargas[origem] == 0 or rng.random() < 0.5):
        reparo = reparar_fechamento(instance, X, y, cargas, origem)
        if reparo is not None:
            return reparo
        tentar_fechar = False
    reposicao = escolher_reposicao(instance, X, y, origem, restante, rng)
    if reposicao is not None:
        reparo = reparar_fechamento(instance, X, y, cargas, origem, reposicao)
        if reparo is not None:
            return reparo
    if tentar_fechar:
        return reparar_fechamento(instance, X, y, cargas, origem)
    return None


def reparar_ligacoes(conflitos, ligacoes, reparo):
    """Preserva ligações existentes que são compatíveis com as novas entregas."""
    novas = list(ligacoes)
    novas[reparo.fechada] = frozenset()
    for j in reparo.destinos_afetados:
        requeridos = frozenset(np.flatnonzero(reparo.X[:, j]).tolist())
        proibidos = set().union(*(conflitos[i] for i in requeridos))
        novas[j] = requeridos | (ligacoes[j] - proibidos)
    return tuple(novas)


@dataclass
class Movimentos:
    propostas: int = 0
    viaveis: int = 0
    aceitas: int = 0

    def csv(self):
        return dict(zip(CAMPOS_MOVIMENTOS, (self.propostas, self.viaveis, self.aceitas)))


def tentar_abertura(instance, X, y, rng, movimentos):
    movimentos.propostas += 1
    return propor_abertura(instance, X, y, rng)


def vizinho_matricial(instance, X, y, rng, movimentos):
    tentou_abertura = rng.random() < PROBABILIDADE_ABERTURA
    if tentou_abertura:
        reparo = tentar_abertura(instance, X, y, rng, movimentos)
        if reparo is not None:
            return reparo.X, reparo.y, True

    vizinho = v2.vizinho_sa_cflp(instance, X, rng)
    if vizinho is not None:
        X_vizinho, y_vizinho = vizinho
        return X_vizinho, y_vizinho, False
    if not tentou_abertura:
        reparo = tentar_abertura(instance, X, y, rng, movimentos)
        if reparo is not None:
            return reparo.X, reparo.y, True
    return None


def grasp_sa_cflp(instance, seed, registro, *, movimentos, usar_sa=True, passos_sa=120,
                  temperatura_inicial=100.0, resfriamento=0.97):
    rng = random.Random(seed)
    abertura_gulosa = v2.facilidades_abertas_por_razao(instance)
    todas = np.ones(instance.J, dtype=int)
    for reinicio in count():
        ordem_clientes = list(range(instance.I))
        rng.shuffle(ordem_clientes)
        disponiveis = abertura_gulosa if reinicio % 2 == 0 else todas
        X = v2.tentativa_alocacao_gulosa(
            instance, disponiveis, ordem_clientes, rng, alpha=PERFIL.alpha_construcao,
            ratear_por_capacidade=PERFIL.ratear_por_capacidade,
        )
        if X is None:
            continue
        y = (X.sum(axis=0) > 0).astype(int)
        custo_atual = registro.avaliar(instance, X, y, inicial=True)
        temperatura = (PERFIL.temperatura_relativa_matriz * custo_atual) if usar_sa else temperatura_inicial
        for _ in range(passos_sa):
            if usar_sa and temperatura <= v2.TEMPERATURA_MINIMA_SA:
                break
            vizinho = vizinho_matricial(instance, X, y, rng, movimentos)
            if vizinho is None:
                break
            X_vizinho, y_vizinho, abertura = vizinho
            custo_vizinho = registro.avaliar(instance, X_vizinho, y_vizinho)
            movimentos.viaveis += abertura
            delta = custo_vizinho - custo_atual
            if delta < 0 or (usar_sa and (delta == 0 or rng.random() < exp(-delta / temperatura))):
                X, y, custo_atual = X_vizinho, y_vizinho, custo_vizinho
                movimentos.aceitas += abertura
            if usar_sa:
                temperatura *= resfriamento


def grasp_cflp(instance, seed, registro, *, movimentos):
    grasp_sa_cflp(instance, seed, registro, movimentos=movimentos, usar_sa=False)


def grasp_sa_grafos(instance, seed, registro, *, movimentos, usar_sa=True, passos_sa=80,
                    temperatura_inicial=100.0, resfriamento=0.97, ao_avaliar=None):
    rng = random.Random(seed)
    conflitos = v2.criar_grafo_conflitos(instance)
    clientes = np.flatnonzero(instance.demandas).tolist()
    abertura_gulosa = v2.facilidades_abertas_por_razao(instance)
    todas = np.ones(instance.J, dtype=int)
    for reinicio in count():
        disponiveis = abertura_gulosa if reinicio % 2 == 0 else todas
        ligacoes = v2.construir_ligacoes_grasp(instance, conflitos, disponiveis, clientes, PERFIL, rng)
        if ligacoes is None:
            continue
        resultado = v2.resolver_rede_transporte(instance, conflitos, ligacoes)
        if resultado is None:
            continue
        X, y, custo = resultado
        custo_atual = registro.registrar(custo, inicial=True)
        if ao_avaliar is not None:
            ao_avaliar(custo_atual, ligacoes)
        temperatura = temperatura_inicial
        for _ in range(passos_sa):
            if temperatura <= v2.TEMPERATURA_MINIMA_SA or not clientes:
                break
            nova_ligacao = None
            abertura = False
            if rng.random() < PROBABILIDADE_ABERTURA:
                reparo = tentar_abertura(instance, X, y, rng, movimentos)
                if reparo is not None:
                    nova_ligacao = reparar_ligacoes(conflitos, ligacoes, reparo)
                    abertura = True
            if nova_ligacao is None:
                nova_ligacao = v2.propor_ligacoes_sa(instance, conflitos, ligacoes, clientes, rng)
            if nova_ligacao is not None:
                resultado = v2.resolver_rede_transporte(instance, conflitos, nova_ligacao)
                if resultado is not None:
                    X_vizinho, y_vizinho, custo = resultado
                    custo_vizinho = registro.registrar(custo)
                    if ao_avaliar is not None:
                        ao_avaliar(custo_vizinho, nova_ligacao)
                    movimentos.viaveis += abertura
                    delta = custo_vizinho - custo_atual
                    if delta < 0 or (usar_sa and (delta == 0 or rng.random() < exp(-delta / temperatura))):
                        X, y, custo_atual, ligacoes = X_vizinho, y_vizinho, custo_vizinho, nova_ligacao
                        movimentos.aceitas += abertura
            temperatura *= resfriamento


def grasp_grafos(instance, seed, registro, *, movimentos):
    grasp_sa_grafos(instance, seed, registro, movimentos=movimentos, usar_sa=False)


METODOS = {
    "Gulosa": v2.executar_gulosa_cflp,
    "GRASP": grasp_cflp,
    "GRASP + SA": grasp_sa_cflp,
    "GRASP + SA com grafos": grasp_sa_grafos,
    "GA": ga.algoritmo_genetico,
    "GRASP com grafos": grasp_grafos,
}
METODOS_ABERTURA = ("GRASP", "GRASP + SA", "GRASP com grafos", "GRASP + SA com grafos")


def localizar_instancias(zip_fornecido):
    def arquivos_em(pasta):
        return [(j, pasta / f"{ga.nome_instancia(j)}.txt") for j in ga.TAMANHOS]

    cache = PASTA / "instancias_multif_v3" / ga.ID_INSTANCIAS
    if zip_fornecido is None:
        for pasta in (v2.PASTA_INSTANCIAS, PASTA / "instancias_multif" / ga.ID_INSTANCIAS, cache):
            arquivos = arquivos_em(pasta)
            if all(caminho.is_file() for _, caminho in arquivos):
                return arquivos
    with v2.bloquear(cache.parent / ".instancias.lock", aguardar=True):
        return v2.preparar_instancias(zip_fornecido or v2.ARQUIVO_ZIP, destino=cache)


_instancia = None
_chave_instancia = None


def executar_tarefa(tarefa):
    global _instancia, _chave_instancia
    tamanho, caminho, nome, seed = tarefa
    ga_puro = nome == "GA"
    chave = caminho, ga_puro
    if chave != _chave_instancia:
        if ga_puro:
            _instancia = ga.interpretar_instancia(caminho.read_text(encoding="utf-8-sig"), tamanho)
        else:
            _instancia = v2.load_instance_from_txt(caminho)
        if _instancia.J != tamanho:
            raise ValueError(f"{caminho.name}: quantidade de facilidades incorreta.")
        _chave_instancia = chave

    contagens = {}
    if ga_puro:
        resultado = ga.executar_rodada(_instancia, seed, tamanho)
    else:
        metodo = METODOS[nome]
        movimentos = Movimentos()
        if nome in METODOS_ABERTURA:
            metodo = partial(metodo, movimentos=movimentos)
        resultado = v2.executar_rodada(metodo, _instancia, seed, tamanho)
        if nome in METODOS_ABERTURA:
            contagens = movimentos.csv()
    return {"Inst": caminho.stem, "MH": nome, "Semente": seed, "Limite_s": tamanho,
            **resultado, **contagens}


def ler_rodadas(caminho):
    rodadas = {}
    if not caminho.is_file():
        return rodadas
    campos, linhas = ga.ler_csv(caminho)
    if tuple(campos or ()) != CAMPOS_RODADAS:
        raise ValueError(f"Colunas de rodadas incompatíveis em {caminho}.")
    limites = {ga.nome_instancia(j): j for j in ga.TAMANHOS}
    for linha in linhas:
        for campo in ("Semente", "Limite_s", "Ini", "Best", "Avaliacoes", *CAMPOS_MOVIMENTOS):
            linha[campo] = int(linha[campo]) if linha[campo] else None
        linha["Tempo_s"] = float(linha["Tempo_s"])
        chave = linha["Inst"], linha["MH"], linha["Semente"]
        if (chave in rodadas or limites.get(chave[0]) != linha["Limite_s"] or chave[1] not in METODOS
                or chave[2] not in ga.SEMENTES):
            raise ValueError(f"Rodada incompatível ou duplicada: {chave}.")
        rodadas[chave] = linha
    return rodadas


def resumir_rodadas(rodadas, arquivos):
    resumo = []
    for _, arquivo in arquivos:
        for metodo in METODOS:
            linhas = [rodadas[chave] for semente in ga.SEMENTES
                      if (chave := (arquivo.stem, metodo, semente)) in rodadas]
            viaveis = [linha for linha in linhas if linha["Best"] is not None]
            completo = len(linhas) == len(ga.SEMENTES)
            metricas = dict.fromkeys(("BIni", "Best", "Gap", "Max", "AvgV", "StdV"))
            if len(viaveis) == len(ga.SEMENTES):
                custos = [linha["Best"] for linha in viaveis]
                bini = min(linha["Ini"] for linha in viaveis)
                best = min(custos)
                metricas.update(BIni=bini, Best=best, Gap=100 * (bini - best) / best if best else None,
                                Max=max(custos), AvgV=mean(custos), StdV=stdev(custos))
            resumo.append({
                "Inst": arquivo.stem, "MH": metodo, **metricas,
                "AvgT": mean(linha["Tempo_s"] for linha in linhas) if completo else None,
                "Rodadas": len(linhas), "Viáveis": len(viaveis),
            })
    return resumo


def comparar_resumos(resumo, caminho_v2):
    if not caminho_v2.is_file():
        print(f"Resumo da V2 indisponível em {caminho_v2}.")
        return []
    _, referencia = ga.ler_csv(caminho_v2)
    completas = {(r["Inst"], r["MH"]): r for r in referencia if r["Rodadas"] == r["Viáveis"] == "10"}
    linhas = []
    for r in resumo:
        antes = completas.get((r["Inst"], r["MH"]))
        if antes is None or r["Rodadas"] != 10 or r["Viáveis"] != 10:
            continue
        media_v2, media_v3 = float(antes["AvgV"]), float(r["AvgV"])
        linhas.append({
            "Inst": r["Inst"], "MH": r["MH"],
            "BIni_V2": int(antes["BIni"]), "BIni_V3": r["BIni"],
            "Best_V2": int(antes["Best"]), "Best_V3": r["Best"],
            "AvgV_V2": media_v2, "AvgV_V3": media_v3,
            "ReducaoAvgV_pct": 100 * (media_v2 - media_v3) / media_v2 if media_v2 else None,
        })
    return linhas


def grade_plot(titulo, subtitulo, dados, metodos, destino, rodape):
    if not dados:
        return
    nomes = [ga.nome_instancia(j) for j in ga.TAMANHOS
             if any((ga.nome_instancia(j), metodo) in dados for metodo in metodos)]
    grafico = ga.Grafico(1230, 171 + 56 * len(metodos), titulo, subtitulo)
    largura = (1197 - 222) / len(nomes)
    for coluna, nome in enumerate(nomes):
        x = 222 + largura * coluna + largura / 2
        grafico.texto(x, 104, nome.replace("Instancia", ""), ancora="middle", tamanho=11)
    for linha, metodo in enumerate(metodos):
        y = 119 + 56 * linha
        grafico.texto(208, y + 31, metodo, ancora="end", tamanho=12)
        for coluna, nome in enumerate(nomes):
            x = 222 + largura * coluna
            rotulo, cor = dados.get((nome, metodo), ("—", "#f1f3f5"))
            grafico.retangulo(x, y, largura - 3, 50, cor)
            grafico.texto(x + (largura - 3) / 2, y + 31, rotulo, ancora="middle", tamanho=11)
    grafico.texto(222, 150 + 56 * len(metodos), rodape, estilo="muted")
    grafico.salvar(destino)


def plotar_comparativo(comparativo, pasta):
    dados = {}
    for linha in comparativo:
        reducao = linha["ReducaoAvgV_pct"]
        if reducao is None:
            continue
        if round(reducao, 1) == 0:
            cor = "#e9eef4"
        elif reducao > 0:
            cor = "#9edbc5" if reducao >= 10 else "#d9f1e8"
        else:
            cor = "#f2bd8e" if reducao <= -10 else "#f9e6d5"
        dados[linha["Inst"], linha["MH"]] = ga.percentual(reducao), cor
    grade_plot(
        "Custo médio da V3 em relação à V2",
        "Cada célula compara dez rodadas viáveis de cada versão, com o mesmo limite de tempo.",
        dados, tuple(v2.METODOS), pasta / "01_reducao_avgv_v3_vs_v2.svg",
        "Redução positiva indica custo médio menor com a V3.",
    )


def plotar_aberturas(rodadas, pasta):
    contagens = {}
    for (inst, metodo, _), linha in rodadas.items():
        if metodo not in METODOS_ABERTURA:
            continue
        totais = contagens.setdefault((inst, metodo), [0, 0, 0])
        for i, campo in enumerate(CAMPOS_MOVIMENTOS):
            totais[i] += int(linha[campo] or 0)
    dados = {}
    for chave, (propostas, viaveis, aceitas) in contagens.items():
        cor = "#d9f1e8" if aceitas else "#e9eef4"
        texto = f"{100 * aceitas / propostas:.1f}%".replace(".", ",") if propostas else "—"
        dados[chave] = (texto, cor)
    grade_plot(
        "Aceitação dos movimentos sobre facilidades",
        "Percentual de propostas de fechamento ou troca que foram aceitas nas rodadas gravadas.",
        dados, METODOS_ABERTURA, pasta / "02_movimentos_abertura.svg",
        "Os quatro métodos GRASP usam esta vizinhança.",
    )


def salvar_resumos(rodadas, arquivos, resultados, plots, referencia):
    resumo = resumir_rodadas(rodadas, arquivos)
    comparativo = comparar_resumos(resumo, referencia)
    v2.gravar_csv(resultados / "resumo_multif.csv", v2.CAMPOS_RESUMO, resumo)
    v2.gravar_csv(resultados / "comparativo_v2_v3.csv", CAMPOS_COMPARATIVO, comparativo)
    plotar_comparativo(comparativo, plots)
    plotar_aberturas(rodadas, plots)
    print(f"Resultados: {resultados} | gráficos: {plots} | grupos completos comparados: {len(comparativo)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processos", type=int, metavar="N", help="processos paralelos (padrão: até 8)")
    parser.add_argument("--instancias", type=int, nargs="+", choices=ga.TAMANHOS, metavar="J")
    parser.add_argument("--metodos", choices=tuple(METODOS), nargs="+", metavar="METODO")
    parser.add_argument("--sementes", type=int, choices=ga.SEMENTES, nargs="+", metavar="SEMENTE")
    parser.add_argument("--saida", type=Path, default=PASTA_RESULTADOS, help="diretório dos CSVs")
    parser.add_argument("--plots", type=Path, default=PASTA_PLOTS, help="diretório dos SVGs")
    parser.add_argument("--v2", type=Path, default=REFERENCIA_V2, help="CSV de resumo da V2 ajustada")
    parser.add_argument("--zip", type=Path, help="ZIP de instâncias para usar em vez do conjunto local")
    parser.add_argument("--somente-plots", action="store_true", help="atualiza tabelas e figuras sem executar rodadas")
    args = parser.parse_args()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    processos = args.processos if args.processos is not None else min(8, cpus)
    if not 1 <= processos <= cpus:
        parser.error(f"Use entre 1 e {cpus} processos disponíveis.")
    args.plots.mkdir(parents=True, exist_ok=True)
    caminho_rodadas = args.saida / "rodadas_multif.csv"

    with v2.bloquear(args.saida / ".experimento.lock"):
        rodadas = ler_rodadas(caminho_rodadas)
        if args.somente_plots:
            if not rodadas:
                parser.error(f"Nenhuma rodada gravada em {caminho_rodadas}.")
            arquivos = [(j, Path(ga.nome_instancia(j))) for j in ga.TAMANHOS]
            salvar_resumos(rodadas, arquivos, args.saida, args.plots, args.v2)
            return 0
        arquivos = localizar_instancias(args.zip)
        selecao = set(args.instancias or ga.TAMANHOS)
        metodos = tuple(dict.fromkeys(args.metodos or METODOS))
        sementes = tuple(dict.fromkeys(args.sementes or ga.SEMENTES))
        tarefas = [
            (j, caminho, nome, seed) for j, caminho in reversed(arquivos) if j in selecao
            for nome in metodos for seed in sementes if (caminho.stem, nome, seed) not in rodadas
        ]

        if tarefas:
            processos = min(processos, len(tarefas))
            print(f"{len(tarefas)} rodadas pendentes | {processos} processos", flush=True)
            try:
                contexto = mp.get_context("spawn")
                with contexto.Pool(processos, initializer=v2.configurar_processo) as pool:
                    for n, linha in enumerate(pool.imap_unordered(executar_tarefa, tarefas, chunksize=1), 1):
                        rodadas[linha["Inst"], linha["MH"], linha["Semente"]] = linha
                        v2.gravar_csv(caminho_rodadas, CAMPOS_RODADAS, rodadas.values())
                        print(f"[{n}/{len(tarefas)}] {linha['Inst']} | {linha['MH']} | "
                              f"semente {linha['Semente']} | Best {linha['Best']} | {linha['Tempo_s']:.2f} s",
                              flush=True)
            except KeyboardInterrupt:
                salvar_resumos(rodadas, arquivos, args.saida, args.plots, args.v2)
                print("Execução interrompida. Repita o comando para retomar.")
                return 130
        else:
            print("Nenhuma rodada pendente para a seleção.")
        salvar_resumos(rodadas, arquivos, args.saida, args.plots, args.v2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
