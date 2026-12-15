"""GA para o CFLP com conflitos, implementado em Python puro.

Usa apenas a biblioteca padrão para infraestrutura. Cada semente roda em
um processo, com limite de tempo igual ao número de facilidades. A busca
passa de exploração para intensificação conforme o tempo é consumido.
"""

from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
import csv
from dataclasses import dataclass, field
import fcntl
from html import escape
from itertools import count
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import signal
from time import perf_counter
from zipfile import ZipFile

PASTA = Path(__file__).resolve().parent
V2 = PASTA / "resultados_multif_cpu_v2" / "ajustado" / "rodadas_multif.csv"
TAMANHOS = (4, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000)
SEMENTES = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
ID_INSTANCIAS = "1eoLBOVV0XwibN_YtHM27q0jbuCa9NT7x"
TAMANHO_POPULACAO = 32
BONUS_PREFERENCIA = 4.0
N_PREFERENCIAS = 12
CAMPOS_RODADAS = (
    "Inst", "MH", "Semente", "Limite_s", "Ini", "Best", "Tempo_s", "Avaliacoes",
    "Tentativas", "Inviaveis", "Geracoes", "GeracoesExploracao", "GeracoesTransicao",
    "GeracoesIntensificacao", "FaseBest", "TempoInicial_s", "FixoBest",
    "TransporteBest", "AbertasBest",
)
CAMPOS_RESUMO = ("Inst", "MH", "BIni", "Best", "Gap", "Max", "AvgV", "StdV", "AvgT",
                 "Rodadas", "Viáveis")
CAMPOS_COMPARACAO = (
    "Inst", "SementesPareadas", "BIni_V2", "BIni_GA", "Best_V2", "Best_GA",
    "AvgV_V2", "AvgV_GA", "ReducaoAvgV_pct", "Melhorou", "Empatou", "Piorou",
)


def nome_instancia(tamanho):
    return "toy" if tamanho == 4 else f"InstanciaI_{tamanho}"


def rotulo_instancia(tamanho):
    return "toy" if tamanho == 4 else f"I_{tamanho}"


@dataclass
class Instancia:
    capacidades: tuple
    fixos: tuple
    demandas: tuple
    transporte: tuple
    conflitos: tuple

    @property
    def I(self):
        return len(self.demandas)

    @property
    def J(self):
        return len(self.capacidades)


def carregar_instancia(tamanho, arquivo_zip=None):
    nome = f"{nome_instancia(tamanho)}.txt"
    if arquivo_zip is None:
        for pasta in ("instancias_multif", "instancias_multif_v2"):
            caminho = PASTA / pasta / ID_INSTANCIAS / nome
            if caminho.is_file():
                return interpretar_instancia(caminho.read_text(encoding="utf-8-sig"), tamanho)
        arquivo_zip = PASTA / "Instances_MH.zip"
    with ZipFile(arquivo_zip) as pacote:
        membros = [
            info for info in pacote.infolist()
            if Path(info.filename).name == nome and "__MACOSX" not in Path(info.filename).parts
        ]
        if len(membros) != 1:
            raise ValueError(f"Esperado um arquivo {nome} no ZIP, encontrados {len(membros)}.")
        return interpretar_instancia(pacote.read(membros[0]).decode("utf-8-sig"), tamanho)


def interpretar_instancia(texto, tamanho):
    def campo(nome, formato):
        encontrado = re.search(rf"\b{nome}\s*=\s*{formato}\s*;", texto, flags=re.DOTALL)
        if encontrado is None:
            raise ValueError(f"Campo ausente ou inválido: {nome}.")
        return encontrado.group(1).strip()

    def vetor(nome):
        return tuple(map(int, campo(nome, r"\[(.*?)\]").split(",")))

    def matriz(nome):
        bruto = campo(nome, r"\[(.*?)\]")
        if bruto and not (bruto.startswith("|") and bruto.endswith("|")):
            raise ValueError(f"Matriz fora do formato esperado: {nome}.")
        return tuple(tuple(map(int, linha.split(","))) for linha in bruto.strip("|").split("|")
                     if linha.strip())

    n_facilidades = int(campo("Facilidades", r"(\d+)"))
    n_clientes = int(campo("Clientes", r"(\d+)"))
    n_conflitos = int(campo("Conflitos", r"(\d+)"))
    capacidades, fixos, demandas = (vetor(nome) for nome in ("Capacidades", "CustosFixos", "Demandas"))
    transporte, pares = (matriz(nome) for nome in ("CustosTransporte", "ParesConflitantes"))
    if (n_facilidades != tamanho or n_clientes < 1 or len(capacidades) != tamanho
            or len(fixos) != tamanho or len(demandas) != n_clientes or len(transporte) != n_clientes
            or any(len(linha) != tamanho for linha in transporte) or len(pares) != n_conflitos):
        raise ValueError(f"Dimensões inconsistentes na instância de {tamanho} facilidades.")
    if min(*capacidades, *fixos, *demandas) < 0 or any(min(linha) < 0 for linha in transporte):
        raise ValueError("Custos, capacidades e demandas devem ser não negativos.")
    if sum(capacidades) < sum(demandas):
        raise ValueError("Capacidade agregada insuficiente.")

    conflitos = [0] * n_clientes
    for a, b in pares:
        if not (1 <= a <= n_clientes and 1 <= b <= n_clientes and a != b):
            raise ValueError(f"Par conflitante inválido: {(a, b)}.")
        conflitos[a - 1] |= 1 << (b - 1)
        conflitos[b - 1] |= 1 << (a - 1)
    return Instancia(capacidades, fixos, demandas, transporte, tuple(conflitos))


@dataclass(frozen=True)
class Fase:
    nome: str
    ate_fracao: float
    torneio: int
    imigrantes: float
    mutacao_ordem: float
    mutacao_preferencias: float
    janela: int
    max_clientes_mutados: int


FASES = (
    Fase("Exploração", 0.35, 2, 0.22, 0.55, 0.85, 12, 12),
    Fase("Transição", 0.75, 3, 0.10, 0.35, 0.70, 8, 6),
    Fase("Intensificação", 1.0, 5, 0.03, 0.20, 0.55, 4, 2),
)


def indice_fase(fracao):
    for i, fase in enumerate(FASES[:-1]):
        if fracao < fase.ate_fracao:
            return i
    return len(FASES) - 1


@dataclass(frozen=True)
class Cromossomo:
    ordem: tuple
    favoritas: tuple


@dataclass
class Solucao:
    alocacoes: list
    fixo: int
    transporte: int
    abertas: int

    @property
    def custo(self):
        return self.fixo + self.transporte


class Decodificador:
    def __init__(self, instancia):
        self.instancia = instancia
        self.bits = tuple(1 << i for i in range(instancia.I))
        self.ordem_prioritaria = tuple(sorted(range(instancia.I), key=lambda i: (
            -instancia.conflitos[i].bit_count(), -instancia.demandas[i], i
        )))
        self.rateios = tuple(f / c if c else math.inf for f, c in zip(instancia.fixos, instancia.capacidades))
        ativas = [j for j, capacidade in enumerate(instancia.capacidades) if capacidade]
        tipo = "H" if instancia.J <= 65536 else "I"
        self.por_transporte, self.por_abertura = [], []
        rateios = self.rateios
        for custos in instancia.transporte:
            self.por_transporte.append(array(tipo, sorted(ativas, key=custos.__getitem__)))
            self.por_abertura.append(array(tipo, sorted(ativas, key=lambda j: custos[j] + rateios[j])))

    def decodificar(self, cromossomo):
        inst = self.instancia
        residuais = list(inst.capacidades)
        bloqueados = [0] * inst.J
        usadas = bytearray(inst.J)
        alocacoes = [[] for _ in inst.demandas]
        fixo = transporte = abertas = 0
        rateios = self.rateios

        for i in cromossomo.ordem:
            falta = inst.demandas[i]
            custos = inst.transporte[i]
            bit, mascara = self.bits[i], inst.conflitos[i]
            favorita = cromossomo.favoritas[i]
            while falta:
                # A primeira elegível na ordem de abertura minimiza a pontuação
                # entre as fechadas. As já usadas podem ter custo marginal menor.
                for j in self.por_abertura[i]:
                    if residuais[j] and not bloqueados[j] & bit:
                        melhor = j
                        nota = custos[j] + (0 if usadas[j] else rateios[j])
                        break
                else:
                    return None

                if abertas:
                    for j in self.por_transporte[i]:
                        if custos[j] >= nota:
                            break
                        if usadas[j] and residuais[j] and not bloqueados[j] & bit:
                            melhor, nota = j, custos[j]
                            break

                if favorita >= 0 and residuais[favorita] and not bloqueados[favorita] & bit:
                    nota_favorita = custos[favorita] + (0 if usadas[favorita] else rateios[favorita])
                    if nota_favorita - BONUS_PREFERENCIA < nota:
                        melhor = favorita

                quantidade = min(falta, residuais[melhor])
                falta -= quantidade
                residuais[melhor] -= quantidade
                bloqueados[melhor] |= mascara
                alocacoes[i].append((melhor, quantidade))
                transporte += quantidade * custos[melhor]
                if not usadas[melhor]:
                    usadas[melhor] = 1
                    fixo += inst.fixos[melhor]
                    abertas += 1

        return Solucao(alocacoes, fixo, transporte, abertas)


def validar_solucao(instancia, solucao):
    cargas = [0] * instancia.J
    atendidos = [0] * instancia.J
    transporte = 0
    if len(solucao.alocacoes) != instancia.I:
        raise ValueError("Quantidade de clientes incompatível.")
    for i, lista in enumerate(solucao.alocacoes):
        if sum(q for _, q in lista) != instancia.demandas[i]:
            raise ValueError(f"Demanda incorreta para cliente {i + 1}.")
        for j, quantidade in lista:
            if not 0 <= j < instancia.J or not isinstance(quantidade, int) or quantidade <= 0:
                raise ValueError("Entrega inválida.")
            if atendidos[j] & instancia.conflitos[i]:
                raise ValueError(f"Conflito na facilidade {j + 1}.")
            atendidos[j] |= 1 << i
            cargas[j] += quantidade
            transporte += quantidade * instancia.transporte[i][j]
    if any(carga > capacidade for carga, capacidade in zip(cargas, instancia.capacidades)):
        raise ValueError("Capacidade ultrapassada.")
    fixo = sum(custo for j, custo in enumerate(instancia.fixos) if cargas[j])
    if (fixo, transporte, sum(carga > 0 for carga in cargas)) != (
        solucao.fixo, solucao.transporte, solucao.abertas
    ):
        raise ValueError("Custo ou abertura incompatível com as entregas.")


def favorita_aleatoria(decodificador, cliente, rng, janela):
    preferencias = (decodificador.por_abertura if rng.random() < 0.75 else decodificador.por_transporte)
    candidatas = preferencias[cliente]
    if not candidatas:
        return -1
    return candidatas[rng.randrange(min(janela, len(candidatas)))]


def gerar_cromossomo(decodificador, rng, tentativa, janela=N_PREFERENCIAS):
    n = decodificador.instancia.I
    if tentativa == 0:
        return Cromossomo(decodificador.ordem_prioritaria, (-1,) * n)
    if tentativa % 3 == 0:
        inst = decodificador.instancia
        ordem = sorted(range(n), key=lambda i: (-inst.conflitos[i].bit_count(), rng.random()))
    else:
        ordem = list(range(n))
        rng.shuffle(ordem)
    favoritas = tuple(favorita_aleatoria(decodificador, i, rng, janela) for i in range(n))
    return Cromossomo(tuple(ordem), favoritas)


def cruzar(pai, mae, rng):
    if len(pai.ordem) == 1:
        return rng.choice((pai, mae))
    corte = rng.randrange(1, len(pai.ordem))
    prefixo = pai.ordem[:corte]
    usados = set(prefixo)
    escolha = rng.getrandbits(len(pai.favoritas))
    favoritas = tuple(a if escolha >> i & 1 else b
                      for i, (a, b) in enumerate(zip(pai.favoritas, mae.favoritas)))
    return Cromossomo(prefixo + tuple(i for i in mae.ordem if i not in usados), favoritas)


def mutar(cromossomo, decodificador, rng, fase, estagnacao):
    n = len(cromossomo.ordem)
    ordem, favoritas = cromossomo.ordem, cromossomo.favoritas
    if n > 1 and rng.random() < fase.mutacao_ordem:
        a, b = rng.sample(range(n), 2)
        lista = list(ordem)
        lista[a], lista[b] = lista[b], lista[a]
        ordem = tuple(lista)
    if rng.random() < fase.mutacao_preferencias:
        # Na fase final, a mutação concentra-se nas primeiras alternativas
        # de poucos clientes. Nas fases anteriores, a janela é mais ampla.
        quantidade = min(n, fase.max_clientes_mutados, max(1, n // 125) + estagnacao // 20)
        lista = list(favoritas)
        for i in rng.sample(range(n), quantidade):
            lista[i] = favorita_aleatoria(decodificador, i, rng, fase.janela)
        favoritas = tuple(lista)
    return Cromossomo(ordem, favoritas)


class FimRodada(Exception):
    pass


def encerrar_rodada(_sinal, _quadro):
    raise FimRodada


@dataclass
class Registro:
    inicio: float
    prazo: float
    valores: tuple[int | None, Solucao | None, int, str | None] = (None, None, 0, None)
    tentativas: int = 0
    inviaveis: int = 0
    geracoes_por_fase: list[int] = field(default_factory=lambda: [0] * len(FASES))
    fase_atual: str = "Inicial"
    tempo_inicial: float | None = None

    def avaliar(self, decodificador, cromossomo, *, inicial=False):
        self.tentativas += 1
        solucao = decodificador.decodificar(cromossomo)
        if solucao is None:
            self.inviaveis += 1
            return None
        custo = solucao.custo
        melhor_inicial, melhor, avaliacoes, fase_melhor = self.valores
        if melhor is None or custo < melhor.custo:
            validar_solucao(decodificador.instancia, solucao)
            melhor, fase_melhor = solucao, self.fase_atual
        if inicial and (melhor_inicial is None or custo < melhor_inicial):
            melhor_inicial = custo
        if perf_counter() >= self.prazo:
            raise FimRodada
        self.valores = melhor_inicial, melhor, avaliacoes + 1, fase_melhor
        return custo, cromossomo

    @property
    def melhor(self):
        return self.valores[1]


def algoritmo_genetico(instancia, semente, registro):
    rng = random.Random(semente)
    decodificador = Decodificador(instancia)
    populacao = []
    for tentativa in count():
        individuo = registro.avaliar(decodificador, gerar_cromossomo(decodificador, rng, tentativa), inicial=True)
        if individuo is not None:
            populacao.append(individuo)
            if len(populacao) == TAMANHO_POPULACAO:
                break
    registro.tempo_inicial = perf_counter() - registro.inicio

    def torneio(tamanho):
        return min(rng.sample(populacao, tamanho), key=lambda item: item[0])[1]

    estagnacao = 0
    duracao = registro.prazo - registro.inicio
    while True:
        fracao_consumida = (perf_counter() - registro.inicio) / duracao
        if fracao_consumida >= 1:
            raise FimRodada
        indice = indice_fase(fracao_consumida)
        fase = FASES[indice]
        registro.fase_atual = fase.nome
        melhor_anterior = registro.melhor.custo
        nova = [min(populacao, key=lambda item: item[0])]
        taxa_imigrantes = fase.imigrantes
        if indice < len(FASES) - 1 and estagnacao >= 25:
            taxa_imigrantes = min(0.30, taxa_imigrantes + 0.08)
        while len(nova) < TAMANHO_POPULACAO:
            if rng.random() < taxa_imigrantes:
                filho = gerar_cromossomo(decodificador, rng, rng.randrange(1, 4), fase.janela)
            else:
                filho = cruzar(torneio(fase.torneio), torneio(fase.torneio), rng)
                filho = mutar(filho, decodificador, rng, fase, estagnacao)
            individuo = registro.avaliar(decodificador, filho)
            if individuo is not None:
                nova.append(individuo)
        populacao = nova
        registro.geracoes_por_fase[indice] += 1
        estagnacao = estagnacao + 1 if registro.melhor.custo == melhor_anterior else 0


def executar_rodada(instancia, semente, segundos):
    anterior = signal.signal(signal.SIGALRM, encerrar_rodada)
    inicio = perf_counter()
    registro = Registro(inicio, inicio + segundos)
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, max(registro.prazo - perf_counter(), 1e-9))
            algoritmo_genetico(instancia, semente, registro)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except FimRodada:
        pass
    finally:
        tempo = perf_counter() - inicio
        signal.signal(signal.SIGALRM, anterior)

    inicial, melhor, avaliacoes, fase_melhor = registro.valores
    exploracao, transicao, intensificacao = registro.geracoes_por_fase
    return {
        "Ini": inicial, "Best": melhor.custo if melhor else None, "Tempo_s": tempo,
        "Avaliacoes": avaliacoes, "Tentativas": registro.tentativas,
        "Inviaveis": registro.inviaveis, "Geracoes": exploracao + transicao + intensificacao,
        "GeracoesExploracao": exploracao, "GeracoesTransicao": transicao,
        "GeracoesIntensificacao": intensificacao, "FaseBest": fase_melhor,
        "TempoInicial_s": registro.tempo_inicial, "FixoBest": melhor.fixo if melhor else None,
        "TransporteBest": melhor.transporte if melhor else None, "AbertasBest": melhor.abertas if melhor else None,
    }


_instancia_carregada = None
_chave_instancia = None


def preparar_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def executar_tarefa(tarefa):
    global _instancia_carregada, _chave_instancia
    tamanho, semente, arquivo_zip = tarefa
    chave = tamanho, arquivo_zip
    if _chave_instancia != chave:
        _instancia_carregada = carregar_instancia(tamanho, arquivo_zip)
        _chave_instancia = chave
    resultado = executar_rodada(_instancia_carregada, semente, tamanho)
    return {"Inst": nome_instancia(tamanho), "MH": "GA", "Semente": semente, "Limite_s": tamanho,
            **resultado}


def ler_csv(caminho):
    with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
        leitor = csv.DictReader(arquivo)
        return leitor.fieldnames, list(leitor)


def gravar_csv(caminho, campos, linhas):
    parcial = caminho.with_suffix(".csv.part")
    with parcial.open("w", newline="", encoding="utf-8") as arquivo:
        gravador = csv.DictWriter(arquivo, fieldnames=campos)
        gravador.writeheader()
        gravador.writerows(linhas)
    parcial.replace(caminho)


def validar_rodadas(linhas):
    nomes = {nome_instancia(t): t for t in TAMANHOS}
    rodada_por_chave = {}
    for linha in linhas:
        nome, semente = linha["Inst"], int(linha["Semente"])
        chave = nome, semente
        if (chave in rodada_por_chave or nomes.get(nome) != int(linha["Limite_s"])
                or linha["MH"] != "GA" or semente not in SEMENTES):
            raise ValueError(f"Rodada duplicada ou incompatível: {chave}.")
        rodada_por_chave[chave] = linha
    return rodada_por_chave


def agrupar_rodadas(rodadas):
    grupos = defaultdict(list)
    for (nome, _), linha in rodadas.items():
        grupos[nome].append(linha)
    return grupos


def media(valores):
    return sum(valores) / len(valores)


def desvio_amostral(valores, centro):
    return (sum((valor - centro) ** 2 for valor in valores) / (len(valores) - 1)) ** 0.5


def resumir(rodadas):
    grupos = agrupar_rodadas(rodadas)
    resumo = []
    for tamanho in TAMANHOS:
        nome = nome_instancia(tamanho)
        grupo = grupos[nome]
        validas = [linha for linha in grupo if linha["Best"] not in (None, "")]
        linha = dict.fromkeys(CAMPOS_RESUMO)
        linha.update(Inst=nome, MH="GA", Rodadas=len(grupo))
        linha["Viáveis"] = len(validas)
        if len(grupo) == len(SEMENTES):
            linha["AvgT"] = media([float(r["Tempo_s"]) for r in grupo])
        if len(validas) == len(SEMENTES):
            custos = [int(r["Best"]) for r in validas]
            bini, best = min(int(r["Ini"]) for r in validas), min(custos)
            custo_medio = media(custos)
            linha.update(BIni=bini, Best=best, Gap=100 * (bini - best) / best if best else None,
                         Max=max(custos), AvgV=custo_medio, StdV=desvio_amostral(custos, custo_medio))
        resumo.append(linha)
    return resumo


def comparar_v2(rodadas, csv_v2):
    if not csv_v2.is_file():
        print(f"CSV da V2 indisponível em {csv_v2}.")
        return [], {}
    _, linhas_v2 = ler_csv(csv_v2)
    rodadas_v2 = validar_rodadas(r for r in linhas_v2 if r["MH"] == "GA")
    pares = {}
    comparacao = []
    for tamanho in TAMANHOS:
        nome = nome_instancia(tamanho)
        grupo = []
        for semente in SEMENTES:
            chave = nome, semente
            atual, antiga = rodadas.get(chave), rodadas_v2.get(chave)
            if atual and antiga and atual["Best"] not in (None, "") and antiga["Best"] != "":
                grupo.append((atual, antiga))
                pares[tamanho, semente] = int(antiga["Best"]), int(atual["Best"])
        if len(grupo) != len(SEMENTES):
            continue
        custos_novos = [int(atual["Best"]) for atual, _ in grupo]
        custos_v2 = [int(antiga["Best"]) for _, antiga in grupo]
        media_v2, media_nova = media(custos_v2), media(custos_novos)
        comparacao.append({
            "Inst": nome, "SementesPareadas": len(grupo),
            "BIni_V2": min(int(antiga["Ini"]) for _, antiga in grupo),
            "BIni_GA": min(int(atual["Ini"]) for atual, _ in grupo),
            "Best_V2": min(custos_v2), "Best_GA": min(custos_novos),
            "AvgV_V2": media_v2, "AvgV_GA": media_nova,
            "ReducaoAvgV_pct": 100 * (media_v2 - media_nova) / media_v2 if media_v2 else None,
            "Melhorou": sum(a < b for a, b in zip(custos_novos, custos_v2)),
            "Empatou": sum(a == b for a, b in zip(custos_novos, custos_v2)),
            "Piorou": sum(a > b for a, b in zip(custos_novos, custos_v2)),
        })
    return comparacao, pares


class Grafico:
    def __init__(self, largura, altura, titulo, subtitulo):
        self.partes = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {largura} {altura}" '
            f'width="{largura}" height="{altura}" role="img" aria-label="{escape(titulo, quote=True)}">',
            "<style>text{font-family:DejaVu Sans,sans-serif;fill:#172a40} "
            ".muted{fill:#43576b}.grid{stroke:#dce4ed;stroke-width:1}.axis{stroke:#76889a}</style>",
            f'<rect width="{largura}" height="{altura}" fill="white"/>',
        ]
        self.texto(48, 41, titulo, tamanho=24, peso="700")
        self.texto(48, 68, subtitulo, tamanho=12, estilo="muted")

    def texto(self, x, y, texto, *, tamanho=12, ancora="start", peso="400", estilo=""):
        self.partes.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{ancora}" font-size="{tamanho}" '
            f'font-weight="{peso}" class="{estilo}">{escape(str(texto))}</text>'
        )

    def linha(self, x1, y1, x2, y2, *, estilo="grid"):
        self.partes.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" class="{estilo}"/>')

    def marcador(self, x, y, cor, quadrado=False):
        if quadrado:
            self.partes.append(f'<rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8" '
                               f'fill="white" stroke="{cor}" stroke-width="1.8"/>')
        else:
            self.partes.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{cor}"/>')

    def curva(self, xs, ys, cor, quadrado=False):
        pontos = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))
        traco = ' stroke-dasharray="6 4"' if quadrado else ""
        self.partes.append(f'<polyline points="{pontos}" fill="none" stroke="{cor}" stroke-width="2"{traco}/>')
        for x, y in zip(xs, ys):
            self.marcador(x, y, cor, quadrado)

    def retangulo(self, x, y, largura, altura, cor):
        self.partes.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{largura:.2f}" '
                           f'height="{altura:.2f}" fill="{cor}"/>')

    def salvar(self, caminho):
        parcial = caminho.with_suffix(".svg.part")
        parcial.write_text("\n".join([*self.partes, "</svg>"]) + "\n", encoding="utf-8")
        parcial.replace(caminho)


def percentual(valor):
    return f"{valor:+.1f}%".replace(".", ",") if round(valor, 1) else "0,0%"


def plotar_medias(comparacao, pasta):
    linhas = [r for r in comparacao if r["ReducaoAvgV_pct"] is not None]
    if not linhas:
        return
    rotulos = [r["Inst"].replace("Instancia", "") for r in linhas]
    antiga = [r["AvgV_V2"] for r in linhas]
    nova = [r["AvgV_GA"] for r in linhas]
    reducoes = [r["ReducaoAvgV_pct"] for r in linhas]
    azul, verde, laranja = "#0059a8", "#006a55", "#9b4800"
    g = Grafico(1160, 650, "GA ajustado × GA da V2",
                "Mesmo orçamento por rodada e dez sementes pareadas por instância.")
    esquerda, direita = 84, 1128
    passo = (direita - esquerda) / len(linhas)
    xs = [esquerda + passo * (i + 0.5) for i in range(len(linhas))]
    g.marcador(90, 96, azul)
    g.texto(103, 100, "GA da V2")
    g.marcador(207, 96, verde, quadrado=True)
    g.texto(220, 100, "GA ajustado")
    g.texto(esquerda, 130, "Custo médio (mil)", peso="700")
    maior = max(1, max(antiga + nova)) * 1.06

    def y_custo(val):
        return 356 - 209 * val / maior

    for i in range(5):
        valor = maior * i / 4
        y = y_custo(valor)
        g.linha(esquerda, y, direita, y)
        g.texto(esquerda - 8, y + 4, f"{valor / 1000:.1f}".replace(".", ","), ancora="end")
    g.curva(xs, [y_custo(v) for v in antiga], azul)
    g.curva(xs, [y_custo(v) for v in nova], verde, quadrado=True)

    g.texto(esquerda, 405, "Redução de AvgV em relação ao GA da V2", peso="700")
    menor, maior = min(0, min(reducoes)) - 5, max(0, max(reducoes)) + 7

    def y_reducao(val):
        return 567 - 144 * (val - menor) / (maior - menor)

    zero = y_reducao(0)
    g.linha(esquerda, zero, direita, zero, estilo="axis")
    for x, reducao, inst in zip(xs, reducoes, rotulos):
        y = y_reducao(reducao)
        w = min(passo * 0.53, 55)
        g.retangulo(x - w / 2, min(y, zero), w, max(1.3, abs(y - zero)), verde if reducao >= 0 else laranja)
        g.texto(x, y - 6 if reducao >= 0 else y + 15, percentual(reducao), ancora="middle", tamanho=11)
        g.texto(x, 608, inst, ancora="middle", tamanho=11)
    g.texto(esquerda, 631, "Uma redução positiva indica custo médio menor com o GA ajustado.", estilo="muted")
    g.salvar(pasta / "ga_v2_vs_ga_ajustado.svg")


def plotar_sementes(pares, pasta):
    if not pares:
        return
    tamanhos = sorted({t for t, _ in pares})
    g = Grafico(1160, 548, "Variação do custo final por semente",
                "Redução percentual em relação ao GA da V2 para a mesma instância e semente.")
    esquerda, topo = 90, 105
    largura = (1115 - esquerda) / len(tamanhos)
    for j, tamanho in enumerate(tamanhos):
        g.texto(esquerda + largura * (j + 0.5), 94, rotulo_instancia(tamanho), ancora="middle", tamanho=11)
    for i, semente in enumerate(SEMENTES):
        y = topo + 38 * i
        g.texto(77, y + 22, semente, ancora="end")
        for j, tamanho in enumerate(tamanhos):
            par = pares.get((tamanho, semente))
            reducao = 100 * (par[0] - par[1]) / par[0] if par and par[0] else None
            if reducao is None:
                cor, label = "#f1f3f5", "—"
            elif round(reducao, 1) == 0:
                cor, label = "#e9eef4", percentual(reducao)
            elif reducao > 0:
                cor, label = "#b8e7d7" if reducao >= 10 else "#d9f1e8", percentual(reducao)
            else:
                cor, label = "#f3cfad" if reducao <= -10 else "#f9e6d5", percentual(reducao)
            x = esquerda + j * largura
            g.retangulo(x, y, largura - 3, 35, cor)
            g.texto(x + (largura - 3) / 2, y + 22, label, ancora="middle", tamanho=11)
    g.texto(esquerda, 514, "Verde: custo menor · Laranja: custo maior · Cinza: empate ou par indisponível.",
            estilo="muted")
    g.salvar(pasta / "ga_variacao_por_semente.svg")


def salvar_comparativos(rodadas, resultados, plots, csv_v2):
    gravar_csv(resultados / "resumo_ga.csv", CAMPOS_RESUMO, resumir(rodadas))
    comparacao, pares = comparar_v2(rodadas, csv_v2)
    gravar_csv(resultados / "comparativo_ga_v2.csv", CAMPOS_COMPARACAO, comparacao)
    plotar_medias(comparacao, plots)
    plotar_sementes(pares, plots)
    print(f"Resultados: {resultados} | gráficos: {plots} | instâncias completas pareadas: {len(comparacao)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processos", type=int, metavar="N", help="processos paralelos (padrão: até 8)")
    parser.add_argument("--instancias", type=int, nargs="+", choices=TAMANHOS, metavar="J")
    parser.add_argument("--sementes", type=int, nargs="+", choices=SEMENTES, metavar="SEMENTE")
    parser.add_argument("--saida", type=Path, default=PASTA / "GA", help="pasta raiz de resultados e gráficos")
    parser.add_argument("--v2", type=Path, default=V2, help="rodadas_multif.csv da V2 ajustada")
    parser.add_argument("--zip", type=Path, help="arquivo de instâncias, se estiver fora da pasta de trabalho")
    parser.add_argument("--somente-plots", action="store_true", help="atualiza resumos e SVGs sem repetir buscas")
    args = parser.parse_args()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    processos_pedidos = args.processos if args.processos is not None else min(8, cpus)
    if not 1 <= processos_pedidos <= cpus:
        parser.error(f"Use entre 1 e {cpus} processos disponíveis.")
    resultados, plots = args.saida / "resultados", args.saida / "plots"
    resultados.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    caminho = resultados / "rodadas_ga.csv"
    with (resultados / ".ga.lock").open("a", encoding="utf-8") as trava:
        try:
            fcntl.flock(trava, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Outra execução já está gravando em {resultados}.")
        rodadas = {}
        if caminho.is_file():
            campos, linhas = ler_csv(caminho)
            if tuple(campos or ()) != CAMPOS_RODADAS:
                parser.error(f"CSV de rodadas incompatível: {caminho}.")
            rodadas = validar_rodadas(linhas)

        if not args.somente_plots:
            tamanhos = sorted(set(args.instancias or TAMANHOS), reverse=True)
            sementes = sorted(set(args.sementes or SEMENTES), key=SEMENTES.index)
            tarefas = [
                (j, seed, args.zip) for j in tamanhos for seed in sementes
                if (nome_instancia(j), seed) not in rodadas
            ]
            if tarefas:
                processos = min(processos_pedidos, len(tarefas))
                print(f"{len(tarefas)} rodadas pendentes | {processos} processos", flush=True)
                try:
                    contexto = mp.get_context("spawn")
                    with contexto.Pool(processos, initializer=preparar_worker) as pool:
                        for n, linha in enumerate(pool.imap_unordered(executar_tarefa, tarefas, chunksize=1), 1):
                            rodadas[linha["Inst"], linha["Semente"]] = linha
                            gravar_csv(caminho, CAMPOS_RODADAS, rodadas.values())
                            print(f"[{n}/{len(tarefas)}] {linha['Inst']} | semente {linha['Semente']} | "
                                  f"Ini {linha['Ini']} | Best {linha['Best']} | "
                                  f"gerações {linha['Geracoes']} | {linha['Tempo_s']:.2f} s", flush=True)
                except KeyboardInterrupt:
                    salvar_comparativos(rodadas, resultados, plots, args.v2)
                    print("Execução interrompida. Repita o comando para retomar.")
                    return 130
            else:
                print("Nenhuma rodada pendente para essa seleção.")
        elif not rodadas:
            parser.error(f"Nenhuma rodada gravada em {caminho}.")

        salvar_comparativos(rodadas, resultados, plots, args.v2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
