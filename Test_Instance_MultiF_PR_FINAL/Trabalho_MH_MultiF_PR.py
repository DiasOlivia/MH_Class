"""Experimento CFLP com Path Relinking para o servidor Linux.

Executa GRASP + PR com grafos e GA + PR em processos independentes, com
limite de segundos por rodada igual ao número de facilidades da instância.
Grava rodadas_multif.csv e resumo_multif.csv. Reuse --saida para retomar.

Dependências: Python 3.11, NumPy e NetworkX. Use --help para ver as opções.
"""

import argparse
import csv
import fcntl
import math
import multiprocessing as mp
import os
import random
import re
import signal
import sys
from bisect import bisect_right
from collections.abc import Callable
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache
from functools import partial
from itertools import count
from pathlib import Path
from shutil import copyfileobj
from statistics import mean
from statistics import stdev
from time import perf_counter
from typing import Generic
from typing import NamedTuple
from typing import TypeVar
from urllib.request import urlopen
from zipfile import ZipFile
from zipfile import is_zipfile

# Limita as bibliotecas numéricas a um thread por processo.
for variavel in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variavel] = "1"

import networkx as nx
import numpy as np
from numpy.typing import NDArray

ID_DRIVE = "1eoLBOVV0XwibN_YtHM27q0jbuCa9NT7x"
URL_ZIP = f"https://drive.google.com/uc?export=download&id={ID_DRIVE}"
PASTA_SCRIPT = Path(__file__).resolve().parent
ARQUIVO_ZIP = PASTA_SCRIPT / "Instances_MH.zip"
PASTA_INSTANCIAS = PASTA_SCRIPT / "instancias_multif" / ID_DRIVE
PASTA_RESULTADOS = PASTA_SCRIPT / "resultados_multif_cpu_pr"
TAMANHOS_OFICIAIS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000)


def preparar_instancias(arquivo_zip=ARQUIVO_ZIP, destino=PASTA_INSTANCIAS):
    arquivo_zip, destino = Path(arquivo_zip), Path(destino)
    if not arquivo_zip.exists():
        arquivo_zip.parent.mkdir(parents=True, exist_ok=True)
        parcial = arquivo_zip.with_suffix(".zip.part")
        with urlopen(URL_ZIP, timeout=120) as resposta, parcial.open("wb") as saida:
            copyfileobj(resposta, saida)
        if not is_zipfile(parcial):
            parcial.unlink()
            raise ValueError(
                "O Google Drive não retornou um ZIP. Confira o compartilhamento do link."
            )
        parcial.replace(arquivo_zip)

    destino.mkdir(parents=True, exist_ok=True)
    esperados = {"toy.txt"} | {f"InstanciaI_{j}.txt" for j in TAMANHOS_OFICIAIS}
    with ZipFile(arquivo_zip) as pacote:
        membros = {}
        for info in pacote.infolist():
            caminho = Path(info.filename)
            if (
                info.is_dir()
                or "__MACOSX" in caminho.parts
                or caminho.name not in esperados
            ):
                continue
            if caminho.name in membros:
                raise ValueError(f"Instância duplicada no ZIP: {caminho.name}")
            membros[caminho.name] = info
        if faltantes := esperados - membros.keys():
            raise ValueError(f"Instâncias ausentes no ZIP: {sorted(faltantes)}")
        for nome, membro in membros.items():
            caminho = destino / nome
            parcial = caminho.with_suffix(".txt.part")
            with pacote.open(membro) as origem, parcial.open("wb") as saida:
                copyfileobj(origem, saida)
            parcial.replace(caminho)

    return [(4, destino / "toy.txt")] + [
        (j, destino / f"InstanciaI_{j}.txt") for j in TAMANHOS_OFICIAIS
    ]


VetorInteiro = NDArray[np.int_]
"""One-dimensional integer array (capacities, demands, open facilities...)."""


Alocacao = NDArray[np.int_]
"""Integer matrix with one row per customer and one column per facility."""


Ligacoes = tuple[frozenset[int], ...]
"""For each facility, the set of customers it is allowed to serve."""


EscolhaFacilidade = Callable[[int, VetorInteiro, VetorInteiro], int]
"""Rule that picks a facility, given the customer, candidates and residuals."""


ALPHA_CONSTRUCAO = 0.05
"""Width of the restricted candidate list (RCL) in the GRASP construction."""


ALPHA_ARCOS = 0.05
"""Width of the restricted list of new links in the GRASP with graphs."""


PROBABILIDADE_FECHAMENTO = 0.25
"""Chance of trying to close or replace a facility before other moves."""


AMOSTRA_ORIGENS = 4
"""Number of open facilities sampled when choosing one to close."""


AMOSTRA_DESTINOS = 8
"""Number of closed facilities sampled when choosing a replacement."""


# ---------------------------------------------------------------------------
# Instance
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Instancia:
    """Data of a CFLP instance with conflicting customers.

    Parameters
    ----------
    capacidades : VetorInteiro
        Capacity of each facility.
    custos_fixos : VetorInteiro
        Fixed opening cost of each facility.
    demandas : VetorInteiro
        Demand of each customer.
    custos_transporte : Alocacao
        Unit transport cost, with one row per customer and one column per
        facility.
    pares_conflitantes : tuple[tuple[int, int], ...]
        Pairs of customers, indexed from zero, that cannot share a facility.

    Attributes
    ----------
    conflitos : tuple[frozenset[int], ...]
        For each customer, the customers in conflict with it.
    indices_conflitos : tuple[VetorInteiro, ...]
        The same sets as sorted index arrays, ready for numpy indexing.

    Raises
    ------
    ValueError
        If the sizes disagree, a value is negative, the total capacity is
        below the total demand or a conflicting pair is invalid.
    """

    capacidades: VetorInteiro
    custos_fixos: VetorInteiro
    demandas: VetorInteiro
    custos_transporte: Alocacao
    pares_conflitantes: tuple[tuple[int, int], ...]
    conflitos: tuple[frozenset[int], ...] = field(init=False)
    indices_conflitos: tuple[VetorInteiro, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Convert the arrays, validate the data and index the conflicts."""
        self.capacidades = np.asarray(self.capacidades, dtype=int)
        self.custos_fixos = np.asarray(self.custos_fixos, dtype=int)
        self.demandas = np.asarray(self.demandas, dtype=int)
        self.custos_transporte = np.asarray(self.custos_transporte, dtype=int)
        _validar_instancia(self)

        conflitos_por_cliente: list[set[int]] = [
            set() for _cliente in range(self.numero_clientes)
        ]
        for primeiro_cliente, segundo_cliente in self.pares_conflitantes:
            conflitos_por_cliente[primeiro_cliente].add(segundo_cliente)
            conflitos_por_cliente[segundo_cliente].add(primeiro_cliente)
        self.conflitos = tuple(frozenset(grupo) for grupo in conflitos_por_cliente)
        self.indices_conflitos = tuple(
            np.array(sorted(grupo), dtype=int) for grupo in conflitos_por_cliente
        )

    @property
    def numero_facilidades(self) -> int:
        """Number of facilities.

        Returns
        -------
        int
            Length of the capacity vector.
        """
        return len(self.capacidades)

    @property
    def numero_clientes(self) -> int:
        """Number of customers.

        Returns
        -------
        int
            Length of the demand vector.
        """
        return len(self.demandas)


def _validar_instancia(instancia: Instancia) -> None:
    """Check sizes, signs, total capacity and conflicting pairs of an instance.

    Parameters
    ----------
    instancia : Instancia
        Instance whose arrays were already converted to integers.

    Raises
    ------
    ValueError
        On the first inconsistency found.
    """
    numero_facilidades = len(instancia.capacidades)
    numero_clientes = len(instancia.demandas)
    if numero_facilidades == 0 or numero_clientes == 0:
        raise ValueError("A instância precisa de facilidades e de clientes.")
    if len(instancia.custos_fixos) != numero_facilidades:
        raise ValueError("Há um custo fixo por facilidade.")
    if instancia.custos_transporte.shape != (numero_clientes, numero_facilidades):
        raise ValueError("CustosTransporte deve ter uma linha por cliente.")
    for nome, valores in (
        ("Capacidades", instancia.capacidades),
        ("CustosFixos", instancia.custos_fixos),
        ("Demandas", instancia.demandas),
        ("CustosTransporte", instancia.custos_transporte),
    ):
        if np.any(valores < 0):
            raise ValueError(f"{nome} não pode ter valores negativos.")
    if instancia.capacidades.sum() < instancia.demandas.sum():
        raise ValueError("A capacidade total é menor que a demanda total.")
    for primeiro_cliente, segundo_cliente in instancia.pares_conflitantes:
        dentro_do_intervalo = (
            0 <= primeiro_cliente < numero_clientes
            and 0 <= segundo_cliente < numero_clientes
        )
        if not dentro_do_intervalo or primeiro_cliente == segundo_cliente:
            raise ValueError(
                f"Par conflitante inválido: ({primeiro_cliente}, {segundo_cliente})."
            )


def ler_instancia(caminho: str | Path) -> Instancia:
    """Read an instance file in the format of the course.

    The file declares ``Facilidades``, ``Clientes``, ``Capacidades``,
    ``CustosFixos``, ``Demandas``, ``CustosTransporte``, ``Conflitos`` and
    ``ParesConflitantes``. Customers in the conflicting pairs start at one.

    Parameters
    ----------
    caminho : str | Path
        Path of the instance file.

    Returns
    -------
    Instancia
        The instance, with conflicting pairs indexed from zero.

    Raises
    ------
    ValueError
        If a field is missing or its size disagrees with the declared counts.
    """
    texto = Path(caminho).read_text(encoding="utf-8-sig")
    numero_facilidades = _extrair_inteiro(texto, "Facilidades")
    numero_clientes = _extrair_inteiro(texto, "Clientes")
    numero_conflitos = _extrair_inteiro(texto, "Conflitos")
    capacidades = _extrair_vetor(texto, "Capacidades")
    demandas = _extrair_vetor(texto, "Demandas")
    pares = _extrair_matriz(texto, "ParesConflitantes", permitir_vazia=True)

    if len(capacidades) != numero_facilidades:
        raise ValueError("Capacidades não tem uma entrada por facilidade.")
    if len(demandas) != numero_clientes:
        raise ValueError("Demandas não tem uma entrada por cliente.")
    if len(pares) != numero_conflitos:
        raise ValueError("ParesConflitantes não tem o número declarado de pares.")
    if any(len(par) != 2 for par in pares):
        raise ValueError("Cada par conflitante deve ter exatamente dois clientes.")

    return Instancia(
        capacidades=np.array(capacidades, dtype=int),
        custos_fixos=np.array(_extrair_vetor(texto, "CustosFixos"), dtype=int),
        demandas=np.array(demandas, dtype=int),
        custos_transporte=np.array(
            _extrair_matriz(texto, "CustosTransporte"), dtype=int
        ),
        pares_conflitantes=tuple(
            (primeiro_cliente - 1, segundo_cliente - 1)
            for primeiro_cliente, segundo_cliente in pares
        ),
    )


def _extrair_inteiro(texto: str, nome: str) -> int:
    """Read a scalar field such as ``Facilidades = 4;``.

    Parameters
    ----------
    texto : str
        Contents of the instance file.
    nome : str
        Name of the field.

    Returns
    -------
    int
        Value of the field.

    Raises
    ------
    ValueError
        If the field is missing.
    """
    encontrado = re.search(rf"\b{nome}\s*=\s*(-?\d+)\s*;", texto)
    if encontrado is None:
        raise ValueError(f"Campo '{nome}' não encontrado.")
    return int(encontrado.group(1))


def _extrair_vetor(texto: str, nome: str) -> list[int]:
    """Read a vector field such as ``Demandas = [3, 5, 2];``.

    Parameters
    ----------
    texto : str
        Contents of the instance file.
    nome : str
        Name of the field.

    Returns
    -------
    list[int]
        Values of the vector, possibly empty.

    Raises
    ------
    ValueError
        If the field is missing.
    """
    encontrado = re.search(rf"\b{nome}\s*=\s*\[(.*?)\]\s*;", texto, re.DOTALL)
    if encontrado is None:
        raise ValueError(f"Vetor '{nome}' não encontrado.")
    conteudo = encontrado.group(1).strip()
    if not conteudo:
        return []
    return [int(valor) for valor in conteudo.split(",")]


def _extrair_matriz(
    texto: str, nome: str, permitir_vazia: bool = False
) -> list[list[int]]:
    """Read a matrix field such as ``CustosTransporte = [| 1, 2 | 3, 4 |];``.

    Parameters
    ----------
    texto : str
        Contents of the instance file.
    nome : str
        Name of the field.
    permitir_vazia : bool, optional
        Whether the empty form ``Nome = [];`` is accepted. Default is False.

    Returns
    -------
    list[list[int]]
        One list per row.

    Raises
    ------
    ValueError
        If the field is missing.
    """
    encontrado = re.search(rf"\b{nome}\s*=\s*\[\|(.*?)\|\]\s*;", texto, re.DOTALL)
    if encontrado is None:
        vazia = re.search(rf"\b{nome}\s*=\s*\[\s*\]\s*;", texto)
        if permitir_vazia and vazia is not None:
            return []
        raise ValueError(f"Matriz '{nome}' não encontrada.")
    linhas = [linha for linha in encontrado.group(1).split("|") if linha.strip()]
    return [
        [int(valor) for valor in linha.split(",") if valor.strip()]
        for linha in linhas
    ]


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------


def facilidades_usadas(alocacao: Alocacao) -> VetorInteiro:
    """Mark the facilities that send something to at least one customer.

    Parameters
    ----------
    alocacao : Alocacao
        Allocation matrix.

    Returns
    -------
    VetorInteiro
        One for each facility with positive load, zero otherwise.
    """
    return (alocacao.sum(axis=0) > 0).astype(int)


def custo_solucao(
    instancia: Instancia, alocacao: Alocacao, abertas: VetorInteiro
) -> int:
    """Total cost of a solution, fixed costs plus transport costs.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    alocacao : Alocacao
        Allocation matrix.
    abertas : VetorInteiro
        Binary vector of open facilities.

    Returns
    -------
    int
        Fixed cost of the open facilities plus the cost of every shipment.
    """
    custo_fixo = int(instancia.custos_fixos @ abertas)
    custo_transporte = int(np.sum(instancia.custos_transporte * alocacao))
    return custo_fixo + custo_transporte


def erros_da_solucao(
    instancia: Instancia, alocacao: Alocacao, abertas: VetorInteiro
) -> list[str]:
    """List every constraint a solution violates.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    alocacao : Alocacao
        Allocation matrix.
    abertas : VetorInteiro
        Binary vector of open facilities.

    Returns
    -------
    list[str]
        One message per violation; empty when the solution is feasible.
    """
    formato_esperado = (instancia.numero_clientes, instancia.numero_facilidades)
    if alocacao.shape != formato_esperado:
        return [
            f"A alocação tem formato {alocacao.shape}, e não {formato_esperado}."
        ]
    if abertas.shape != (instancia.numero_facilidades,):
        return ["O vetor de facilidades abertas tem o tamanho errado."]

    erros: list[str] = []
    if np.any(alocacao < 0):
        erros.append("A alocação tem quantidades negativas.")
    if np.any((abertas != 0) & (abertas != 1)):
        erros.append("O vetor de facilidades abertas não é binário.")

    recebido = alocacao.sum(axis=1)
    for cliente in np.flatnonzero(recebido != instancia.demandas):
        erros.append(
            f"O cliente {cliente + 1} recebe {recebido[cliente]}, "
            f"mas demanda {instancia.demandas[cliente]}."
        )
    cargas = alocacao.sum(axis=0)
    capacidade_aberta = instancia.capacidades * abertas
    for facilidade in np.flatnonzero(cargas > capacidade_aberta):
        erros.append(
            f"A facilidade {facilidade + 1} envia {cargas[facilidade]}, "
            f"mas oferece {capacidade_aberta[facilidade]}."
        )
    for primeiro_cliente, segundo_cliente in instancia.pares_conflitantes:
        compartilhadas = (alocacao[primeiro_cliente] > 0) & (
            alocacao[segundo_cliente] > 0
        )
        for facilidade in np.flatnonzero(compartilhadas):
            erros.append(
                f"Os clientes {primeiro_cliente + 1} e {segundo_cliente + 1}, "
                f"em conflito, dividem a facilidade {facilidade + 1}."
            )
    return erros


def facilidades_abertas_por_razao(instancia: Instancia) -> VetorInteiro:
    """Open the cheapest facilities per unit of capacity until demand is covered.

    Facilities are sorted by fixed cost divided by capacity, ties broken by
    index, and opened in that order until the open capacity reaches the total
    demand.

    Parameters
    ----------
    instancia : Instancia
        Problem data.

    Returns
    -------
    VetorInteiro
        Binary vector with the facilities opened by this rule.

    Raises
    ------
    ValueError
        If not even all facilities together cover the demand.
    """
    razoes = [
        custo_fixo / capacidade if capacidade > 0 else math.inf
        for custo_fixo, capacidade in zip(
            instancia.custos_fixos.tolist(), instancia.capacidades.tolist()
        )
    ]
    ordem = sorted(
        range(instancia.numero_facilidades),
        key=lambda facilidade: (razoes[facilidade], facilidade),
    )
    demanda_total = int(instancia.demandas.sum())
    abertas = np.zeros(instancia.numero_facilidades, dtype=int)
    capacidade_aberta = 0
    for facilidade in ordem:
        abertas[facilidade] = 1
        capacidade_aberta += int(instancia.capacidades[facilidade])
        if capacidade_aberta >= demanda_total:
            return abertas
    raise ValueError("A capacidade total é menor que a demanda total.")


# ---------------------------------------------------------------------------
# Greedy construction
# ---------------------------------------------------------------------------


def construir_alocacao(
    instancia: Instancia,
    disponiveis: VetorInteiro,
    ordem_clientes: Iterable[int],
    escolher_facilidade: EscolhaFacilidade,
) -> Alocacao | None:
    """Serve the customers one by one, in the given order.

    While a customer still has demand, the eligible facilities are those with
    residual capacity that serve no customer in conflict with it. The choice
    rule picks one of them, which sends as much as it can. After each
    shipment, the customers in conflict with the one served are blocked at
    that facility.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    disponiveis : VetorInteiro
        Binary vector of the facilities that may be used.
    ordem_clientes : Iterable[int]
        Order in which customers are served.
    escolher_facilidade : EscolhaFacilidade
        Rule called as ``escolher_facilidade(cliente, candidatas, residual)``
        that returns one of the candidate facilities.

    Returns
    -------
    Alocacao | None
        The allocation, or None when some customer runs out of eligible
        facilities.
    """
    formato = (instancia.numero_clientes, instancia.numero_facilidades)
    alocacao = np.zeros(formato, dtype=int)
    residual = instancia.capacidades * disponiveis
    bloqueadas = np.zeros(formato, dtype=bool)

    for cliente in ordem_clientes:
        demanda_restante = int(instancia.demandas[cliente])
        while demanda_restante > 0:
            candidatas = np.flatnonzero((residual > 0) & ~bloqueadas[cliente])
            if candidatas.size == 0:
                return None
            facilidade = escolher_facilidade(cliente, candidatas, residual)
            quantidade = min(demanda_restante, int(residual[facilidade]))
            alocacao[cliente, facilidade] += quantidade
            residual[facilidade] -= quantidade
            demanda_restante -= quantidade
            bloqueadas[instancia.indices_conflitos[cliente], facilidade] = True
    return alocacao


def escolher_da_lista_restrita(
    cliente: int,
    candidatas: VetorInteiro,
    residual: VetorInteiro,
    *,
    instancia: Instancia,
    alpha: float,
    gerador_aleatorio: random.Random,
) -> int:
    """GRASP rule: draw a facility from the restricted candidate list (RCL).

    The score of a candidate is its transport cost to the customer. A
    facility still unused also pays its fixed cost divided by its capacity.
    The RCL keeps the candidates whose score is within ``alpha`` of the range
    between the best and the worst score.

    Parameters
    ----------
    cliente : int
        Customer being served.
    candidatas : VetorInteiro
        Eligible facilities.
    residual : VetorInteiro
        Residual capacity of every facility.
    instancia : Instancia
        Problem data.
    alpha : float
        Width of the list, from 0 (greedy) to 1 (random).
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    int
        Facility drawn uniformly from the RCL.
    """
    capacidades = instancia.capacidades[candidatas]
    primeiro_uso = residual[candidatas] == capacidades
    notas = (
        instancia.custos_transporte[cliente, candidatas]
        + instancia.custos_fixos[candidatas] * primeiro_uso / capacidades
    )
    menor_nota, maior_nota = notas.min(), notas.max()
    lista_restrita = candidatas[
        notas <= menor_nota + alpha * (maior_nota - menor_nota)
    ]
    return int(gerador_aleatorio.choice(lista_restrita.tolist()))


def construir_solucao_grasp(
    instancia: Instancia,
    disponiveis: VetorInteiro,
    clientes: Iterable[int],
    gerador_aleatorio: random.Random,
) -> Alocacao | None:
    """GRASP construction: shuffle the customers and build with the RCL.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    disponiveis : VetorInteiro
        Binary vector of the facilities that may be used.
    clientes : Iterable[int]
        Customers to serve, in any order.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Alocacao | None
        The allocation, or None when the construction gets stuck.
    """
    ordem_clientes = list(clientes)
    gerador_aleatorio.shuffle(ordem_clientes)
    escolher = partial(
        escolher_da_lista_restrita,
        instancia=instancia,
        alpha=ALPHA_CONSTRUCAO,
        gerador_aleatorio=gerador_aleatorio,
    )
    return construir_alocacao(instancia, disponiveis, ordem_clientes, escolher)


# ---------------------------------------------------------------------------
# Matrix neighbourhood: transfer, swap, close or replace
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Reparo:
    """Solution obtained after closing, and possibly replacing, a facility.

    Attributes
    ----------
    alocacao : Alocacao
        Repaired allocation.
    abertas : VetorInteiro
        Binary vector of open facilities after the move.
    fechada : int
        Facility that was closed.
    destinos_afetados : set[int]
        Facilities that received the load of the closed one.
    """

    alocacao: Alocacao
    abertas: VetorInteiro
    fechada: int
    destinos_afetados: set[int]


def propor_fechamento_ou_troca(
    instancia: Instancia,
    alocacao: Alocacao,
    abertas: VetorInteiro,
    gerador_aleatorio: random.Random,
) -> Reparo | None:
    """Propose closing an open facility, or replacing it by a closed one.

    A few open facilities are sampled and the one with the highest fixed cost
    per unit of load is chosen. If the other open facilities still cover the
    demand, closing it is tried with probability 1/2 (always if it carries no
    load). Otherwise, or if closing fails, a closed facility is chosen to
    replace it. Closing is tried last if the replacement also fails.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    alocacao : Alocacao
        Current allocation.
    abertas : VetorInteiro
        Binary vector of open facilities.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Reparo | None
        The repaired solution, or None when no move is feasible.
    """
    ativas = np.flatnonzero(abertas).tolist()
    if not ativas:
        return None
    cargas = alocacao.sum(axis=0)
    amostra = gerador_aleatorio.sample(ativas, min(AMOSTRA_ORIGENS, len(ativas)))
    origem = max(
        amostra,
        key=lambda facilidade: (
            instancia.custos_fixos[facilidade] / max(1, int(cargas[facilidade]))
        ),
    )
    demanda_total = int(instancia.demandas.sum())
    capacidade_restante = int(instancia.capacidades @ abertas) - int(
        instancia.capacidades[origem]
    )

    pode_fechar = capacidade_restante >= demanda_total
    if pode_fechar and (cargas[origem] == 0 or gerador_aleatorio.random() < 0.5):
        reparo = _reparar_fechamento(instancia, alocacao, abertas, cargas, origem)
        if reparo is not None:
            return reparo
        pode_fechar = False
    reposicao = _escolher_reposicao(
        instancia, alocacao, abertas, origem, capacidade_restante, gerador_aleatorio
    )
    if reposicao is not None:
        reparo = _reparar_fechamento(
            instancia, alocacao, abertas, cargas, origem, reposicao
        )
        if reparo is not None:
            return reparo
    if pode_fechar:
        return _reparar_fechamento(instancia, alocacao, abertas, cargas, origem)
    return None


def _escolher_reposicao(
    instancia: Instancia,
    alocacao: Alocacao,
    abertas: VetorInteiro,
    origem: int,
    capacidade_restante: int,
    gerador_aleatorio: random.Random,
) -> int | None:
    """Pick a closed facility to take over the load of the one being closed.

    Only closed facilities that, added to the remaining open capacity, cover
    the demand are considered. Among a sample of them, the one with the lowest
    average transport cost for the customers of the origin, plus fixed cost
    per unit of capacity, is chosen.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    alocacao : Alocacao
        Current allocation.
    abertas : VetorInteiro
        Binary vector of open facilities.
    origem : int
        Facility being closed.
    capacidade_restante : int
        Open capacity without the origin.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    int | None
        The replacement, or None when no closed facility qualifies.
    """
    fechadas = np.flatnonzero(
        (abertas == 0)
        & (instancia.capacidades > 0)
        & (capacidade_restante + instancia.capacidades >= instancia.demandas.sum())
    ).tolist()
    if not fechadas:
        return None
    candidatas = gerador_aleatorio.sample(
        fechadas, min(AMOSTRA_DESTINOS, len(fechadas))
    )
    clientes = np.flatnonzero(alocacao[:, origem])
    quantidades = alocacao[clientes, origem]
    custo_transporte = (
        quantidades @ instancia.custos_transporte[np.ix_(clientes, candidatas)]
    )
    notas = custo_transporte / max(1, int(quantidades.sum())) + (
        instancia.custos_fixos[candidatas] / instancia.capacidades[candidatas]
    )
    return candidatas[int(notas.argmin())]


def _reparar_fechamento(
    instancia: Instancia,
    alocacao: Alocacao,
    abertas: VetorInteiro,
    cargas: VetorInteiro,
    origem: int,
    reposicao: int | None = None,
) -> Reparo | None:
    """Close a facility and reassign only the shipments that left it.

    The customers of the closed facility are served again, those with more
    conflicts and larger quantities first. Each one goes to the cheapest
    allowed facilities, where allowed means open, with residual capacity and
    serving no customer in conflict with it. A replacement facility, while
    still unused, also pays its fixed cost per unit of capacity.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    alocacao : Alocacao
        Current allocation.
    abertas : VetorInteiro
        Binary vector of open facilities.
    cargas : VetorInteiro
        Load of each facility in the current allocation.
    origem : int
        Facility to close.
    reposicao : int | None, optional
        Closed facility opened in its place. Default is None, a pure closing.

    Returns
    -------
    Reparo | None
        The repaired solution, or None when the load does not fit.
    """
    novas_abertas = abertas.copy()
    novas_abertas[origem] = 0
    carga_removida = int(cargas[origem])
    if carga_removida == 0:
        return Reparo(alocacao, novas_abertas, origem, set())
    penalidades = np.zeros(instancia.numero_facilidades)
    if reposicao is not None:
        novas_abertas[reposicao] = 1
        penalidades[reposicao] = (
            instancia.custos_fixos[reposicao] / instancia.capacidades[reposicao]
        )

    residual = (instancia.capacidades - cargas) * novas_abertas
    if int(residual.sum()) < carga_removida:
        return None

    clientes = sorted(
        np.flatnonzero(alocacao[:, origem]).tolist(),
        key=lambda cliente: (
            -len(instancia.indices_conflitos[cliente]),
            -alocacao[cliente, origem],
            cliente,
        ),
    )
    nova_alocacao = alocacao.copy()
    nova_alocacao[:, origem] = 0
    destinos_afetados: set[int] = set()
    for cliente in clientes:
        quantidade_restante = int(alocacao[cliente, origem])
        destinos = np.flatnonzero(residual)
        conflitos = instancia.indices_conflitos[cliente]
        if conflitos.size and destinos.size:
            sem_conflito = ~np.any(
                nova_alocacao[np.ix_(conflitos, destinos)] > 0, axis=0
            )
            destinos = destinos[sem_conflito]
        if int(residual[destinos].sum()) < quantidade_restante:
            return None

        custos = (
            instancia.custos_transporte[cliente, destinos] + penalidades[destinos]
        )
        for destino in destinos[np.lexsort((-residual[destinos], custos))]:
            quantidade = min(quantidade_restante, int(residual[destino]))
            nova_alocacao[cliente, destino] += quantidade
            residual[destino] -= quantidade
            quantidade_restante -= quantidade
            destinos_afetados.add(int(destino))
            penalidades[destino] = 0
            if quantidade_restante == 0:
                break

    if reposicao is not None and reposicao not in destinos_afetados:
        novas_abertas[reposicao] = 0
    return Reparo(nova_alocacao, novas_abertas, origem, destinos_afetados)


# ---------------------------------------------------------------------------
# Graphs: conflict graph, links and min-cost flow
# ---------------------------------------------------------------------------


def criar_grafo_conflitos(instancia: Instancia) -> nx.Graph:
    """Build the conflict graph.

    Parameters
    ----------
    instancia : Instancia
        Problem data.

    Returns
    -------
    nx.Graph
        One vertex per customer and one edge per conflicting pair.
    """
    grafo = nx.Graph()
    grafo.add_nodes_from(range(instancia.numero_clientes))
    grafo.add_edges_from(instancia.pares_conflitantes)
    return grafo


def resolver_rede_transporte(
    instancia: Instancia, grafo_conflitos: nx.Graph, ligacoes: Ligacoes
) -> tuple[Alocacao, VetorInteiro, int] | None:
    """Find the cheapest transport that uses only the given links.

    A facility is open when it has at least one link. The network has a
    source that supplies the total demand, an arc from the source to each
    open facility with its capacity, and an arc from each facility to each
    linked customer with the transport cost. The min-cost flow gives the best
    allocation for these links.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    ligacoes : Ligacoes
        Customers each facility may serve; no facility may link two customers
        in conflict.

    Returns
    -------
    tuple[Alocacao, VetorInteiro, int] | None
        Allocation, open facilities and total cost, or None when the links
        cannot carry the whole demand.

    Raises
    ------
    ValueError
        If there is not one set per facility or a set holds a conflict.
    """
    if len(ligacoes) != instancia.numero_facilidades:
        raise ValueError("Informe um conjunto de ligações por facilidade.")
    for atendidos in ligacoes:
        for cliente in atendidos:
            if cliente not in grafo_conflitos or not atendidos.isdisjoint(
                grafo_conflitos[cliente]
            ):
                raise ValueError(
                    "As ligações têm um cliente inválido ou um conflito."
                )

    abertas = np.array([int(bool(atendidos)) for atendidos in ligacoes], dtype=int)
    demanda_total = int(instancia.demandas.sum())
    clientes_ligados = set().union(*ligacoes)
    sem_ligacao = any(
        demanda > 0 and cliente not in clientes_ligados
        for cliente, demanda in enumerate(instancia.demandas.tolist())
    )
    if int(instancia.capacidades @ abertas) < demanda_total or sem_ligacao:
        return None

    fonte = ("fonte", 0)
    rede = nx.DiGraph()
    rede.add_node(fonte, demand=-demanda_total)
    rede.add_nodes_from(
        (("cliente", cliente), {"demand": demanda})
        for cliente, demanda in enumerate(instancia.demandas.tolist())
    )
    for facilidade, atendidos in enumerate(ligacoes):
        if not atendidos:
            continue
        no_facilidade = ("facilidade", facilidade)
        rede.add_edge(
            fonte,
            no_facilidade,
            capacity=int(instancia.capacidades[facilidade]),
            weight=0,
        )
        for cliente in sorted(atendidos):
            rede.add_edge(
                no_facilidade,
                ("cliente", cliente),
                capacity=int(instancia.demandas[cliente]),
                weight=int(instancia.custos_transporte[cliente, facilidade]),
            )

    try:
        custo_transporte, fluxo = nx.network_simplex(rede)
    except nx.NetworkXUnfeasible:
        return None

    alocacao = np.zeros(
        (instancia.numero_clientes, instancia.numero_facilidades), dtype=int
    )
    for facilidade, atendidos in enumerate(ligacoes):
        for cliente in atendidos:
            alocacao[cliente, facilidade] = fluxo[("facilidade", facilidade)][
                ("cliente", cliente)
            ]
    custo_total = int(custo_transporte) + int(instancia.custos_fixos @ abertas)
    return alocacao, abertas, custo_total


class _ArcosCandidatos:
    """Candidate links (facility, customer) grouped by transport cost.

    Parameters
    ----------
    arcos_por_custo : dict[int, list[tuple[int, int]]]
        Candidate arcs, keyed by their transport cost.
    """

    def __init__(self, arcos_por_custo: dict[int, list[tuple[int, int]]]) -> None:
        """Index the position of each arc and sort the costs."""
        self.arcos_por_custo = arcos_por_custo
        self.posicoes = {
            arco: posicao
            for arcos in arcos_por_custo.values()
            for posicao, arco in enumerate(arcos)
        }
        self.custos_ordenados = sorted(arcos_por_custo)

    def __bool__(self) -> bool:
        """Whether any candidate arc is left.

        Returns
        -------
        bool
            True while at least one arc remains.
        """
        return bool(self.arcos_por_custo)

    def sortear(
        self, alpha: float, gerador_aleatorio: random.Random
    ) -> tuple[int, int]:
        """Draw an arc from the restricted list of cheapest costs.

        The list keeps the costs within ``alpha`` of the range between the
        cheapest and the most expensive arc. A cost is drawn with weight equal
        to its number of arcs, then one of its arcs is drawn uniformly.

        Parameters
        ----------
        alpha : float
            Width of the list, from 0 to 1.
        gerador_aleatorio : random.Random
            Random number generator.

        Returns
        -------
        tuple[int, int]
            The drawn arc, as (facility, customer).
        """
        menor_custo, maior_custo = (
            self.custos_ordenados[0],
            self.custos_ordenados[-1],
        )
        limite = menor_custo + alpha * (maior_custo - menor_custo)
        custos_na_lista = self.custos_ordenados[
            : bisect_right(self.custos_ordenados, limite)
        ]
        pesos = [len(self.arcos_por_custo[custo]) for custo in custos_na_lista]
        custo = gerador_aleatorio.choices(custos_na_lista, weights=pesos)[0]
        return gerador_aleatorio.choice(self.arcos_por_custo[custo])

    def retirar(self, arco: tuple[int, int], custo: int) -> None:
        """Remove an arc, if it is still a candidate.

        Parameters
        ----------
        arco : tuple[int, int]
            Arc as (facility, customer).
        custo : int
            Transport cost of the arc.
        """
        posicao = self.posicoes.pop(arco, None)
        if posicao is None:
            return
        arcos = self.arcos_por_custo[custo]
        ultimo_arco = arcos.pop()
        if posicao < len(arcos):
            arcos[posicao] = ultimo_arco
            self.posicoes[ultimo_arco] = posicao
        if not arcos:
            del self.arcos_por_custo[custo]
            indice = bisect_right(self.custos_ordenados, custo) - 1
            self.custos_ordenados.pop(indice)


def construir_ligacoes_grasp(
    instancia: Instancia,
    grafo_conflitos: nx.Graph,
    disponiveis: VetorInteiro,
    clientes_com_demanda: list[int],
    gerador_aleatorio: random.Random,
) -> Ligacoes | None:
    """GRASP construction of the links of each facility.

    The links start as the customers served in a GRASP construction. Then
    new links are added from the used facilities to other customers, drawn
    from a restricted list of the cheapest arcs, until no arc that respects
    the conflicts is left.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    disponiveis : VetorInteiro
        Binary vector of the facilities that may be used.
    clientes_com_demanda : list[int]
        Customers with positive demand.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Ligacoes | None
        Links of each facility, or None when the construction gets stuck.
    """
    alocacao = construir_solucao_grasp(
        instancia, disponiveis, clientes_com_demanda, gerador_aleatorio
    )
    if alocacao is None:
        return None

    ligacoes = [
        set(np.flatnonzero(alocacao[:, facilidade]).tolist())
        for facilidade in range(instancia.numero_facilidades)
    ]
    arcos_por_custo: dict[int, list[tuple[int, int]]] = {}
    for facilidade, atendidos in enumerate(ligacoes):
        if not atendidos:
            continue
        proibidos = atendidos.union(
            *(grafo_conflitos[cliente] for cliente in atendidos)
        )
        for cliente in clientes_com_demanda:
            if cliente not in proibidos:
                custo = int(instancia.custos_transporte[cliente, facilidade])
                arcos_por_custo.setdefault(custo, []).append((facilidade, cliente))

    arcos = _ArcosCandidatos(arcos_por_custo)
    while arcos:
        facilidade, cliente = arcos.sortear(ALPHA_ARCOS, gerador_aleatorio)
        ligacoes[facilidade].add(cliente)
        for removido in (cliente, *grafo_conflitos[cliente]):
            custo = int(instancia.custos_transporte[removido, facilidade])
            arcos.retirar((facilidade, removido), custo)

    return tuple(frozenset(atendidos) for atendidos in ligacoes)


def _propor_ligacoes(
    instancia: Instancia,
    grafo_conflitos: nx.Graph,
    ligacoes: Ligacoes,
    clientes_com_demanda: list[int],
    gerador_aleatorio: random.Random,
) -> Ligacoes | None:
    """Change the links of one random facility.

    One move out of five empties the facility, which closes it. One removes a
    random customer from it. The other three add a random customer and drop
    the customers in conflict with it.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    ligacoes : Ligacoes
        Current links.
    clientes_com_demanda : list[int]
        Customers with positive demand.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Ligacoes | None
        New links, or None when the move changes nothing.
    """
    facilidade = gerador_aleatorio.randrange(instancia.numero_facilidades)
    if instancia.capacidades[facilidade] == 0 or not clientes_com_demanda:
        return None

    atendidos = ligacoes[facilidade]
    movimento = gerador_aleatorio.randrange(5)
    if movimento == 0:
        novos_atendidos: frozenset[int] = frozenset()
    elif movimento == 1:
        if not atendidos:
            return None
        removido = gerador_aleatorio.choice(sorted(atendidos))
        novos_atendidos = atendidos - {removido}
    else:
        adicionado = gerador_aleatorio.choice(clientes_com_demanda)
        conflitantes = frozenset(grafo_conflitos[adicionado])
        novos_atendidos = (atendidos - conflitantes) | {adicionado}

    if novos_atendidos == atendidos:
        return None
    return ligacoes[:facilidade] + (novos_atendidos,) + ligacoes[facilidade + 1 :]


def _reparar_ligacoes(
    grafo_conflitos: nx.Graph, ligacoes: Ligacoes, reparo: Reparo
) -> Ligacoes:
    """Update the links after a facility is closed or replaced.

    The closed facility loses all links. Each facility that received load
    keeps the customers it now serves, plus its old links that do not
    conflict with them.

    Parameters
    ----------
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    ligacoes : Ligacoes
        Links before the move.
    reparo : Reparo
        Result of the close or replace move.

    Returns
    -------
    Ligacoes
        Links after the move.
    """
    novas_ligacoes = list(ligacoes)
    novas_ligacoes[reparo.fechada] = frozenset()
    for facilidade in reparo.destinos_afetados:
        obrigatorios = frozenset(
            np.flatnonzero(reparo.alocacao[:, facilidade]).tolist()
        )
        proibidos: set[int] = set().union(
            *(grafo_conflitos[cliente] for cliente in obrigatorios)
        )
        novas_ligacoes[facilidade] = obrigatorios | (
            ligacoes[facilidade] - proibidos
        )
    return tuple(novas_ligacoes)


def vizinho_ligacoes(
    instancia: Instancia,
    grafo_conflitos: nx.Graph,
    ligacoes: Ligacoes,
    alocacao: Alocacao,
    abertas: VetorInteiro,
    clientes_com_demanda: list[int],
    gerador_aleatorio: random.Random,
) -> Ligacoes | None:
    """Draw a neighbour of the GRASP with graphs.

    With probability ``PROBABILIDADE_FECHAMENTO``, a facility is closed or
    replaced on the current allocation and the links are repaired. Otherwise,
    or if that fails, the links of one facility are changed.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    ligacoes : Ligacoes
        Current links.
    alocacao : Alocacao
        Allocation given by the flow on the current links.
    abertas : VetorInteiro
        Binary vector of open facilities.
    clientes_com_demanda : list[int]
        Customers with positive demand.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Ligacoes | None
        New links, or None when the drawn move changes nothing.
    """
    if gerador_aleatorio.random() < PROBABILIDADE_FECHAMENTO:
        reparo = propor_fechamento_ou_troca(
            instancia, alocacao, abertas, gerador_aleatorio
        )
        if reparo is not None:
            return _reparar_ligacoes(grafo_conflitos, ligacoes, reparo)
    return _propor_ligacoes(
        instancia, grafo_conflitos, ligacoes, clientes_com_demanda, gerador_aleatorio
    )


@dataclass(eq=False)
class SolucaoLigacoes:
    """Links and their solution on the transport network.

    Attributes
    ----------
    ligacoes : Ligacoes
        Customers each facility may serve.
    alocacao : Alocacao
        Cheapest allocation using these links.
    abertas : VetorInteiro
        Binary vector of open facilities.
    custo : int
        Total cost of the solution.
    """

    ligacoes: Ligacoes
    alocacao: Alocacao
    abertas: VetorInteiro
    custo: int


def construir_solucao_ligacoes(
    instancia: Instancia,
    grafo_conflitos: nx.Graph,
    disponiveis: VetorInteiro,
    clientes_com_demanda: list[int],
    gerador_aleatorio: random.Random,
) -> SolucaoLigacoes | None:
    """Build GRASP links and solve their transport network.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    disponiveis : VetorInteiro
        Binary vector of facilities available to the construction.
    clientes_com_demanda : list[int]
        Customers with positive demand.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    SolucaoLigacoes | None
        Unrecorded solution, or None if the construction or the flow fails.
    """
    ligacoes = construir_ligacoes_grasp(
        instancia,
        grafo_conflitos,
        disponiveis,
        clientes_com_demanda,
        gerador_aleatorio,
    )
    if ligacoes is None:
        return None
    solucao = resolver_rede_transporte(instancia, grafo_conflitos, ligacoes)
    if solucao is None:
        return None
    return SolucaoLigacoes(ligacoes, *solucao)


def busca_local_ligacoes(
    instancia: Instancia,
    grafo_conflitos: nx.Graph,
    solucao: SolucaoLigacoes,
    clientes_com_demanda: list[int],
    passos: int,
    gerador_aleatorio: random.Random,
    registro: "RegistroRodada",
) -> SolucaoLigacoes:
    """Draw link neighbours and accept only improvements.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    grafo_conflitos : nx.Graph
        Conflict graph of the customers.
    solucao : SolucaoLigacoes
        Starting solution.
    clientes_com_demanda : list[int]
        Customers with positive demand.
    passos : int
        Maximum number of neighbours to draw.
    gerador_aleatorio : random.Random
        Random number generator.
    registro : RegistroRodada
        Run record for feasible neighbours.

    Returns
    -------
    SolucaoLigacoes
        Best solution reached by the local search.

    Raises
    ------
    FimDaRodada
        When a feasible evaluation reaches the deadline.
    """
    ligacoes = solucao.ligacoes
    alocacao, abertas, custo_atual = solucao.alocacao, solucao.abertas, solucao.custo
    for _passo in range(passos):
        if not clientes_com_demanda:
            break
        novas_ligacoes = vizinho_ligacoes(
            instancia,
            grafo_conflitos,
            ligacoes,
            alocacao,
            abertas,
            clientes_com_demanda,
            gerador_aleatorio,
        )
        if novas_ligacoes is None:
            continue
        vizinho = resolver_rede_transporte(
            instancia, grafo_conflitos, novas_ligacoes
        )
        if vizinho is None:
            continue
        alocacao_vizinha, abertas_vizinhas, custo_vizinho = vizinho
        registro.registrar(custo_vizinho, alocacao_vizinha, abertas_vizinhas)
        if custo_vizinho < custo_atual:
            ligacoes = novas_ligacoes
            alocacao, abertas = alocacao_vizinha, abertas_vizinhas
            custo_atual = custo_vizinho
    return SolucaoLigacoes(ligacoes, alocacao, abertas, custo_atual)


# ---------------------------------------------------------------------------
# Path relinking
# ---------------------------------------------------------------------------


E = TypeVar("E")


M = TypeVar("M")


DISTANCIA_MINIMA_GUIA = 2
"""Smallest distance at which a guide can have an intermediate solution."""


@dataclass(eq=False)
class SolucaoElite(Generic[E]):
    """A search state and its known cost.

    Attributes
    ----------
    estado : E
        State used by the search representation.
    custo : int
        Total cost of the solution.
    """

    estado: E
    custo: int


def reconectar(
    ponta_a: SolucaoElite[E],
    ponta_b: SolucaoElite[E],
    diferencas: Callable[[E, E], list[M]],
    aplicar: Callable[[E, E, M], E],
    avaliar: Callable[[E], int | None],
    maximo_passos: int,
    amostra: int,
    gerador_aleatorio: random.Random,
) -> SolucaoElite[E] | None:
    """Walk from both ends alternately and keep the best intermediate solution.

    The cheaper end moves first. Each step takes the best feasible sampled
    move, even if it raises the cost. If all sampled intermediate states are
    infeasible, the first one becomes the next position on the path. The
    original endpoints have known costs and are excluded from evaluation.

    Parameters
    ----------
    ponta_a, ponta_b : SolucaoElite[E]
        Endpoints of the path.
    diferencas : callable
        Generate moves from the current state towards the target state.
    aplicar : callable
        Given the current state, target and move, return a new state that
        agrees with the target on more attributes and preserves their matches.
    avaliar : callable
        Record the evaluated state and return its cost, or None if infeasible.
    maximo_passos : int
        Maximum number of steps along the path.
    amostra : int
        Maximum number of moves to draw at each step.
    gerador_aleatorio : random.Random
        Random number generator for sampling moves.

    Returns
    -------
    SolucaoElite[E] | None
        Cheapest feasible state evaluated along the path, if one was found.
    """
    melhor, pior = sorted((ponta_a, ponta_b), key=lambda ponta: ponta.custo)
    frentes = [melhor.estado, pior.estado]
    lado = 0
    caminho = None
    for _ in range(maximo_passos):
        movel, alvo = frentes[lado], frentes[1 - lado]
        movimentos = diferencas(movel, alvo)
        sorteados = gerador_aleatorio.sample(
            movimentos, min(amostra, len(movimentos))
        )
        vizinhas = (aplicar(movel, alvo, movimento) for movimento in sorteados)
        opcoes = [vizinha for vizinha in vizinhas if vizinha != alvo]
        if not opcoes:
            break

        melhor_opcao = None
        for vizinha in opcoes:
            custo = avaliar(vizinha)
            if custo is not None and (
                melhor_opcao is None or custo < melhor_opcao.custo
            ):
                melhor_opcao = SolucaoElite(vizinha, custo)
        frentes[lado] = (
            melhor_opcao.estado if melhor_opcao is not None else opcoes[0]
        )
        if melhor_opcao is not None and (
            caminho is None or melhor_opcao.custo < caminho.custo
        ):
            caminho = melhor_opcao
        lado = 1 - lado
    return caminho


def atualizar_elite(
    elite: list[SolucaoElite[E]],
    candidata: SolucaoElite[E],
    distancia: Callable[[E, E], int],
    tamanho: int,
    diferenca_minima: int,
) -> bool:
    """Offer a distinct solution to the elite pool, changing it in place.

    A full pool accepts a candidate that beats its best solution, or one
    that beats its worst and meets the distance threshold for every member.
    Among the members that cost more than the candidate, the closest one
    leaves. Ties are broken in favour of removing the more expensive one.

    Parameters
    ----------
    elite : list of SolucaoElite[E]
        Current pool.
    candidata : SolucaoElite[E]
        Solution offered to the pool.
    distancia : callable
        Number of differing attributes between two states.
    tamanho : int
        Positive capacity of the pool.
    diferenca_minima : int
        Minimum distance required for a candidate that does not beat the best.

    Returns
    -------
    bool
        Whether the candidate entered the pool.
    """
    distancias = [distancia(candidata.estado, outra.estado) for outra in elite]
    if 0 in distancias:
        return False
    if len(elite) < tamanho:
        elite.append(candidata)
        return True

    supera_melhor = candidata.custo < min(outra.custo for outra in elite)
    diferente = (
        candidata.custo < max(outra.custo for outra in elite)
        and min(distancias) >= diferenca_minima
    )
    if not (supera_melhor or diferente):
        return False

    mais_caras = (
        indice for indice, outra in enumerate(elite) if outra.custo > candidata.custo
    )
    sai = min(
        mais_caras, key=lambda indice: (distancias[indice], -elite[indice].custo)
    )
    elite[sai] = candidata
    return True


def sortear_guia(
    elite: list[SolucaoElite[E]],
    estado: E,
    distancia: Callable[[E, E], int],
    gerador_aleatorio: random.Random,
) -> SolucaoElite[E] | None:
    """Draw an elite guide with probability proportional to its distance.

    Parameters
    ----------
    elite : list of SolucaoElite[E]
        Current pool.
    estado : E
        State to be relinked with the guide.
    distancia : callable
        Number of differing attributes between two states.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    SolucaoElite[E] | None
        Guide that differs on at least two attributes, if available.
    """
    candidatas = [
        (outra, diferenca)
        for outra in elite
        if (diferenca := distancia(estado, outra.estado)) >= DISTANCIA_MINIMA_GUIA
    ]
    if not candidatas:
        return None
    solucoes, pesos = zip(*candidatas)
    return gerador_aleatorio.choices(solucoes, weights=pesos)[0]


# ---------------------------------------------------------------------------
# Run control
# ---------------------------------------------------------------------------


class FimDaRodada(Exception):
    """Raised when the time budget of a run is over."""


class RegistroRodada:
    """Record the best initial cost, best solution and evaluation count."""

    def __init__(self, limite_s: int) -> None:
        self.inicio = perf_counter()
        self.prazo = self.inicio + limite_s
        self.valores: tuple[
            int | None, int | None, int, Alocacao | None, VetorInteiro | None
        ] = (
            None,
            None,
            0,
            None,
            None,
        )

    @property
    def melhor_custo(self) -> int | None:
        """Best cost recorded so far."""
        return self.valores[1]

    def fracao_consumida(self) -> float:
        """Fraction of the time budget already used."""
        return (perf_counter() - self.inicio) / (self.prazo - self.inicio)

    def verificar_prazo(self) -> None:
        """Stop the run if the deadline has passed."""
        if perf_counter() >= self.prazo:
            raise FimDaRodada

    def registrar(
        self,
        custo: int,
        alocacao: Alocacao,
        abertas: VetorInteiro,
        *,
        inicial: bool = False,
    ) -> int:
        """Record the evaluation and return its cost."""
        self.verificar_prazo()
        bini, best, avaliacoes, melhor_alocacao, melhores_abertas = self.valores
        if inicial and (bini is None or custo < bini):
            bini = custo
        if best is None or custo < best:
            best, melhor_alocacao, melhores_abertas = (
                custo,
                alocacao.copy(),
                abertas.copy(),
            )
        # Publish the entire record at once in case the timer interrupts this call.
        self.valores = bini, best, avaliacoes + 1, melhor_alocacao, melhores_abertas
        return custo

    def avaliar(
        self,
        instancia: Instancia,
        alocacao: Alocacao,
        abertas: VetorInteiro,
        *,
        inicial: bool = False,
    ) -> int:
        """Compute the cost of a solution and record it."""
        custo = custo_solucao(instancia, alocacao, abertas)
        return self.registrar(custo, alocacao, abertas, inicial=inicial)


def encerrar_por_tempo(_sinal, _quadro) -> None:
    raise FimDaRodada


def executar_rodada(
    metodo, instancia: Instancia, semente: int, limite_s: int
) -> dict:
    """Run one method with a real-time alarm and return its CSV statistics."""
    if limite_s <= 0:
        raise ValueError("O limite de tempo deve ser positivo.")
    if any(signal.getitimer(signal.ITIMER_REAL)):
        raise RuntimeError("Já existe um alarme ativo no processo.")

    anterior = signal.signal(signal.SIGALRM, encerrar_por_tempo)
    registro = RegistroRodada(limite_s)
    try:
        try:
            signal.setitimer(
                signal.ITIMER_REAL, max(registro.prazo - perf_counter(), 1e-9)
            )
            metodo(instancia, semente, registro)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except FimDaRodada:
        pass
    finally:
        tempo = perf_counter() - registro.inicio
        signal.signal(signal.SIGALRM, anterior)

    bini, best, avaliacoes, alocacao, abertas = registro.valores
    if alocacao is not None and abertas is not None:
        erros = erros_da_solucao(instancia, alocacao, abertas)
        if erros:
            raise ValueError("Solução inviável: " + "; ".join(erros))
        if custo_solucao(instancia, alocacao, abertas) != best:
            raise ValueError("Custo registrado diverge do custo da alocação.")
    return {"Ini": bini, "Best": best, "Tempo_s": tempo, "Avaliacoes": avaliacoes}


# ---------------------------------------------------------------------------
# GRASP with graphs and path relinking
# ---------------------------------------------------------------------------


PASSOS_BUSCA_LOCAL = 80
"""Neighbours drawn in the local search of each restart."""


TAMANHO_ELITE_GRASP = 10
"""Maximum number of link states in the elite pool."""


DIFERENCA_MINIMA_GRASP = 2
"""Minimum distance for a candidate that does not beat the best elite cost."""


PASSOS_RECONEXAO_GRASP = 20
"""Maximum steps in each path relinking call."""


AMOSTRA_RECONEXAO_GRASP = 8
"""Maximum moves sampled at each relinking step."""


def diferencas_ligacoes(a: Ligacoes, b: Ligacoes) -> list[int]:
    """List the facilities with different customer sets.

    Parameters
    ----------
    a, b : Ligacoes
        Link states of the same instance.

    Returns
    -------
    list of int
        Indices of the facilities where the links differ.
    """
    return [facilidade for facilidade, (x, y) in enumerate(zip(a, b)) if x != y]


def aplicar_ligacao(corrente: Ligacoes, alvo: Ligacoes, facilidade: int) -> Ligacoes:
    """Copy the target's links at one facility.

    Parameters
    ----------
    corrente, alvo : Ligacoes
        Current and target link states.
    facilidade : int
        Index of the facility whose customer set is copied.

    Returns
    -------
    Ligacoes
        Link state after replacing the chosen customer set.
    """
    return corrente[:facilidade] + (alvo[facilidade],) + corrente[facilidade + 1 :]


def distancia_ligacoes(a: Ligacoes, b: Ligacoes) -> int:
    """Count the facilities with different customer sets.

    Parameters
    ----------
    a, b : Ligacoes
        Link states of the same instance.

    Returns
    -------
    int
        Number of facilities where the links differ.
    """
    return sum(x != y for x, y in zip(a, b))


def _reconectar_ligacoes(
    otimo: SolucaoElite[Ligacoes],
    guia: SolucaoElite[Ligacoes],
    instancia: Instancia,
    grafo_conflitos: nx.Graph,
    gerador_aleatorio: random.Random,
    registro: RegistroRodada,
) -> SolucaoLigacoes | None:
    """Relink two states and retain the allocation of the best intermediate."""
    melhor: SolucaoLigacoes | None = None

    def avaliar(ligacoes: Ligacoes) -> int | None:
        nonlocal melhor
        solucao = resolver_rede_transporte(instancia, grafo_conflitos, ligacoes)
        if solucao is None:
            registro.verificar_prazo()
            return None
        alocacao, abertas, custo = solucao
        registro.registrar(custo, alocacao, abertas)
        # Match the relinking engine's strict improvement rule, including ties.
        if melhor is None or custo < melhor.custo:
            melhor = SolucaoLigacoes(ligacoes, alocacao, abertas, custo)
        return custo

    reconectar(
        otimo,
        guia,
        diferencas_ligacoes,
        aplicar_ligacao,
        avaliar,
        PASSOS_RECONEXAO_GRASP,
        AMOSTRA_RECONEXAO_GRASP,
        gerador_aleatorio,
    )
    return melhor


def _buscar_grasp_pr_grafos(
    instancia: Instancia, semente: int, registro: RegistroRodada
) -> None:
    """Run GRASP restarts and relink each local optimum with an elite guide."""
    gerador_aleatorio = random.Random(semente)
    grafo_conflitos = criar_grafo_conflitos(instancia)
    clientes_com_demanda = np.flatnonzero(instancia.demandas).tolist()
    abertas_pela_razao = facilidades_abertas_por_razao(instancia)
    todas = np.ones(instancia.numero_facilidades, dtype=int)
    elite: list[SolucaoElite[Ligacoes]] = []

    for reinicio in count():
        registro.verificar_prazo()
        disponiveis = abertas_pela_razao if reinicio % 2 == 0 else todas
        solucao = construir_solucao_ligacoes(
            instancia,
            grafo_conflitos,
            disponiveis,
            clientes_com_demanda,
            gerador_aleatorio,
        )
        if solucao is None:
            continue
        registro.registrar(
            solucao.custo, solucao.alocacao, solucao.abertas, inicial=True
        )
        solucao = busca_local_ligacoes(
            instancia,
            grafo_conflitos,
            solucao,
            clientes_com_demanda,
            PASSOS_BUSCA_LOCAL,
            gerador_aleatorio,
            registro,
        )

        otimo = SolucaoElite(solucao.ligacoes, solucao.custo)
        candidatas = [otimo]
        guia = sortear_guia(
            elite, otimo.estado, distancia_ligacoes, gerador_aleatorio
        )
        if guia is not None:
            religada = _reconectar_ligacoes(
                otimo,
                guia,
                instancia,
                grafo_conflitos,
                gerador_aleatorio,
                registro,
            )
            if religada is not None:
                registro.verificar_prazo()
                solucao = busca_local_ligacoes(
                    instancia,
                    grafo_conflitos,
                    religada,
                    clientes_com_demanda,
                    PASSOS_BUSCA_LOCAL,
                    gerador_aleatorio,
                    registro,
                )
                candidatas.append(SolucaoElite(solucao.ligacoes, solucao.custo))
        for candidata in candidatas:
            atualizar_elite(
                elite,
                candidata,
                distancia_ligacoes,
                TAMANHO_ELITE_GRASP,
                DIFERENCA_MINIMA_GRASP,
            )


# ---------------------------------------------------------------------------
# Genetic algorithm
# ---------------------------------------------------------------------------


TAMANHO_POPULACAO = 32
"""Number of individuals in each generation."""


BONUS_FAVORITA = 4.0
"""Score advantage given to the favourite facility of a customer."""


JANELA_INICIAL_FAVORITAS = 12
"""Favourites of the initial population come from this many best options."""


SEM_FAVORITA = -1
"""Marks a customer without a favourite facility."""


PROBABILIDADE_LISTA_POR_NOTA = 0.75
"""Chance of drawing a favourite by score instead of by transport cost."""


ESTAGNACAO_PARA_IMIGRANTES = 25
"""Generations without improvement that raise the immigrant rate."""


ACRESCIMO_IMIGRANTES = 0.08
"""Increase of the immigrant rate under stagnation."""


TAXA_MAXIMA_IMIGRANTES = 0.30
"""Upper bound of the immigrant rate under stagnation."""


@dataclass(frozen=True)
class Fase:
    """Parameters of one phase of the search.

    Attributes
    ----------
    nome : str
        Name of the phase.
    ate_fracao_do_tempo : float
        The phase lasts until this fraction of the time budget.
    tamanho_torneio : int
        Individuals compared in each tournament.
    taxa_imigrantes : float
        Chance that a new individual is a random immigrant.
    probabilidade_mutacao_ordem : float
        Chance of swapping two customers in the order.
    probabilidade_mutacao_favoritas : float
        Chance of drawing new favourites for some customers.
    janela_favoritas : int
        New favourites come from this many best options of the customer.
    maximo_clientes_mutados : int
        Upper bound on the customers that get a new favourite.
    """

    nome: str
    ate_fracao_do_tempo: float
    tamanho_torneio: int
    taxa_imigrantes: float
    probabilidade_mutacao_ordem: float
    probabilidade_mutacao_favoritas: float
    janela_favoritas: int
    maximo_clientes_mutados: int


FASES = (
    Fase("Exploração", 0.35, 2, 0.22, 0.55, 0.85, 12, 12),
    Fase("Transição", 0.75, 3, 0.10, 0.35, 0.70, 8, 6),
    Fase("Intensificação", 1.0, 5, 0.03, 0.20, 0.55, 4, 2),
)
"""Phases of the search, from exploration to intensification."""


@dataclass(frozen=True)
class Cromossomo:
    """Encoding of a solution.

    Attributes
    ----------
    ordem : tuple[int, ...]
        Order in which customers are served.
    favoritas : tuple[int, ...]
        Favourite facility of each customer, or ``SEM_FAVORITA``.
    """

    ordem: tuple[int, ...]
    favoritas: tuple[int, ...]


class Individuo(NamedTuple):
    """Chromosome together with the cost of its decoded solution."""

    custo: int
    cromossomo: Cromossomo


Intensificacao = Callable[[list[Individuo], random.Random], list[Individuo]]
"""Optional rule that refines a completed generation using the run's generator."""


@dataclass(frozen=True, eq=False)
class Preferencias:
    """Facilities of each customer sorted from best to worst.

    Only facilities with positive capacity are listed.

    Attributes
    ----------
    por_nota : NDArray[np.int_]
        One row per customer, sorted by transport cost plus fixed cost per
        unit of capacity.
    por_transporte : NDArray[np.int_]
        One row per customer, sorted by transport cost only.
    """

    por_nota: NDArray[np.int_]
    por_transporte: NDArray[np.int_]


def evoluir(
    instancia: Instancia,
    semente: int,
    registro: RegistroRodada,
    intensificar: Intensificacao | None = None,
) -> None:
    """Build the initial population and evolve it until the run stops.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    semente : int
        Seed of the random number generator.
    registro : RegistroRodada
        Run record, which keeps the best solution and stops the loop at the
        deadline.
    intensificar : Intensificacao | None, optional
        Rule that receives each completed generation and the random number
        generator, and returns the population for the next generation.

    Raises
    ------
    FimDaRodada
        When the time budget is over.
    """
    gerador_aleatorio = random.Random(semente)
    preferencias = _calcular_preferencias(instancia)
    ordem_prioritaria = tuple(
        sorted(
            range(instancia.numero_clientes),
            key=lambda cliente: (
                -len(instancia.conflitos[cliente]),
                -instancia.demandas[cliente],
                cliente,
            ),
        )
    )

    populacao: list[Individuo] = []
    for tentativa in count():
        cromossomo = _gerar_cromossomo(
            instancia,
            preferencias,
            ordem_prioritaria,
            tentativa,
            JANELA_INICIAL_FAVORITAS,
            gerador_aleatorio,
        )
        custo = avaliar_cromossomo(instancia, cromossomo, registro, inicial=True)
        if custo is not None:
            populacao.append(Individuo(custo, cromossomo))
            if len(populacao) == TAMANHO_POPULACAO:
                break

    geracoes_sem_melhora = 0
    while True:
        fracao_consumida = registro.fracao_consumida()
        if fracao_consumida >= 1:
            raise FimDaRodada
        indice_fase = _indice_fase(fracao_consumida)
        fase = FASES[indice_fase]
        melhor_custo_anterior = registro.melhor_custo

        taxa_imigrantes = fase.taxa_imigrantes
        ultima_fase = indice_fase == len(FASES) - 1
        if not ultima_fase and geracoes_sem_melhora >= ESTAGNACAO_PARA_IMIGRANTES:
            taxa_imigrantes = min(
                TAXA_MAXIMA_IMIGRANTES, taxa_imigrantes + ACRESCIMO_IMIGRANTES
            )

        nova_populacao = [min(populacao, key=lambda individuo: individuo.custo)]
        while len(nova_populacao) < TAMANHO_POPULACAO:
            if gerador_aleatorio.random() < taxa_imigrantes:
                filho = _gerar_cromossomo(
                    instancia,
                    preferencias,
                    ordem_prioritaria,
                    gerador_aleatorio.randrange(1, 4),
                    fase.janela_favoritas,
                    gerador_aleatorio,
                )
            else:
                pai = _torneio(populacao, fase.tamanho_torneio, gerador_aleatorio)
                mae = _torneio(populacao, fase.tamanho_torneio, gerador_aleatorio)
                filho = _cruzar(pai, mae, gerador_aleatorio)
                filho = _mutar(
                    filho,
                    preferencias,
                    fase,
                    geracoes_sem_melhora,
                    gerador_aleatorio,
                )
            custo = avaliar_cromossomo(instancia, filho, registro)
            if custo is not None:
                nova_populacao.append(Individuo(custo, filho))
        populacao = nova_populacao
        if intensificar is not None:
            populacao = intensificar(populacao, gerador_aleatorio)

        if registro.melhor_custo == melhor_custo_anterior:
            geracoes_sem_melhora += 1
        else:
            geracoes_sem_melhora = 0


def _calcular_preferencias(instancia: Instancia) -> Preferencias:
    """Sort the facilities of each customer by score and by transport cost.

    Parameters
    ----------
    instancia : Instancia
        Problem data.

    Returns
    -------
    Preferencias
        Sorted facilities of each customer; ties keep the index order.
    """
    ativas = np.flatnonzero(instancia.capacidades > 0)
    custo_por_capacidade = (
        instancia.custos_fixos[ativas] / instancia.capacidades[ativas]
    )
    transporte = instancia.custos_transporte[:, ativas]
    por_nota = ativas[
        np.argsort(transporte + custo_por_capacidade, axis=1, kind="stable")
    ]
    por_transporte = ativas[np.argsort(transporte, axis=1, kind="stable")]
    return Preferencias(por_nota=por_nota, por_transporte=por_transporte)


def _indice_fase(fracao_consumida: float) -> int:
    """Phase that corresponds to the fraction of time already used.

    Parameters
    ----------
    fracao_consumida : float
        Fraction of the time budget already used.

    Returns
    -------
    int
        Index of the phase in ``FASES``.
    """
    for indice, fase in enumerate(FASES[:-1]):
        if fracao_consumida < fase.ate_fracao_do_tempo:
            return indice
    return len(FASES) - 1


def _decodificar(instancia: Instancia, cromossomo: Cromossomo) -> Alocacao | None:
    """Turn a chromosome into an allocation with the greedy construction.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    cromossomo : Cromossomo
        Chromosome to decode.

    Returns
    -------
    Alocacao | None
        The allocation, or None when some customer runs out of eligible
        facilities.
    """
    todas = np.ones(instancia.numero_facilidades, dtype=int)
    escolher = partial(
        _escolher_com_favorita, instancia=instancia, favoritas=cromossomo.favoritas
    )
    return construir_alocacao(instancia, todas, cromossomo.ordem, escolher)


def _escolher_com_favorita(
    cliente: int,
    candidatas: VetorInteiro,
    residual: VetorInteiro,
    *,
    instancia: Instancia,
    favoritas: tuple[int, ...],
) -> int:
    """Pick the facility with the lowest score, or the customer's favourite.

    The score is the transport cost, plus the fixed cost per unit of capacity
    while the facility is unused. The favourite wins when it is eligible and
    its score minus ``BONUS_FAVORITA`` is below the best score.

    Parameters
    ----------
    cliente : int
        Customer being served.
    candidatas : VetorInteiro
        Eligible facilities.
    residual : VetorInteiro
        Residual capacity of every facility.
    instancia : Instancia
        Problem data.
    favoritas : tuple[int, ...]
        Favourite facility of each customer, or ``SEM_FAVORITA``.

    Returns
    -------
    int
        Chosen facility.
    """
    capacidades = instancia.capacidades[candidatas]
    ainda_sem_uso = residual[candidatas] == capacidades
    notas = (
        instancia.custos_transporte[cliente, candidatas]
        + instancia.custos_fixos[candidatas] * ainda_sem_uso / capacidades
    )
    posicao_melhor = int(np.argmin(notas))
    favorita = favoritas[cliente]
    if favorita != SEM_FAVORITA:
        posicao_favorita = np.flatnonzero(candidatas == favorita)
        if (
            posicao_favorita.size
            and notas[posicao_favorita[0]] - BONUS_FAVORITA < notas[posicao_melhor]
        ):
            return favorita
    return int(candidatas[posicao_melhor])


def avaliar_cromossomo(
    instancia: Instancia,
    cromossomo: Cromossomo,
    registro: RegistroRodada,
    *,
    inicial: bool = False,
) -> int | None:
    """Decode a chromosome and record the cost of its solution.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    cromossomo : Cromossomo
        Chromosome to evaluate.
    registro : RegistroRodada
        Run record.
    inicial : bool, optional
        Whether the chromosome belongs to the initial population. Default is
        False.

    Returns
    -------
    int | None
        Cost of the decoded solution, or None when decoding fails.

    Raises
    ------
    FimDaRodada
        When the time budget is over.
    """
    alocacao = _decodificar(instancia, cromossomo)
    if alocacao is None:
        registro.verificar_prazo()
        return None
    abertas = facilidades_usadas(alocacao)
    return registro.avaliar(instancia, alocacao, abertas, inicial=inicial)


def _favorita_aleatoria(
    preferencias: Preferencias,
    cliente: int,
    janela: int,
    gerador_aleatorio: random.Random,
) -> int:
    """Draw a favourite among the best options of a customer.

    The options are sorted by score with probability
    ``PROBABILIDADE_LISTA_POR_NOTA`` and by transport cost otherwise.

    Parameters
    ----------
    preferencias : Preferencias
        Sorted facilities of each customer.
    cliente : int
        Customer that gets the favourite.
    janela : int
        The favourite is drawn uniformly among this many first options.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    int
        Favourite facility, or ``SEM_FAVORITA`` when the list is empty.
    """
    if gerador_aleatorio.random() < PROBABILIDADE_LISTA_POR_NOTA:
        opcoes = preferencias.por_nota[cliente]
    else:
        opcoes = preferencias.por_transporte[cliente]
    if opcoes.size == 0:
        return SEM_FAVORITA
    return int(opcoes[gerador_aleatorio.randrange(min(janela, opcoes.size))])


def _gerar_cromossomo(
    instancia: Instancia,
    preferencias: Preferencias,
    ordem_prioritaria: tuple[int, ...],
    tentativa: int,
    janela: int,
    gerador_aleatorio: random.Random,
) -> Cromossomo:
    """Create a chromosome for the initial population or an immigrant.

    Attempt zero serves customers with more conflicts and larger demand first
    and has no favourites. Every third attempt sorts by number of conflicts
    with random ties; the others use a random order. Favourites are drawn for
    every customer except in attempt zero.

    Parameters
    ----------
    instancia : Instancia
        Problem data.
    preferencias : Preferencias
        Sorted facilities of each customer.
    ordem_prioritaria : tuple[int, ...]
        Order by number of conflicts and demand, both decreasing.
    tentativa : int
        Number of the attempt.
    janela : int
        Width of the window used to draw favourites.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Cromossomo
        The new chromosome.
    """
    numero_clientes = instancia.numero_clientes
    if tentativa == 0:
        return Cromossomo(ordem_prioritaria, (SEM_FAVORITA,) * numero_clientes)
    if tentativa % 3 == 0:
        ordem = sorted(
            range(numero_clientes),
            key=lambda cliente: (
                -len(instancia.conflitos[cliente]),
                gerador_aleatorio.random(),
            ),
        )
    else:
        ordem = list(range(numero_clientes))
        gerador_aleatorio.shuffle(ordem)
    favoritas = tuple(
        _favorita_aleatoria(preferencias, cliente, janela, gerador_aleatorio)
        for cliente in range(numero_clientes)
    )
    return Cromossomo(tuple(ordem), favoritas)


def _torneio(
    populacao: list[Individuo], tamanho: int, gerador_aleatorio: random.Random
) -> Cromossomo:
    """Select the cheapest of a few individuals drawn without replacement.

    Parameters
    ----------
    populacao : list[Individuo]
        Current population.
    tamanho : int
        Number of individuals drawn.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Cromossomo
        Chromosome of the winner.
    """
    participantes = gerador_aleatorio.sample(populacao, tamanho)
    return min(participantes, key=lambda individuo: individuo.custo).cromossomo


def _cruzar(
    pai: Cromossomo, mae: Cromossomo, gerador_aleatorio: random.Random
) -> Cromossomo:
    """Combine two parents.

    The order keeps a prefix of the father, cut at a random point, followed
    by the other customers in the order of the mother. Each favourite comes
    from the father or from the mother with equal chance.

    Parameters
    ----------
    pai : Cromossomo
        First parent.
    mae : Cromossomo
        Second parent.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Cromossomo
        The child.
    """
    if len(pai.ordem) == 1:
        return gerador_aleatorio.choice((pai, mae))
    corte = gerador_aleatorio.randrange(1, len(pai.ordem))
    prefixo = pai.ordem[:corte]
    clientes_no_prefixo = set(prefixo)
    restante = tuple(
        cliente for cliente in mae.ordem if cliente not in clientes_no_prefixo
    )
    bits_sorteados = gerador_aleatorio.getrandbits(len(pai.favoritas))
    favoritas = tuple(
        do_pai if bits_sorteados >> posicao & 1 else da_mae
        for posicao, (do_pai, da_mae) in enumerate(zip(pai.favoritas, mae.favoritas))
    )
    return Cromossomo(prefixo + restante, favoritas)


def _mutar(
    cromossomo: Cromossomo,
    preferencias: Preferencias,
    fase: Fase,
    geracoes_sem_melhora: int,
    gerador_aleatorio: random.Random,
) -> Cromossomo:
    """Swap two customers in the order and redraw some favourites.

    Each part mutates with the probability of the current phase. The number
    of customers that get a new favourite grows with the instance size and
    with stagnation, up to the bound of the phase.

    Parameters
    ----------
    cromossomo : Cromossomo
        Chromosome to mutate.
    preferencias : Preferencias
        Sorted facilities of each customer.
    fase : Fase
        Current phase.
    geracoes_sem_melhora : int
        Generations since the best cost last improved.
    gerador_aleatorio : random.Random
        Random number generator.

    Returns
    -------
    Cromossomo
        The mutated chromosome.
    """
    numero_clientes = len(cromossomo.ordem)
    ordem, favoritas = cromossomo.ordem, cromossomo.favoritas
    if (
        numero_clientes > 1
        and gerador_aleatorio.random() < fase.probabilidade_mutacao_ordem
    ):
        primeira_posicao, segunda_posicao = gerador_aleatorio.sample(
            range(numero_clientes), 2
        )
        nova_ordem = list(ordem)
        nova_ordem[primeira_posicao], nova_ordem[segunda_posicao] = (
            nova_ordem[segunda_posicao],
            nova_ordem[primeira_posicao],
        )
        ordem = tuple(nova_ordem)
    if gerador_aleatorio.random() < fase.probabilidade_mutacao_favoritas:
        quantidade = min(
            numero_clientes,
            fase.maximo_clientes_mutados,
            max(1, numero_clientes // 125) + geracoes_sem_melhora // 20,
        )
        novas_favoritas = list(favoritas)
        for cliente in gerador_aleatorio.sample(range(numero_clientes), quantidade):
            novas_favoritas[cliente] = _favorita_aleatoria(
                preferencias, cliente, fase.janela_favoritas, gerador_aleatorio
            )
        favoritas = tuple(novas_favoritas)
    return Cromossomo(ordem, favoritas)


# ---------------------------------------------------------------------------
# Genetic algorithm with path relinking
# ---------------------------------------------------------------------------


TAMANHO_ELITE_GA = 10
"""Maximum number of chromosomes in the elite pool."""


DIFERENCA_MINIMA_GA = 2
"""Minimum distance for a candidate that does not beat the best elite cost."""


INTERVALO_RECONEXAO = 20
"""Number of generations between relinking attempts."""

CANDIDATOS_ELITE = 3
"""Maximum number of distinct chromosomes offered to the pool per generation."""


PASSOS_RECONEXAO_GA = 20
"""Maximum steps in each path relinking call."""


AMOSTRA_RECONEXAO_GA = 8
"""Maximum moves sampled at each relinking step."""


MovimentoCromossomo = tuple[str, int]
"""A favourite by customer index, or a position in the customer order."""


def diferencas_cromossomos(
    a: Cromossomo, b: Cromossomo
) -> list[MovimentoCromossomo]:
    """List the differing favourite facilities and customer positions.

    Parameters
    ----------
    a, b : Cromossomo
        Chromosomes of the same instance.

    Returns
    -------
    list of MovimentoCromossomo
        One move for each differing attribute.
    """
    favoritas = [
        ("favorita", cliente)
        for cliente, (x, y) in enumerate(zip(a.favoritas, b.favoritas))
        if x != y
    ]
    posicoes = [
        ("posicao", posicao)
        for posicao, (x, y) in enumerate(zip(a.ordem, b.ordem))
        if x != y
    ]
    return favoritas + posicoes


def aplicar_movimento(
    corrente: Cromossomo, alvo: Cromossomo, movimento: MovimentoCromossomo
) -> Cromossomo:
    """Copy a target favourite or place a customer in its target position.

    A position move swaps two customers so the order remains a permutation.

    Parameters
    ----------
    corrente, alvo : Cromossomo
        Chromosomes at the moving and target ends of the path.
    movimento : MovimentoCromossomo
        Attribute to bring from the target.

    Returns
    -------
    Cromossomo
        Chromosome after applying the move.
    """
    tipo, indice = movimento
    if tipo == "favorita":
        favoritas = list(corrente.favoritas)
        favoritas[indice] = alvo.favoritas[indice]
        return Cromossomo(corrente.ordem, tuple(favoritas))

    ordem = list(corrente.ordem)
    outra = ordem.index(alvo.ordem[indice])
    ordem[indice], ordem[outra] = ordem[outra], ordem[indice]
    return Cromossomo(tuple(ordem), corrente.favoritas)


def distancia_cromossomos(a: Cromossomo, b: Cromossomo) -> int:
    """Count the differing favourite facilities and customer positions.

    Parameters
    ----------
    a, b : Cromossomo
        Chromosomes of the same instance.

    Returns
    -------
    int
        Number of differing attributes.
    """
    return len(diferencas_cromossomos(a, b))


class _Reconexao:
    """Track elite chromosomes and relink every few generations.

    Parameters
    ----------
    instancia : Instancia
        Problem data used by the decoder.
    registro : RegistroRodada
        Run record shared with the genetic algorithm.
    """

    def __init__(self, instancia: Instancia, registro: RegistroRodada) -> None:
        self.instancia = instancia
        self.registro = registro
        self.elite: list[SolucaoElite[Cromossomo]] = []
        self.geracao = 0

    def __call__(
        self, populacao: list[Individuo], gerador_aleatorio: random.Random
    ) -> list[Individuo]:
        """Update the pool and offer a relinked chromosome to the population."""
        self.geracao += 1
        por_custo = sorted(populacao, key=lambda individuo: individuo.custo)
        vistos: set[Cromossomo] = set()
        for individuo in por_custo:
            if individuo.cromossomo in vistos:
                continue
            vistos.add(individuo.cromossomo)
            atualizar_elite(
                self.elite,
                SolucaoElite(individuo.cromossomo, individuo.custo),
                distancia_cromossomos,
                TAMANHO_ELITE_GA,
                DIFERENCA_MINIMA_GA,
            )
            if len(vistos) == CANDIDATOS_ELITE:
                break
        if self.geracao % INTERVALO_RECONEXAO:
            return populacao

        melhor = por_custo[0]
        ponta = SolucaoElite(melhor.cromossomo, melhor.custo)
        guia = sortear_guia(
            self.elite, ponta.estado, distancia_cromossomos, gerador_aleatorio
        )
        if guia is None:
            return populacao

        avaliar = partial(avaliar_cromossomo, self.instancia, registro=self.registro)
        religada = reconectar(
            ponta,
            guia,
            diferencas_cromossomos,
            aplicar_movimento,
            avaliar,
            PASSOS_RECONEXAO_GA,
            AMOSTRA_RECONEXAO_GA,
            gerador_aleatorio,
        )
        if religada is None:
            return populacao

        atualizar_elite(
            self.elite,
            religada,
            distancia_cromossomos,
            TAMANHO_ELITE_GA,
            DIFERENCA_MINIMA_GA,
        )
        pior = max(range(len(populacao)), key=lambda indice: populacao[indice].custo)
        if religada.custo < populacao[pior].custo and all(
            individuo.cromossomo != religada.estado for individuo in populacao
        ):
            populacao = list(populacao)
            populacao[pior] = Individuo(religada.custo, religada.estado)
        return populacao


def _buscar_ga_pr(
    instancia: Instancia, semente: int, registro: RegistroRodada
) -> None:
    """Run the genetic algorithm with its path relinking hook."""
    evoluir(
        instancia, semente, registro, intensificar=_Reconexao(instancia, registro)
    )


# ---------------------------------------------------------------------------
# Experiment on the server
# ---------------------------------------------------------------------------


SEMENTES = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
METODOS = {
    "GRASP + PR com grafos": _buscar_grasp_pr_grafos,
    "GA + PR": _buscar_ga_pr,
}
CAMPOS_RODADAS = (
    "Inst",
    "MH",
    "Semente",
    "Limite_s",
    "Ini",
    "Best",
    "Tempo_s",
    "Avaliacoes",
)
CAMPOS_RESUMO = (
    "Inst",
    "MH",
    "BIni",
    "Best",
    "Gap",
    "Max",
    "AvgV",
    "StdV",
    "AvgT",
    "Rodadas",
    "Viáveis",
)


def gravar_csv(caminho, campos, linhas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    parcial = caminho.with_suffix(".csv.part")
    with parcial.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas)
    parcial.replace(caminho)


def ler_rodadas(caminho):
    rodadas = {}
    if not caminho.exists():
        return rodadas
    with caminho.open(newline="", encoding="utf-8") as arquivo:
        leitor = csv.DictReader(arquivo)
        if tuple(leitor.fieldnames or ()) != CAMPOS_RODADAS:
            raise ValueError(f"Colunas inesperadas em {caminho}")
        for linha in leitor:
            for campo in ("Semente", "Limite_s", "Ini", "Best", "Avaliacoes"):
                linha[campo] = int(linha[campo]) if linha[campo] else None
            linha["Tempo_s"] = float(linha["Tempo_s"])
            chave = linha["Inst"], linha["MH"], linha["Semente"]
            if chave in rodadas:
                raise ValueError(f"Rodada duplicada em {caminho}: {chave}")
            rodadas[chave] = linha
    return rodadas


def resumir_rodadas(rodadas, arquivos):
    resumo = []
    for limite, arquivo in arquivos:
        for nome in METODOS:
            linhas = [
                rodadas[arquivo.stem, nome, seed]
                for seed in SEMENTES
                if (arquivo.stem, nome, seed) in rodadas
            ]
            viaveis = [linha for linha in linhas if linha["Best"] is not None]
            grupo_completo = len(linhas) == len(SEMENTES)
            metricas = dict.fromkeys(("BIni", "Best", "Gap", "Max", "AvgV", "StdV"))
            if len(viaveis) == len(SEMENTES):
                custos = [linha["Best"] for linha in viaveis]
                bini = min(linha["Ini"] for linha in viaveis)
                best = min(custos)
                metricas.update(
                    BIni=bini,
                    Best=best,
                    Gap=100 * (bini - best) / best if best else None,
                    Max=max(custos),
                    AvgV=mean(custos),
                    StdV=stdev(custos),
                )
            resumo.append(
                {
                    "Inst": arquivo.stem,
                    "MH": nome,
                    **metricas,
                    "AvgT": mean(linha["Tempo_s"] for linha in linhas)
                    if grupo_completo
                    else None,
                    "Rodadas": len(linhas),
                    "Viáveis": len(viaveis),
                }
            )
    return resumo


@contextmanager
def bloquear(caminho, *, aguardar=False):
    """Mantém um único coordenador gravando em cada diretório de saída."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("a", encoding="utf-8") as arquivo:
        modo = fcntl.LOCK_EX if aguardar else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(arquivo, modo)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Já há outro coordenador usando {caminho.parent}."
            ) from exc
        yield


@lru_cache(maxsize=1)
def carregar_instancia(caminho, limite):
    instancia = ler_instancia(caminho)
    if instancia.numero_facilidades != limite:
        raise ValueError(
            f"{caminho.name}: esperadas {limite} facilidades, lidas {instancia.numero_facilidades}."
        )
    return instancia


def configurar_processo():
    # O coordenador recebe Ctrl+C e encerra os processos em execução.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def processar_rodada(tarefa):
    limite, caminho, nome, seed = tarefa
    instancia = carregar_instancia(caminho, limite)
    resultado = executar_rodada(METODOS[nome], instancia, seed, limite)
    return {
        "Inst": caminho.stem,
        "MH": nome,
        "Semente": seed,
        "Limite_s": limite,
        **resultado,
    }


def executar_experimento(
    arquivos, tamanhos, metodos, sementes, processos, pasta_resultados
):
    pasta_resultados = Path(pasta_resultados)
    caminho_rodadas = pasta_resultados / "rodadas_multif.csv"
    caminho_resumo = pasta_resultados / "resumo_multif.csv"

    with bloquear(pasta_resultados / ".experimento.lock"):
        rodadas = ler_rodadas(caminho_rodadas)
        limites = {arquivo.stem: limite for limite, arquivo in arquivos}
        for (inst, nome, seed), linha in rodadas.items():
            if (
                limites.get(inst) != linha["Limite_s"]
                or nome not in METODOS
                or seed not in SEMENTES
            ):
                raise ValueError(
                    f"Rodada incompatível com este experimento: {(inst, nome, seed)}"
                )

        tarefas = [
            (limite, arquivo, nome, seed)
            for limite, arquivo in sorted(arquivos, reverse=True)
            if limite in tamanhos
            for nome in metodos
            for seed in sementes
            if (arquivo.stem, nome, seed) not in rodadas
        ]
        if not tarefas:
            gravar_csv(
                caminho_resumo, CAMPOS_RESUMO, resumir_rodadas(rodadas, arquivos)
            )
            print(
                f"Nenhuma rodada pendente para a seleção. Resumo: {caminho_resumo}",
                flush=True,
            )
            return

        total = len(tarefas)
        processos = min(processos, total)
        segundos = sum(tarefa[0] for tarefa in tarefas)
        estimativa = max(tarefas[0][0], segundos / processos)
        horas, resto = divmod(round(estimativa), 3600)
        minutos, segundos_estimados = divmod(resto, 60)
        print(
            f"{total} rodadas pendentes | {processos} processos | "
            f"mínimo teórico {horas:02d}:{minutos:02d}:{segundos_estimados:02d}",
            flush=True,
        )

        contexto = mp.get_context("spawn")
        try:
            with contexto.Pool(
                processes=processos, initializer=configurar_processo
            ) as pool:
                resultados = pool.imap_unordered(
                    processar_rodada, tarefas, chunksize=1
                )
                for concluidas, linha in enumerate(resultados, 1):
                    chave = linha["Inst"], linha["MH"], linha["Semente"]
                    rodadas[chave] = linha
                    gravar_csv(caminho_rodadas, CAMPOS_RODADAS, rodadas.values())
                    ini, best = linha["Ini"], linha["Best"]
                    print(
                        f"[{concluidas}/{total}] {chave[0]} | {chave[1]} | semente {chave[2]} | "
                        f"Ini {ini} | Best {best} | {linha['Tempo_s']:.3f} s",
                        flush=True,
                    )
        finally:
            gravar_csv(
                caminho_resumo, CAMPOS_RESUMO, resumir_rodadas(rodadas, arquivos)
            )
            print(
                f"Rodadas: {caminho_rodadas}\nResumo: {caminho_resumo}", flush=True
            )


def inteiro_positivo(valor):
    try:
        numero = int(valor)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "informe um número inteiro positivo"
        ) from exc
    if numero < 1:
        raise argparse.ArgumentTypeError("informe um número inteiro positivo")
    return numero


def analisar_argumentos():
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    parser = argparse.ArgumentParser(
        description="Executa em paralelo GRASP + PR com grafos e GA + PR com o limite oficial por rodada.",
    )
    parser.add_argument(
        "--processos",
        type=inteiro_positivo,
        default=min(4, cpus),
        metavar="N",
        help="número de processos simultâneos (padrão: até 4, conforme a afinidade da CPU)",
    )
    parser.add_argument(
        "--instancias",
        type=int,
        choices=(4, *TAMANHOS_OFICIAIS),
        nargs="+",
        metavar="N",
        help="números de facilidades a executar, ex.: 4 50 (padrão: todas)",
    )
    parser.add_argument(
        "--metodos",
        choices=tuple(METODOS),
        nargs="+",
        metavar="NOME",
        help="nomes dos métodos, ex.: 'GA + PR' (padrão: todos)",
    )
    parser.add_argument(
        "--sementes",
        type=int,
        choices=SEMENTES,
        nargs="+",
        metavar="SEMENTE",
        help="sementes do protocolo para uma execução parcial (padrão: as dez)",
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=ARQUIVO_ZIP,
        metavar="ARQUIVO",
        help="ZIP fornecido; se ausente, baixa o arquivo do Drive para este caminho",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=PASTA_RESULTADOS,
        metavar="DIRETORIO",
        help="diretório dos CSVs; reutilize o diretório para retomar",
    )
    parser.epilog = (
        f"Métodos: {', '.join(METODOS)}. Sementes: {', '.join(map(str, SEMENTES))}."
    )
    args = parser.parse_args()
    if args.processos > cpus:
        parser.error(
            f"--processos não pode exceder os {cpus} CPUs lógicos disponíveis."
        )
    return args


def encerrar_coordenador(_sinal, _quadro):
    raise KeyboardInterrupt


def main():
    args = analisar_argumentos()
    signal.signal(signal.SIGTERM, encerrar_coordenador)
    try:
        with bloquear(PASTA_INSTANCIAS.parent / ".instancias.lock", aguardar=True):
            arquivos = preparar_instancias(args.zip)
        tamanhos = set(args.instancias or (4, *TAMANHOS_OFICIAIS))
        metodos = tuple(dict.fromkeys(args.metodos or METODOS))
        sementes = tuple(dict.fromkeys(args.sementes or SEMENTES))
        executar_experimento(
            arquivos, tamanhos, metodos, sementes, args.processos, args.saida
        )
    except KeyboardInterrupt:
        print(
            "Execução interrompida. Reuse --saida para retomar as rodadas pendentes.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, RuntimeError) as erro:
        print(erro, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
