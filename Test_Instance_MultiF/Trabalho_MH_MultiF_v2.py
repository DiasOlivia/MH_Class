"""Experimento CFLP com conflitos em processos independentes no servidor Linux.

Versão ajustada com base no Diagnóstico do GRASP. Por padrão, o GRASP
rateia o custo fixo pela capacidade, usa alpha 0,05 e o SA matricial
inicia a 5% do custo da construção de cada reinício.

Dependências: Python 3.9+, numpy e networkx.
Use --help para selecionar perfis, instâncias, métodos, sementes e processos.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache, partial

import fcntl

# Uma biblioteca numérica não deve abrir vários threads por processo.
for variavel in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variavel] = "1"


from pathlib import Path
import re
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

ID_DRIVE = "1eoLBOVV0XwibN_YtHM27q0jbuCa9NT7x"
URL_ZIP = f"https://drive.google.com/uc?export=download&id={ID_DRIVE}"
PASTA_SCRIPT = Path(__file__).resolve().parent
ARQUIVO_ZIP = PASTA_SCRIPT / "Instances_MH.zip"
PASTA_INSTANCIAS = PASTA_SCRIPT / "instancias_multif_v2" / ID_DRIVE
PASTA_RESULTADOS = PASTA_SCRIPT / "resultados_multif_cpu_v2"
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
            raise ValueError("O Google Drive não retornou um ZIP. Confira o compartilhamento do link.")
        parcial.replace(arquivo_zip)

    destino.mkdir(parents=True, exist_ok=True)
    esperados = {"toy.txt"} | {f"InstanciaI_{j}.txt" for j in TAMANHOS_OFICIAIS}
    with ZipFile(arquivo_zip) as pacote:
        membros = {}
        for info in pacote.infolist():
            caminho = Path(info.filename)
            if info.is_dir() or "__MACOSX" in caminho.parts or caminho.name not in esperados:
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


import random
import numpy as np

# ===============
# CLASSE INSTANCE
# ===============
class Instance:
    def __init__(
        self,
        n_facilidades,
        n_clientes,
        capacidades,
        custos_fixos,
        demandas,
        custos_transporte,
        n_conflitos,
        pares_conflitantes,
    ):
        if not isinstance(n_facilidades, int) or n_facilidades <= 0:
            raise ValueError(f"Número de facilidades inválido: {n_facilidades}. Deve ser > 0.")
        if not isinstance(n_clientes, int) or n_clientes <= 0:
            raise ValueError(f"Número de clientes inválido: {n_clientes}. Deve ser > 0.")

        cap_arr = np.asarray(capacidades, dtype=int)
        cfixo_arr = np.asarray(custos_fixos, dtype=int)
        dem_arr = np.asarray(demandas, dtype=int)

        if cap_arr.ndim != 1 or len(cap_arr) != n_facilidades:
            raise ValueError(
                f"Capacidades deve ter tamanho {n_facilidades}, mas recebeu {len(cap_arr)}."
            )
        if cfixo_arr.ndim != 1 or len(cfixo_arr) != n_facilidades:
            raise ValueError(
                f"CustosFixos deve ter tamanho {n_facilidades}, mas recebeu {len(cfixo_arr)}."
            )
        if dem_arr.ndim != 1 or len(dem_arr) != n_clientes:
            raise ValueError(
                f"Demandas deve ter tamanho {n_clientes}, mas recebeu {len(dem_arr)}."
            )

        if not isinstance(custos_transporte, (list, np.ndarray)) or len(custos_transporte) != n_clientes:
            raise ValueError(
                f"CustosTransporte deve ter {n_clientes} linhas, mas recebeu {len(custos_transporte)}."
            )
        for idx, linha in enumerate(custos_transporte):
            if len(linha) != n_facilidades:
                raise ValueError(
                    f"Linha {idx + 1} de CustosTransporte deve ter {n_facilidades} colunas, mas recebeu {len(linha)}."
                )

        ctransp_arr = np.array(custos_transporte, dtype=int)

        if np.any(cap_arr < 0):
            raise ValueError("Capacidades não podem ser negativas.")
        if np.any(cfixo_arr < 0):
            raise ValueError("CustosFixos não podem ser negativos.")
        if np.any(dem_arr < 0):
            raise ValueError("Demandas não podem ser negativas.")
        if np.any(ctransp_arr < 0):
            raise ValueError("CustosTransporte não podem conter valores negativos.")
        if np.sum(cap_arr) < np.sum(dem_arr):
            raise ValueError(
                f"Capacidade total ({np.sum(cap_arr)}) é menor que a demanda total ({np.sum(dem_arr)})."
            )

        if not isinstance(n_conflitos, int) or n_conflitos < 0:
            raise ValueError(f"Conflitos deve ser um inteiro não negativo, recebeu {n_conflitos}.")

        pares_list = list(pares_conflitantes) if pares_conflitantes is not None else []
        if len(pares_list) != n_conflitos:
            raise ValueError(
                f"Inconsistência: Conflitos = {n_conflitos}, mas ParesConflitantes possui {len(pares_list)} par(es)."
            )

        self.J = n_facilidades
        self.I = n_clientes
        self.capacidades = cap_arr
        self.custos_fixos = cfixo_arr
        self.demandas = dem_arr
        self.custos_transporte = ctransp_arr
        self.n_conflitos = n_conflitos
        self.conflitos = {i: set() for i in range(self.I)}
        self.pares_conflitantes_brutos = []
        self.pares_conflitantes_0based = []

        for idx, par in enumerate(pares_list):
            if len(par) != 2:
                raise ValueError(
                    f"Par conflitante na posição {idx + 1} deve ter exatamente 2 clientes, recebeu: {par}."
                )
            i1, i2 = int(par[0]), int(par[1])
            if not (1 <= i1 <= self.I) or not (1 <= i2 <= self.I):
                raise ValueError(
                    f"Par conflitante ({i1}, {i2}) fora do intervalo de clientes [1, {self.I}]."
                )
            if i1 == i2:
                raise ValueError(f"Auto-conflito inválido no par ({i1}, {i2}).")

            self.pares_conflitantes_brutos.append([i1, i2])
            u, v = i1 - 1, i2 - 1
            self.pares_conflitantes_0based.append((u, v))
            self.conflitos[u].add(v)
            self.conflitos[v].add(u)

        self.indices_conflitos = tuple(
            np.asarray(sorted(self.conflitos[i]), dtype=np.intp) for i in range(self.I)
        )


# ===============================
# LEITURA DO ARQUIVO DE INSTÂNCIA
# ===============================
def load_instance_from_txt(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()

    def extract_int(name):
        match = re.search(rf"\b{name}\s*=\s*(-?\d+)\s*;", raw_text)
        if not match:
            raise ValueError(f"Campo inteiro '{name}' não encontrado ou mal formatado em '{filepath}'.")
        return int(match.group(1))

    def extract_1d_array(name):
        match = re.search(rf"\b{name}\s*=\s*\[(.*?)\]\s*;", raw_text, re.DOTALL)
        if not match:
            raise ValueError(f"Vetor '{name}' não encontrado ou mal formatado em '{filepath}'.")
        content = match.group(1).strip()
        if not content:
            return []
        try:
            return [int(x.strip()) for x in content.split(",")]
        except ValueError as exc:
            raise ValueError(f"Valor não inteiro encontrado em '{name}'.") from exc

    def extract_2d_array(name, allow_empty=False):
        match = re.search(rf"\b{name}\s*=\s*\[\|(.*?)\|\]\s*;", raw_text, re.DOTALL)
        if not match:
            if allow_empty and re.search(rf"\b{name}\s*=\s*\[\s*\]\s*;", raw_text):
                return []
            raise ValueError(f"Matriz '{name}' não encontrada ou mal formatada em '{filepath}'.")
        body = match.group(1).strip()
        if not body:
            return []
        rows = [r.strip() for r in body.split("|") if r.strip()]
        matrix = []
        for r in rows:
            try:
                nums = [int(x.strip()) for x in r.split(",") if x.strip()]
            except ValueError as exc:
                raise ValueError(f"Valor não inteiro encontrado na linha '{r}' de '{name}'.") from exc
            if nums:
                matrix.append(nums)
        return matrix

    n_facilidades = extract_int("Facilidades")
    n_clientes = extract_int("Clientes")
    capacidades = extract_1d_array("Capacidades")
    custos_fixos = extract_1d_array("CustosFixos")
    demandas = extract_1d_array("Demandas")
    custos_transporte = extract_2d_array("CustosTransporte")
    n_conflitos = extract_int("Conflitos")
    pares_conflitantes = extract_2d_array("ParesConflitantes", allow_empty=True)

    return Instance(
        n_facilidades=n_facilidades,
        n_clientes=n_clientes,
        capacidades=capacidades,
        custos_fixos=custos_fixos,
        demandas=demandas,
        custos_transporte=custos_transporte,
        n_conflitos=n_conflitos,
        pares_conflitantes=pares_conflitantes,
    )


# ===========================================
# FUNÇÕES COMPARTILHADAS: VALIDAÇÃO E CUSTO
# ===========================================

def validar_solucao(instance, X, y, detalhar=True):
    """Valida dimensões, integralidade, demanda, capacidade, abertura e conflitos."""
    erros = []
    X = np.asarray(X)
    y = np.asarray(y)
    if X.shape != (instance.I, instance.J):
        erros.append(f"Formato de X incorreto: {X.shape}; esperado {(instance.I, instance.J)}")
    if y.shape != (instance.J,):
        erros.append(f"Formato de y incorreto: {y.shape}; esperado {(instance.J,)}")
    if erros:
        return (False, erros) if detalhar else False
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        erros.append("X e y devem conter apenas valores finitos")
        return (False, erros) if detalhar else False
    if np.any(X < 0) or np.any(X != np.floor(X)):
        erros.append("X deve conter inteiros não negativos")
    if np.any((y != 0) & (y != 1)):
        erros.append("y deve ser binário")
    if erros:
        return (False, erros) if detalhar else False
    if np.any(X.sum(axis=1) != instance.demandas):
        for i in np.flatnonzero(X.sum(axis=1) != instance.demandas):
            erros.append(f"Cliente {i+1}: alocado {X[i].sum()}, demanda {instance.demandas[i]}")
    cargas = X.sum(axis=0)
    for j in range(instance.J):
        if cargas[j] > instance.capacidades[j] * y[j]:
            erros.append(f"Facilidade {j+1}: carga {cargas[j]} excede capacidade aberta {instance.capacidades[j]*y[j]}")
    ativos = [set(np.flatnonzero(coluna).tolist()) for coluna in X.T]
    for j, clientes in enumerate(ativos):
        for i in sorted(clientes):
            for k in sorted(instance.conflitos[i] & clientes):
                if i < k:
                    erros.append(f"Conflito: clientes {i+1} e {k+1} atendidos pela facilidade {j+1}")
                    if not detalhar:
                        return False
    return (not erros, erros) if detalhar else not erros


def custo_solucao(instance, X, y, exigir_viavel=True):
    if exigir_viavel:
        ok, erros = validar_solucao(instance, X, y)
        if not ok:
            raise ValueError("Solução inviável: " + "; ".join(erros))
    X, y = np.asarray(X), np.asarray(y)
    fixo = int(np.dot(instance.custos_fixos, y))
    transporte = int(np.sum(instance.custos_transporte * X))
    return fixo + transporte, fixo, transporte


import signal
from time import perf_counter


class FimDaRodada(Exception):
    pass


def encerrar_por_tempo(_sinal, _quadro):
    raise FimDaRodada


class RegistroRodada:
    def __init__(self, prazo):
        self.prazo = prazo
        self.valores = None, None, 0

    def registrar(self, custo, *, inicial=False):
        if perf_counter() >= self.prazo:
            raise FimDaRodada
        bini, best, avaliacoes = self.valores
        if inicial and (bini is None or custo < bini):
            bini = custo
        if best is None or custo < best:
            best = custo
        self.valores = bini, best, avaliacoes + 1
        return custo

    def avaliar(self, instance, X, y, *, inicial=False):
        custo, _, _ = custo_solucao(instance, X, y, exigir_viavel=False)
        return self.registrar(custo, inicial=inicial)


def executar_rodada(metodo, instance, seed, limite_s):
    if limite_s <= 0:
        raise ValueError("O limite de tempo deve ser positivo.")
    if not hasattr(signal, "setitimer"):
        raise RuntimeError("Execute o experimento em Colab ou Jupyter em Linux/macOS.")
    if any(signal.getitimer(signal.ITIMER_REAL)):
        raise RuntimeError("Já existe um alarme ativo no processo.")

    anterior = signal.signal(signal.SIGALRM, encerrar_por_tempo)
    inicio = perf_counter()
    registro = RegistroRodada(inicio + limite_s)
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, max(registro.prazo - perf_counter(), 1e-9))
            metodo(instance, seed, registro)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except FimDaRodada:
        pass
    finally:
        tempo = perf_counter() - inicio
        signal.signal(signal.SIGALRM, anterior)

    bini, best, avaliacoes = registro.valores
    return dict(Ini=bini, Best=best, Tempo_s=tempo, Avaliacoes=avaliacoes)


def ordem_abertura_gulosa(instance):
    return sorted(range(instance.J), key=lambda j: (
        instance.custos_fixos[j] / instance.capacidades[j]
        if instance.capacidades[j] > 0 else float('inf'), j))


def facilidades_abertas_por_razao(instance):
    ordem = ordem_abertura_gulosa(instance)
    y = np.zeros(instance.J, dtype=int)
    total = 0
    for j in ordem:
        y[j] = 1
        total += int(instance.capacidades[j])
        if total >= int(instance.demandas.sum()):
            break
    if total < int(instance.demandas.sum()):
        raise ValueError("Capacidade total insuficiente")
    return y



@dataclass(frozen=True)
class ParametrosGRASP:
    ratear_por_capacidade: bool
    alpha_construcao: float
    alpha_arcos: float
    temperatura_relativa_matriz: float | None = None

    def __post_init__(self):
        if not 0 <= self.alpha_construcao <= 1 or not 0 <= self.alpha_arcos <= 1:
            raise ValueError("Use valores de alpha entre zero e um.")
        relativa = self.temperatura_relativa_matriz
        if relativa is not None and not 0 < relativa <= 1:
            raise ValueError("A temperatura relativa deve ser maior que zero e no máximo um.")


PERFIS = {
    "original": ParametrosGRASP(False, 0.35, 0.35),
    "so-rateio": ParametrosGRASP(True, 0.35, 0.35),
    "so-alpha": ParametrosGRASP(False, 0.05, 0.05),
    "construcao-ajustada": ParametrosGRASP(True, 0.05, 0.05),
    "ajustado": ParametrosGRASP(True, 0.05, 0.05, temperatura_relativa_matriz=0.05),
}


def tentativa_alocacao_gulosa(instance, y, ordem_clientes, rng, aleatorizar=False, *,
                              alpha=None, preferencias=None, ratear_por_capacidade=False):
    X = np.zeros((instance.I, instance.J), dtype=int)
    residual = instance.capacidades * y
    bloqueados = np.zeros(X.shape, dtype=bool)

    for i in ordem_clientes:
        falta = int(instance.demandas[i])
        while falta > 0:
            elegiveis = (residual > 0) & ~bloqueados[i]
            if preferencias is not None:
                ordem = preferencias[i]
                disponiveis = ordem[elegiveis[ordem]]
                if not disponiveis.size:
                    return None
                j = int(disponiveis[0])
            else:
                candidatos = np.flatnonzero(elegiveis)
                if not candidatos.size:
                    return None
                if alpha is not None:
                    capacidades = instance.capacidades[candidatos]
                    primeiro_uso = residual[candidatos] == capacidades
                    if ratear_por_capacidade:
                        base_rateio = capacidades
                    else:
                        base_rateio = np.minimum(falta, residual[candidatos])
                    custos = (instance.custos_transporte[i, candidatos]
                              + instance.custos_fixos[candidatos] * primeiro_uso / base_rateio)
                    menor, maior = custos.min(), custos.max()
                    rcl = candidatos[custos <= menor + alpha * (maior - menor)]
                    j = int(rng.choice(rcl))
                elif aleatorizar:
                    j = min(candidatos.tolist(), key=lambda k: (
                        instance.custos_transporte[i, k] + rng.uniform(0, 30), -residual[k]
                    ))
                else:
                    ordem = np.lexsort((-residual[candidatos], instance.custos_transporte[i, candidatos]))
                    j = int(candidatos[ordem[0]])

            quantidade = min(falta, int(residual[j]))
            X[i, j] += quantidade
            residual[j] -= quantidade
            falta -= quantidade
            bloqueados[instance.indices_conflitos[i], j] = True
    return X


def executar_gulosa_cflp(instance, seed, registro):
    rng = random.Random(seed)
    y_minimo = facilidades_abertas_por_razao(instance)
    todas = np.ones(instance.J, dtype=int)
    fim_abertura_minima = perf_counter() + (registro.prazo - perf_counter()) / 3
    ordem_base = sorted(range(instance.I), key=lambda i: (
        -len(instance.conflitos[i]), -instance.demandas[i], i
    ))
    for tentativa in count():
        y = y_minimo if perf_counter() < fim_abertura_minima else todas
        if tentativa == 0:
            ordem = ordem_base
        elif tentativa % 3 == 0:
            ordem = sorted(range(instance.I), key=lambda i: (-instance.demandas[i], rng.random()))
        else:
            ordem = list(range(instance.I))
            rng.shuffle(ordem)
        X = tentativa_alocacao_gulosa(instance, y, ordem, rng, aleatorizar=tentativa != 0)
        if X is not None:
            y = (X.sum(axis=0) > 0).astype(int)
            registro.avaliar(instance, X, y, inicial=True)


from math import exp
from itertools import count

TEMPERATURA_MINIMA_SA = 1e-12

def vizinho_sa_cflp(instance, X, rng, max_tentativas=30):
    """Propõe uma transferência ou troca e retorna um vizinho completo e viável."""
    if instance.J < 2:
        return None

    alocacoes = [tuple(posicao) for posicao in np.argwhere(X > 0)]
    if not alocacoes:
        return None

    cargas = X.sum(axis=0)
    for _ in range(max_tentativas):
        i, origem = rng.choice(alocacoes)
        destino = rng.randrange(instance.J - 1)
        if destino >= origem:
            destino += 1

        candidato = X.copy()
        troca = rng.random() >= 0.5
        if not troca:
            capacidade_livre = instance.capacidades[destino] - cargas[destino]
            limite = int(min(X[i, origem], capacidade_livre))
            if limite <= 0:
                continue
            quantidade = rng.randint(1, limite)
        else:
            outros = [k for k in np.flatnonzero(X[:, destino]) if k != i]
            if not outros:
                continue
            k = rng.choice(outros)
            quantidade = rng.randint(1, int(min(X[i, origem], X[k, destino])))
            candidato[k, destino] -= quantidade
            candidato[k, origem] += quantidade

        candidato[i, origem] -= quantidade
        candidato[i, destino] += quantidade
        y = (candidato.sum(axis=0) > 0).astype(int)
        # Demanda e capacidade são preservadas pelo movimento.
        if np.any(candidato[instance.indices_conflitos[i], destino]):
            continue
        if troca and np.any(candidato[instance.indices_conflitos[k], origem]):
            continue
        return candidato, y

    return None



def grasp_sa_cflp(instance, seed, registro, *, parametros=PERFIS["ajustado"],
                  usar_sa=True, passos_sa=120, temperatura_inicial=100.0, resfriamento=0.97):
    rng = random.Random(seed)
    abertura_gulosa = facilidades_abertas_por_razao(instance)
    todas = np.ones(instance.J, dtype=int)

    for reinicio in count():
        ordem_clientes = list(range(instance.I))
        rng.shuffle(ordem_clientes)
        disponiveis = abertura_gulosa if reinicio % 2 == 0 else todas
        X = tentativa_alocacao_gulosa(
            instance, disponiveis, ordem_clientes, rng, alpha=parametros.alpha_construcao,
            ratear_por_capacidade=parametros.ratear_por_capacidade,
        )
        if X is None:
            continue

        y = (X.sum(axis=0) > 0).astype(int)
        custo_atual = registro.avaliar(instance, X, y, inicial=True)
        temperatura = temperatura_inicial
        if usar_sa and parametros.temperatura_relativa_matriz is not None:
            temperatura = parametros.temperatura_relativa_matriz * custo_atual
        for _ in range(passos_sa):
            if usar_sa and temperatura <= TEMPERATURA_MINIMA_SA:
                break
            vizinho = vizinho_sa_cflp(instance, X, rng)
            if vizinho is None:
                break
            X_vizinho, y_vizinho = vizinho
            custo_vizinho = registro.avaliar(instance, X_vizinho, y_vizinho)
            delta = custo_vizinho - custo_atual
            if delta < 0 or (usar_sa and (delta == 0 or rng.random() < exp(-delta / temperatura))):
                X, custo_atual = X_vizinho, custo_vizinho
            if usar_sa:
                temperatura *= resfriamento


def grasp_cflp(instance, seed, registro, *, parametros=PERFIS["ajustado"]):
    grasp_sa_cflp(instance, seed, registro, usar_sa=False, parametros=parametros)


import networkx as nx


def criar_grafo_conflitos(instance):
    grafo = nx.Graph()
    grafo.add_nodes_from(range(instance.I))
    grafo.add_edges_from(instance.pares_conflitantes_0based)
    return grafo


def resolver_rede_transporte(instance, conflitos, ligacoes):
    """Calcula o custo e a alocação da configuração, ou retorna None se inviável."""
    if len(ligacoes) != instance.J:
        raise ValueError("Informe um conjunto de ligações para cada facilidade.")
    for clientes in ligacoes:
        if any(i not in conflitos or not clientes.isdisjoint(conflitos[i]) for i in clientes):
            raise ValueError("As ligações incluem um cliente inválido ou um par conflitante.")

    y = np.array([int(bool(clientes)) for clientes in ligacoes], dtype=int)
    demanda_total = int(instance.demandas.sum())
    clientes_cobertos = set().union(*ligacoes)
    if int(instance.capacidades @ y) < demanda_total or any(
        d > 0 and i not in clientes_cobertos for i, d in enumerate(instance.demandas)
    ):
        return None

    origem = ("origem", 0)
    rede = nx.DiGraph()
    rede.add_node(origem, demand=-demanda_total)
    rede.add_nodes_from(
        (("cliente", i), {"demand": int(d)})
        for i, d in enumerate(instance.demandas)
    )
    for j, clientes in enumerate(ligacoes):
        if not clientes:
            continue
        facilidade = ("facilidade", j)
        rede.add_edge(origem, facilidade, capacity=int(instance.capacidades[j]), weight=0)
        for i in sorted(clientes):
            rede.add_edge(
                facilidade, ("cliente", i),
                capacity=int(instance.demandas[i]),
                weight=int(instance.custos_transporte[i, j]),
            )

    try:
        transporte, fluxo = nx.network_simplex(rede)
    except nx.NetworkXUnfeasible:
        return None

    X = np.zeros((instance.I, instance.J), dtype=int)
    for j, clientes in enumerate(ligacoes):
        for i in clientes:
            X[i, j] = fluxo[("facilidade", j)][("cliente", i)]
    custo = int(transporte) + int(instance.custos_fixos @ y)
    return X, y, custo


from bisect import bisect_right


def construir_ligacoes_grasp(instance, conflitos, disponiveis, clientes, parametros, rng):
    ordem_clientes = list(clientes)
    rng.shuffle(ordem_clientes)
    X = tentativa_alocacao_gulosa(
        instance, disponiveis, ordem_clientes, rng, alpha=parametros.alpha_construcao,
        ratear_por_capacidade=parametros.ratear_por_capacidade,
    )
    if X is None:
        return None

    ligacoes = [set(np.flatnonzero(X[:, j]).tolist()) for j in range(instance.J)]
    grupos = {}
    posicoes = {}
    for j, atendidos in enumerate(ligacoes):
        if not atendidos:
            continue
        bloqueados = atendidos.union(*(conflitos[i] for i in atendidos))
        for i in clientes:
            if i not in bloqueados:
                custo = int(instance.custos_transporte[i, j])
                arcos = grupos.setdefault(custo, [])
                posicoes[j, i] = len(arcos)
                arcos.append((j, i))

    custos_ordenados = sorted(grupos)

    def retirar(j, i):
        arco = (j, i)
        posicao = posicoes.pop(arco, None)
        if posicao is None:
            return
        custo = int(instance.custos_transporte[i, j])
        arcos = grupos[custo]
        ultimo = arcos.pop()
        if posicao < len(arcos):
            arcos[posicao] = ultimo
            posicoes[ultimo] = posicao
        if not arcos:
            del grupos[custo]
            custos_ordenados.pop(bisect_right(custos_ordenados, custo) - 1)

    while grupos:
        menor, maior = custos_ordenados[0], custos_ordenados[-1]
        limite = menor + parametros.alpha_arcos * (maior - menor)
        custos_rcl = custos_ordenados[:bisect_right(custos_ordenados, limite)]
        custo = rng.choices(custos_rcl, weights=[len(grupos[c]) for c in custos_rcl])[0]
        j, i = rng.choice(grupos[custo])
        ligacoes[j].add(i)
        retirar(j, i)
        for k in conflitos[i]:
            retirar(j, k)

    return tuple(frozenset(atendidos) for atendidos in ligacoes)


def propor_ligacoes_sa(instance, conflitos, ligacoes, clientes, rng):
    j = rng.randrange(instance.J)
    if instance.capacidades[j] == 0 or not clientes:
        return None

    atendidos = ligacoes[j]
    movimento = rng.randrange(5)
    if movimento == 0:
        novos = frozenset()
    elif movimento == 1:
        if not atendidos:
            return None
        i = rng.choice(sorted(atendidos))
        novos = atendidos - {i}
    else:
        i = rng.choice(clientes)
        novos = (atendidos - frozenset(conflitos[i])) | {i}

    if novos == atendidos:
        return None
    return ligacoes[:j] + (novos,) + ligacoes[j + 1:]



def grasp_sa_grafos(instance, seed, registro, *, parametros=PERFIS["ajustado"],
                    passos_sa=80, temperatura_inicial=100.0, resfriamento=0.97):
    rng = random.Random(seed)
    conflitos = criar_grafo_conflitos(instance)
    clientes = np.flatnonzero(instance.demandas).tolist()
    abertura_gulosa = facilidades_abertas_por_razao(instance)
    todas = np.ones(instance.J, dtype=int)

    for reinicio in count():
        disponiveis = abertura_gulosa if reinicio % 2 == 0 else todas
        ligacoes = construir_ligacoes_grasp(instance, conflitos, disponiveis, clientes, parametros, rng)
        if ligacoes is None:
            continue
        resultado = resolver_rede_transporte(instance, conflitos, ligacoes)
        if resultado is None:
            continue
        _, _, custo = resultado
        custo_atual = registro.registrar(custo, inicial=True)
        temperatura = temperatura_inicial

        for _ in range(passos_sa):
            if temperatura <= TEMPERATURA_MINIMA_SA or not clientes:
                break
            vizinho = propor_ligacoes_sa(instance, conflitos, ligacoes, clientes, rng)
            if vizinho is not None:
                resultado = resolver_rede_transporte(instance, conflitos, vizinho)
                if resultado is not None:
                    _, _, custo = resultado
                    custo_vizinho = registro.registrar(custo)
                    delta = custo_vizinho - custo_atual
                    if delta <= 0 or rng.random() < exp(-delta / temperatura):
                        ligacoes, custo_atual = vizinho, custo_vizinho
            temperatura *= resfriamento


PROBABILIDADE_IMIGRANTE_GA = 0.10


def cromossomo_aleatorio_cflp(instance, rng, rng_np):
    clientes = list(range(instance.I))
    rng.shuffle(clientes)
    ruido = rng_np.uniform(0, 30, size=instance.custos_transporte.shape)
    prefere_custo = rng_np.random(instance.I) < 0.75
    ruido[prefere_custo] += instance.custos_transporte[prefere_custo]
    preferencias = np.argsort(ruido, axis=1, kind="stable").astype(np.int32)
    return tuple(clientes), tuple(preferencias)


def cruzar_cromossomos_cflp(pai_a, pai_b, rng):
    ordem_a, preferencias_a = pai_a
    ordem_b, preferencias_b = pai_b
    corte = rng.randrange(1, len(ordem_a)) if len(ordem_a) > 1 else 1
    prefixo = ordem_a[:corte]
    herdados = set(prefixo)
    ordem = prefixo + tuple(i for i in ordem_b if i not in herdados)
    preferencias = tuple(
        rng.choice((a, b)) for a, b in zip(preferencias_a, preferencias_b)
    )
    return ordem, preferencias


def mutar_cromossomo_cflp(cromossomo, taxa_mutacao, rng):
    ordem, preferencias = cromossomo
    if len(ordem) > 1 and rng.random() < taxa_mutacao:
        a, b = rng.sample(range(len(ordem)), 2)
        clientes = list(ordem)
        clientes[a], clientes[b] = clientes[b], clientes[a]
        ordem = tuple(clientes)

    if len(preferencias[0]) > 1 and rng.random() < taxa_mutacao:
        cliente = rng.randrange(len(preferencias))
        facilidades = preferencias[cliente].copy()
        a, b = rng.sample(range(len(facilidades)), 2)
        facilidades[a], facilidades[b] = facilidades[b], facilidades[a]
        preferencias = preferencias[:cliente] + (facilidades,) + preferencias[cliente + 1:]

    return ordem, preferencias



def algoritmo_genetico_cflp(instance, seed, registro, *, tamanho_populacao=60,
                           taxa_mutacao=0.30):
    rng = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    disponiveis = np.ones(instance.J, dtype=int)

    def avaliar(cromossomo, *, inicial=False):
        ordem, preferencias = cromossomo
        X = tentativa_alocacao_gulosa(instance, disponiveis, ordem, rng, preferencias=preferencias)
        if X is None:
            return None
        y = (X.sum(axis=0) > 0).astype(int)
        custo = registro.avaliar(instance, X, y, inicial=inicial)
        return custo, cromossomo

    def torneio():
        a, b = rng.choices(populacao, k=2)
        return min(a, b, key=lambda individuo: individuo[0])[1]

    populacao = []
    while len(populacao) < tamanho_populacao:
        individuo = avaliar(cromossomo_aleatorio_cflp(instance, rng, rng_np), inicial=True)
        if individuo is not None:
            populacao.append(individuo)

    while True:
        nova_populacao = [min(populacao, key=lambda individuo: individuo[0])]
        while len(nova_populacao) < tamanho_populacao:
            if rng.random() < PROBABILIDADE_IMIGRANTE_GA:
                cromossomo = cromossomo_aleatorio_cflp(instance, rng, rng_np)
            else:
                filho = cruzar_cromossomos_cflp(torneio(), torneio(), rng)
                cromossomo = mutar_cromossomo_cflp(filho, taxa_mutacao, rng)
            individuo = avaliar(cromossomo)
            if individuo is not None:
                nova_populacao.append(individuo)
        populacao = nova_populacao


import csv
from statistics import mean, stdev

SEMENTES = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
METODOS = {
    "Gulosa": executar_gulosa_cflp,
    "GRASP": grasp_cflp,
    "GRASP + SA": grasp_sa_cflp,
    "GRASP + SA com grafos": grasp_sa_grafos,
    "GA": algoritmo_genetico_cflp,
}
CAMPOS_RODADAS = ("Inst", "MH", "Semente", "Limite_s", "Ini", "Best", "Tempo_s", "Avaliacoes")
CAMPOS_RESUMO = ("Inst", "MH", "BIni", "Best", "Gap", "Max", "AvgV", "StdV", "AvgT",
                 "Rodadas", "Viáveis")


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
                rodadas[arquivo.stem, nome, seed] for seed in SEMENTES
                if (arquivo.stem, nome, seed) in rodadas
            ]
            viaveis = [linha for linha in linhas if linha["Best"] is not None]
            grupo_completo = len(linhas) == len(SEMENTES)
            metricas = dict.fromkeys(("BIni", "Best", "Gap", "Max", "AvgV", "StdV"))
            if len(viaveis) == len(SEMENTES):
                custos = [linha["Best"] for linha in viaveis]
                bini = min(linha["Ini"] for linha in viaveis)
                best = min(custos)
                metricas.update(BIni=bini, Best=best, Gap=100 * (bini - best) / best if best else None,
                                Max=max(custos), AvgV=mean(custos), StdV=stdev(custos))
            resumo.append({
                "Inst": arquivo.stem, "MH": nome, **metricas,
                "AvgT": mean(linha["Tempo_s"] for linha in linhas) if grupo_completo else None,
                "Rodadas": len(linhas), "Viáveis": len(viaveis),
            })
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
            raise RuntimeError(f"Já há outro coordenador usando {caminho.parent}.") from exc
        yield


@lru_cache(maxsize=1)
def carregar_instancia(caminho, limite):
    instance = load_instance_from_txt(caminho)
    if instance.J != limite:
        raise ValueError(f"{caminho.name}: esperadas {limite} facilidades, lidas {instance.J}.")
    return instance


def configurar_processo():
    # O coordenador recebe Ctrl+C e encerra os processos em execução.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def processar_rodada(tarefa):
    limite, caminho, nome, seed, parametros = tarefa
    instance = carregar_instancia(caminho, limite)
    metodo = METODOS[nome]
    if nome in ("GRASP", "GRASP + SA", "GRASP + SA com grafos"):
        metodo = partial(metodo, parametros=parametros)
    resultado = executar_rodada(metodo, instance, seed, limite)
    return {
        "Inst": caminho.stem, "MH": nome, "Semente": seed, "Limite_s": limite, **resultado,
    }


def registrar_configuracao(pasta_resultados, perfil):
    caminho = pasta_resultados / "configuracao.json"
    configuracao = {"perfil": perfil, **asdict(PERFIS[perfil])}
    if caminho.exists():
        if json.loads(caminho.read_text(encoding="utf-8")) != configuracao:
            raise ValueError(f"{pasta_resultados} já está vinculada a outro perfil. Use outra saída.")
        return
    if any((pasta_resultados / nome).exists() for nome in ("rodadas_multif.csv", "resumo_multif.csv")):
        raise ValueError(f"{pasta_resultados} contém resultados sem perfil registrado. Use outra saída.")
    parcial = caminho.with_suffix(".json.part")
    parcial.write_text(json.dumps(configuracao, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    parcial.replace(caminho)


def executar_experimento(arquivos, tamanhos, metodos, sementes, processos, pasta_resultados, perfil):
    pasta_resultados = Path(pasta_resultados)
    caminho_rodadas = pasta_resultados / "rodadas_multif.csv"
    caminho_resumo = pasta_resultados / "resumo_multif.csv"

    with bloquear(pasta_resultados / ".experimento.lock"):
        registrar_configuracao(pasta_resultados, perfil)
        parametros = PERFIS[perfil]
        rodadas = ler_rodadas(caminho_rodadas)
        limites = {arquivo.stem: limite for limite, arquivo in arquivos}
        for (inst, nome, seed), linha in rodadas.items():
            if limites.get(inst) != linha["Limite_s"] or nome not in METODOS or seed not in SEMENTES:
                raise ValueError(f"Rodada incompatível com este experimento: {(inst, nome, seed)}")

        tarefas = [
            (limite, arquivo, nome, seed, parametros)
            for limite, arquivo in sorted(arquivos, reverse=True)
            if limite in tamanhos
            for nome in metodos
            for seed in sementes
            if (arquivo.stem, nome, seed) not in rodadas
        ]
        if not tarefas:
            gravar_csv(caminho_resumo, CAMPOS_RESUMO, resumir_rodadas(rodadas, arquivos))
            print(f"Nenhuma rodada pendente para a seleção. Resumo: {caminho_resumo}", flush=True)
            return

        total = len(tarefas)
        processos = min(processos, total)
        segundos = sum(tarefa[0] for tarefa in tarefas)
        estimativa = max(tarefas[0][0], segundos / processos)
        horas, resto = divmod(round(estimativa), 3600)
        minutos, segundos_estimados = divmod(resto, 60)
        print(
            f"Perfil {perfil} | {total} rodadas pendentes | {processos} processos | "
            f"mínimo teórico {horas:02d}:{minutos:02d}:{segundos_estimados:02d}",
            flush=True,
        )

        contexto = mp.get_context("spawn")
        try:
            with contexto.Pool(processes=processos, initializer=configurar_processo) as pool:
                resultados = pool.imap_unordered(processar_rodada, tarefas, chunksize=1)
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
            gravar_csv(caminho_resumo, CAMPOS_RESUMO, resumir_rodadas(rodadas, arquivos))
            print(f"Rodadas: {caminho_rodadas}\nResumo: {caminho_resumo}", flush=True)


def inteiro_positivo(valor):
    try:
        numero = int(valor)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("informe um número inteiro positivo") from exc
    if numero < 1:
        raise argparse.ArgumentTypeError("informe um número inteiro positivo")
    return numero


def analisar_argumentos():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Executa em paralelo os métodos do CFLP com o limite oficial por rodada.",
    )
    parser.add_argument(
        "--processos", type=inteiro_positivo, default=min(4, cpus), metavar="N",
        help="número de processos simultâneos (padrão: até 4, conforme a afinidade da CPU)",
    )
    parser.add_argument(
        "--instancias", type=int, choices=(4, *TAMANHOS_OFICIAIS), nargs="+", metavar="N",
        help="números de facilidades a executar, ex.: 4 50 (padrão: todas)",
    )
    parser.add_argument(
        "--metodos", choices=tuple(METODOS), nargs="+", metavar="NOME",
        help="nomes dos métodos, ex.: GA 'GRASP + SA' (padrão: todos)",
    )
    parser.add_argument(
        "--sementes", type=int, choices=SEMENTES, nargs="+", metavar="SEMENTE",
        help="sementes do protocolo para uma execução parcial (padrão: as dez)",
    )
    parser.add_argument(
        "--zip", type=Path, default=ARQUIVO_ZIP, metavar="ARQUIVO",
        help="ZIP fornecido; se ausente, baixa o arquivo do Drive para este caminho",
    )
    parser.add_argument(
        "--perfil", choices=tuple(PERFIS), default="ajustado",
        help="configuração do GRASP e do SA matricial (padrão: ajustado)",
    )
    parser.add_argument(
        "--saida", type=Path, metavar="DIRETORIO",
        help="diretório dos CSVs (padrão: resultados_multif_cpu_v2/<perfil>)",
    )
    parser.epilog = (
        f"Métodos: {', '.join(METODOS)}. Sementes: {', '.join(map(str, SEMENTES))}."
    )
    args = parser.parse_args()
    if args.processos > cpus:
        parser.error(f"--processos não pode exceder os {cpus} CPUs lógicos disponíveis.")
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
        saida = args.saida if args.saida is not None else PASTA_RESULTADOS / args.perfil
        executar_experimento(arquivos, tamanhos, metodos, sementes, args.processos, saida, args.perfil)
    except KeyboardInterrupt:
        print("Execução interrompida. Repita o mesmo comando para retomar.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError) as erro:
        print(erro, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
