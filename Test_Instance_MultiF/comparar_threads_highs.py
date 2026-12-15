"""Compara 1 e 10 threads do HiGHS no mesmo modelo do CFLP.

Cada busca roda em um processo próprio, em sequência, para que a medição
de tempo não inclua disputa entre as duas configurações. Requer highspy
1.15 ou posterior além das dependências de resolver_otimos_scipy.py.
"""

import argparse
from functools import partial
import math
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import resolver_otimos_scipy as modelo
import numpy as np
from scipy.optimize import LinearConstraint, OptimizeResult
from scipy.sparse import csc_matrix, vstack

try:
    import highspy
except ImportError:
    highspy = None

THREADS = (1, 10)
SEMENTE = 42
PASTA_RESULTADOS = Path(__file__).resolve().parent / "resultados_scipy" / "comparacao_threads"
CAMPOS = ("Par", "OrdemNoPar", "Threads", "VersaoHiGHS", "SementeHiGHS", "Orcamento_s", *modelo.CAMPOS)


def conferir(status, acao):
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS não conseguiu {acao}: {status}")


def resolver_highspy(custos, *, integrality, bounds, constraints, options, threads):
    """Entrega o mesmo MILP ao HiGHS nativo e devolve o resultado ao modelo."""
    inicio = perf_counter()
    blocos = [constraints] if isinstance(constraints, LinearConstraint) else constraints
    matriz = csc_matrix(blocos[0].A) if len(blocos) == 1 else vstack(
        [bloco.A for bloco in blocos], format="csc"
    )

    lp = highspy.HighsLp()
    lp.num_row_, lp.num_col_ = matriz.shape
    lp.col_cost_ = np.asarray(custos, dtype=np.float64)
    lp.col_lower_ = np.asarray(bounds.lb, dtype=np.float64)
    lp.col_upper_ = np.asarray(bounds.ub, dtype=np.float64)
    lp.row_lower_ = np.concatenate([bloco.lb for bloco in blocos])
    lp.row_upper_ = np.concatenate([bloco.ub for bloco in blocos])
    lp.a_matrix_.num_row_, lp.a_matrix_.num_col_ = matriz.shape
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = matriz.indptr
    lp.a_matrix_.index_ = matriz.indices
    lp.a_matrix_.value_ = matriz.data

    solver = highspy.Highs()
    for chave, valor in {
        "output_flag": options["disp"], "threads": threads, "parallel": "on",
        "random_seed": SEMENTE, "mip_rel_gap": options["mip_rel_gap"],
    }.items():
        conferir(solver.setOptionValue(chave, valor), f"configurar {chave}")

    conferir(solver.passModel(lp), "carregar o modelo")
    colunas_inteiras = np.flatnonzero(integrality).astype(np.int32)
    if colunas_inteiras.size:
        conferir(solver.changeColsIntegrality(
            colunas_inteiras.size, colunas_inteiras, integrality[colunas_inteiras],
        ), "configurar as variáveis inteiras")

    if "time_limit" in options:
        restante = options["time_limit"] - (perf_counter() - inicio)
        if restante <= 0:
            return OptimizeResult(status=1, x=None, fun=None, mip_dual_bound=None)
        conferir(solver.setOptionValue("time_limit", restante), "configurar o limite de tempo")

    status = solver.run()
    if status == highspy.HighsStatus.kError:
        raise RuntimeError(f"Falha do HiGHS: {solver.modelStatusToString(solver.getModelStatus())}")

    estados = highspy.HighsModelStatus
    codigo = {
        estados.kOptimal: 0, estados.kTimeLimit: 1, estados.kIterationLimit: 1,
        estados.kInfeasible: 2, estados.kUnbounded: 3,
    }.get(solver.getModelStatus(), 4)
    info = solver.getInfo()
    solucao = solver.getSolution()
    viavel = solucao.value_valid and (
        info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible
    )
    return OptimizeResult(
        status=codigo,
        x=np.asarray(solucao.col_value) if viavel else None,
        fun=info.objective_function_value if viavel else None,
        mip_dual_bound=info.mip_dual_bound if info.valid and codigo in (0, 1) else None,
    )


def medir(tarefa):
    par, ordem, threads, caminho, tamanho, segundos, log, referencia = tarefa
    instance = modelo.base.load_instance_from_txt(caminho)
    if instance.J != tamanho:
        raise ValueError(f"{caminho.name} declara {instance.J} facilidades; esperadas {tamanho}.")
    versao = highspy.Highs().version()
    print(f"{caminho.stem} | par {par} | {threads} thread(s) | HiGHS {versao}", flush=True)
    executar = partial(resolver_highspy, threads=threads)
    resultado = modelo.resolver_instancia(instance, segundos, log, resolver_milp=executar)
    return {
        "Par": par, "OrdemNoPar": ordem, "Threads": threads, "VersaoHiGHS": versao,
        "SementeHiGHS": SEMENTE, "Orcamento_s": segundos,
        **modelo.linha_csv(caminho.stem, resultado, referencia),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instancia", type=int, choices=modelo.TAMANHOS, default=1000,
                        help="número de facilidades da instância (padrão: 1000)")
    parser.add_argument("--tempo", type=float, default=300, metavar="SEGUNDOS",
                        help="mesmo orçamento de busca para cada configuração (padrão: 300)")
    parser.add_argument("--repeticoes", type=int, default=1, metavar="N",
                        help="número de pares, alternando a ordem (padrão: 1)")
    parser.add_argument("--saida", type=Path, help="arquivo CSV para os resultados")
    parser.add_argument("--log", action="store_true", help="mostra o progresso interno do HiGHS")
    args = parser.parse_args()
    if not math.isfinite(args.tempo) or args.tempo <= 0 or args.repeticoes < 1:
        parser.error("Informe --tempo finito e positivo e pelo menos uma repetição.")
    if highspy is None:
        parser.error('Instale highspy no ambiente usado: python3 -m pip install "highspy>=1.15".')
    solver = highspy.Highs()
    if (solver.versionMajor(), solver.versionMinor()) < (1, 15):
        parser.error(f"HiGHS {solver.version()} detectado. O teste requer highspy 1.15 ou posterior.")

    saida = args.saida or PASTA_RESULTADOS / f"I_{args.instancia}_{args.tempo:g}s.csv"
    with modelo.base.bloquear(saida.with_suffix(".lock")):
        if saida.exists():
            parser.error(f"{saida} já existe. Use --saida para gravar em outro arquivo.")
        caminho = dict(modelo.caminhos_instancias())[args.instancia]
        referencia = modelo.melhores_mh().get(caminho.stem, (None, None))
        tarefas = [
            (par, ordem, threads, caminho, args.instancia, args.tempo, args.log, referencia)
            for par in range(1, args.repeticoes + 1)
            for ordem, threads in enumerate(THREADS if par % 2 else reversed(THREADS), 1)
        ]
        linhas = []
        # Um processo novo por busca isola o escalonador global do HiGHS.
        contexto = mp.get_context("spawn")
        with contexto.Pool(1, initializer=modelo.base.configurar_processo, maxtasksperchild=1) as pool:
            for linha in pool.imap(medir, tarefas, chunksize=1):
                linhas.append(linha)
                modelo.base.gravar_csv(saida, CAMPOS, linhas)
                print(
                    f"  {linha['Status']} | {linha['Threads']} thread(s) | "
                    f"tempo {linha['Tempo_s']:.3f} s | ótimo {linha['Otimo']} | "
                    f"melhor custo {linha['MelhorCustoConhecido']} | "
                    f"limite inferior {linha['LimiteInferior']}",
                    flush=True,
                )
    print(f"CSV: {saida.resolve()}", flush=True)


if __name__ == "__main__":
    main()
