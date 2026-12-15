"""Compara os seis métodos da V3 com SciPy/HiGHS."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from plotar_comparativo_multif import estilo, numero, rotulo_instancia, salvar, tamanho_instancia
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

PASTA = Path(__file__).resolve().parent
PASTA_SCIPY = PASTA / "resultados_scipy"
RESUMO_V3 = PASTA / "resultados_multif_cpu_v3" / "resumo_multif.csv"
SCIPY_20X = PASTA_SCIPY / "referencia_20x_20261208" / "I100_and_I1000.csv"
COMPLEMENTOS = tuple(PASTA_SCIPY / "referencia_1000s" / f"I_{j}.csv" for j in (4, 50))
SAIDA = PASTA / "plots_V3_scipy"
METODOS = {
    "Gulosa": ("Guloso", "#24548b", "o", "-"),
    "GRASP": ("GRASP", "#a64a00", "s", "--"),
    "GRASP + SA": ("GRASP+SA", "#7c3d96", "^", "-."),
    "GRASP com grafos": ("GRASP_grafos", "#00775d", "D", "-"),
    "GRASP + SA com grafos": ("GRASP+SA_grafos", "#a82845", "v", ":"),
    "GA": ("GA", "#3e4a56", "P", "--"),
}


@dataclass(frozen=True)
class Referencia:
    arquivo: Path
    status: str
    otimo: float | None
    viavel: float | None
    inferior: float | None

    @property
    def custo(self):
        return self.otimo if self.otimo is not None else self.viavel


def ler_referencias(principal, complementos):
    referencias = {}
    for caminho in (principal, *complementos):
        vistos = set()
        with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
            for r in csv.DictReader(arquivo):
                j = tamanho_instancia(r["Inst"])
                if j in vistos:
                    raise ValueError(f"Instância duplicada no CSV SciPy {caminho}: {r['Inst']}.")
                vistos.add(j)
                ref = Referencia(caminho, r["Status"], numero(r["Otimo"]),
                                 numero(r["ViavelValidadoNoScript"]), numero(r["LimiteInferior"]))
                if (ref.status == "OTIMO") != (ref.otimo is not None):
                    raise ValueError(f"Certificação inconsistente no CSV SciPy para {r['Inst']}.")
                referencias.setdefault(j, ref)
    return referencias


def ler_v3(caminho):
    resumo = {}
    with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
        for r in csv.DictReader(arquivo):
            metodo = r["MH"]
            if metodo not in METODOS:
                continue
            chave = (tamanho_instancia(r["Inst"]), metodo)
            if chave in resumo:
                raise ValueError(f"Método duplicado no resumo da V3: {chave}.")
            best, media = numero(r["Best"]), numero(r["AvgV"])
            if r["Rodadas"] != "10" or r["Viáveis"] != "10" or best is None or media is None:
                raise ValueError(f"Faltam dez rodadas viáveis para {r['Inst']} / {metodo}.")
            resumo[chave] = (best, media)
    return resumo


def diferenca(custo, referencia):
    if referencia is None or referencia <= 0:
        return None
    return 100 * (custo - referencia) / referencia


def comparar(resumo, referencias):
    if not resumo:
        raise ValueError("O resumo da V3 não contém os métodos selecionados.")
    for j in sorted({j for j, _ in resumo}):
        ref = referencias.get(j)
        if ref is None:
            raise ValueError(f"Falta a referência do SciPy para {rotulo_instancia(j)}.")
        for metodo, (rotulo, *_) in METODOS.items():
            if (j, metodo) not in resumo:
                raise ValueError(f"Falta {metodo} no resumo da V3 para {rotulo_instancia(j)}.")
            best, media = resumo[j, metodo]
            if ref.inferior is not None and best < ref.inferior - 1e-5:
                raise ValueError(f"{rotulo_instancia(j)} / {metodo}: Best da V3 abaixo do limite do SciPy.")
            fonte = ref.arquivo.resolve()
            yield {
                "Inst": rotulo_instancia(j), "Facilidades": j, "MH": rotulo,
                "Best_V3": best, "AvgV_V3": media, "Status_SciPy": ref.status,
                "Otimo_SciPy": ref.otimo, "Viavel_SciPy": ref.viavel, "LimiteInferior_SciPy": ref.inferior,
                "Referencia_SciPy": ref.custo, "Fonte_SciPy": str(fonte.relative_to(PASTA) if fonte.is_relative_to(PASTA) else fonte),
                "DifBest_SciPy_pct": diferenca(best, ref.custo),
                "DifAvgV_SciPy_pct": diferenca(media, ref.custo),
                "DistBest_LimiteInferior_pct": diferenca(best, ref.inferior),
            }


def plotar(linhas, pasta, *, campo, titulo, subtitulo, rodape, nome):
    instancias = {r["Inst"]: r["Otimo_SciPy"] is not None for r in linhas}
    xs = range(len(instancias))
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    fig.subplots_adjust(left=0.102, right=0.976, top=0.78, bottom=0.22)
    fig.text(0.102, 0.95, titulo, fontsize=17, fontweight="bold")
    fig.text(0.102, 0.895, subtitulo, fontsize=10, color="#475569")
    ax.axhline(0, color="#607084", linewidth=1, zorder=1)
    for rotulo, cor, marcador, traco in METODOS.values():
        dados = [r[campo] for r in linhas if r["MH"] == rotulo]
        ax.plot(xs, [d if d is not None else float("nan") for d in dados], label=rotulo,
                color=cor, marker=marcador, linestyle=traco, linewidth=1.9, markersize=5.7,
                markeredgecolor="white", markeredgewidth=0.55)
    ax.set_xticks(list(xs), [f"{inst}*" if otimo else inst for inst, otimo in instancias.items()])
    ax.set_xlabel("Instância", labelpad=8)
    ax.set_ylabel("Diferença relativa (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.11), ncol=len(METODOS),
              frameon=False, borderaxespad=0, columnspacing=1.5, fontsize=9)
    fig.text(0.102, 0.035, f"{rodape}\n* Ótimo comprovado pelo SciPy/HiGHS.", fontsize=9,
             color="#475569", linespacing=1.55)
    salvar(fig, pasta, nome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3", type=Path, default=RESUMO_V3, help="resumo_multif.csv da V3")
    parser.add_argument("--scipy", type=Path, default=SCIPY_20X, help="CSV consolidado do SciPy")
    parser.add_argument("--scipy-complemento", type=Path, nargs="*", default=COMPLEMENTOS,
                        help="CSVs para instâncias ausentes no consolidado (padrão: toy e I_50)")
    parser.add_argument("--saida", type=Path, default=SAIDA, help="pasta dos PNGs e do CSV comparativo")
    args = parser.parse_args()

    try:
        linhas = list(comparar(ler_v3(args.v3), ler_referencias(args.scipy, args.scipy_complemento)))
    except (OSError, ValueError, KeyError) as erro:
        parser.error(str(erro))
    args.saida.mkdir(parents=True, exist_ok=True)
    caminho_csv = args.saida / "comparativo_V3_scipy.csv"
    with caminho_csv.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)

    estilo()
    nota_custo = "Referência: ótimo comprovado, quando disponível, ou custo viável do próprio SciPy. Valor negativo favorece a V3."
    plotar(linhas, args.saida, campo="DifAvgV_SciPy_pct", nome="01_avgv_vs_custo_scipy",
           titulo="V3 × SciPy · custo médio das dez rodadas",
           subtitulo="Diferença entre o AvgV de cada método e o custo de referência do SciPy.", rodape=nota_custo)
    plotar(linhas, args.saida, campo="DifBest_SciPy_pct", nome="02_best_vs_custo_scipy",
           titulo="V3 × SciPy · melhor custo entre dez rodadas",
           subtitulo="Diferença entre o Best de cada método e o custo de referência do SciPy.", rodape=nota_custo)
    plotar(linhas, args.saida, campo="DistBest_LimiteInferior_pct", nome="03_best_vs_limite_inferior_scipy",
           titulo="V3 × SciPy · distância ao limite inferior",
           subtitulo="Diferença entre o Best de cada método e o limite inferior calculado pelo HiGHS.",
           rodape="Nas instâncias sem ótimo comprovado, essa distância é um teto para a diferença relativa ao ótimo.")
    print(f"{len(linhas)} comparações em {caminho_csv}")


if __name__ == "__main__":
    main()
