"""Gera figuras PNG a partir dos CSVs do servidor e do Diagnóstico do GRASP."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, PercentFormatter

PASTA = Path(__file__).resolve().parent
ORIGINAL = PASTA / "resultados_multif_cpu"
AJUSTADO = PASTA / "resultados_multif_cpu_v2" / "ajustado"
V3 = PASTA / "resultados_multif_cpu_v3"
SAIDA = PASTA / "plots_multif"
SAIDA_AJUSTADA = PASTA / "plots_multif_v2"
SAIDA_V3 = PASTA / "plots_multif_v3"

CORES = {
    "Gulosa": "#345987",
    "GRASP": "#a15119",
    "GRASP + SA": "#903971",
    "GRASP + SA com grafos": "#167160",
    "GA": "#5e54a3",
}
METODOS = tuple(CORES)
METODOS_V3 = ("Gulosa", "GRASP", "GRASP + SA", "GRASP com grafos", "GRASP + SA com grafos", "GA")
ROTULOS = {
    "GRASP com grafos": "GRASP · grafos",
    "GRASP + SA com grafos": "GRASP + SA · grafos",
}

# Diagnostico_do_GRASP.pdf, p. 2. Valores publicados com uma casa decimal.
# Cada linha segue a ordem de METODOS e usa o menor Best do próprio relatório.
AVG_GAP_CLAUDE = {
    50: (14.2, 73.2, 73.8, 1.2, 3.9),
    100: (7.2, 99.2, 99.0, 3.5, 27.4),
    150: (0.8, 102.7, 102.9, 2.3, 51.5),
    200: (4.5, 119.9, 120.5, 1.0, 58.3),
    250: (0.4, 131.4, 130.9, 4.6, 73.0),
    300: (0.9, 140.1, 140.3, 12.1, 95.2),
    400: (1.0, 148.5, 148.6, 11.2, 98.8),
    500: (0.9, 165.0, 165.1, 16.9, 117.6),
    600: (0.4, 162.9, 162.9, 13.7, 115.5),
}

# Diagnostico_do_GRASP.pdf, p. 5. Custos originais, ajustados e da gulosa.
# Os valores originais do GRASP em I_50 e I_100 são aproximações no PDF.
PILOTOS_CLAUDE = (
    ("I_50", "4 sementes · 20 s por rodada", ("Grafos", "GRASP"),
     (36372, 63000), (31722, 34610), (40061, 40061), (1,)),
    ("I_100", "4 sementes · 40 s por rodada", ("Grafos", "GRASP"),
     (74592, 144000), (59530, 67262), (76584, 76584), (1,)),
    ("I_300 · grafos", "2 sementes · 150 s por rodada", ("Teste 1", "Teste 2"),
     (169175, 171140), (132606, 130343), (151511, 153474), ()),
)


def tamanho_instancia(nome):
    return 4 if nome == "toy" else int(nome.removeprefix("InstanciaI_"))


def rotulo_instancia(tamanho):
    return "toy" if tamanho == 4 else f"I_{tamanho}"


def numero(campo):
    if not campo:
        return None
    valor = float(campo)
    if not math.isfinite(valor):
        raise ValueError(f"Valor inválido no CSV: {campo}")
    return valor


def ler_resumo(pasta):
    caminho = pasta / "resumo_multif.csv"
    resumo = {}
    with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
        for linha in csv.DictReader(arquivo):
            chave = tamanho_instancia(linha["Inst"]), linha["MH"]
            if chave in resumo:
                raise ValueError(f"Linha duplicada em {caminho}: {chave}")
            if int(linha["Rodadas"]) == int(linha["Viáveis"]) == 10:
                resumo[chave] = {campo: numero(linha[campo]) for campo in ("Best", "AvgV", "Gap")}
    return resumo


def ler_rodadas(pasta):
    caminho = pasta / "rodadas_multif.csv"
    grupos = {}
    with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
        for linha in csv.DictReader(arquivo):
            chave = tamanho_instancia(linha["Inst"]), linha["MH"]
            seed = int(linha["Semente"])
            grupo = grupos.setdefault(chave, {})
            if seed in grupo:
                raise ValueError(f"Semente duplicada em {caminho}: {chave}, {seed}")
            grupo[seed] = numero(linha["Best"])
    return grupos


def melhor_observado(resumo, *, metodos=METODOS):
    referencias = {}
    for (tamanho, metodo), dados in resumo.items():
        best = dados["Best"]
        if metodo in metodos and best is not None:
            referencias[tamanho] = min(best, referencias.get(tamanho, best))
    return referencias


def percentual_acima(valor, referencia):
    return 100 * (valor / referencia - 1) if valor is not None and referencia else math.nan


def avg_gap(resumo, referencias, tamanho, metodo):
    dados = resumo.get((tamanho, metodo), {})
    return percentual_acima(dados.get("AvgV"), referencias.get(tamanho))


def estilo():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#334155",
        "axes.titlecolor": "#182638",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "text.color": "#182638",
        "grid.color": "#dce3eb",
        "grid.linewidth": 0.75,
        "axes.axisbelow": True,
        "savefig.dpi": 180,
    })


def salvar(fig, pasta, nome):
    caminho = pasta / f"{nome}.png"
    fig.savefig(caminho, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    print(caminho)


def plotar_claude(resumo, referencias, pasta, *, rotulo_servidor="Servidor"):
    fig, eixos = plt.subplots(2, 3, figsize=(14, 7.2))
    fig.suptitle("Servidor e diagnóstico do Claude · distância média ao melhor custo observado",
                 fontsize=16, fontweight="bold")
    tamanhos = sorted(AVG_GAP_CLAUDE)
    for i, (ax, metodo) in enumerate(zip(eixos.flat, METODOS)):
        servidor = [avg_gap(resumo, referencias, j, metodo) for j in tamanhos]
        pdf = [AVG_GAP_CLAUDE[j][i] for j in tamanhos]
        ax.plot(tamanhos, servidor, "-o", color="#0059a8", lw=2, ms=4.5, label=rotulo_servidor)
        ax.plot(tamanhos, pdf, "--s", color="#a64a00", lw=1.8, ms=4.5,
                markerfacecolor="white", label="PDF do Claude")
        ax.set_title(ROTULOS.get(metodo, metodo), loc="left", fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.set_xticks(tamanhos)
        ax.tick_params(axis="x", labelsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y")
    eixos[1, 2].axis("off")
    handles, labels = eixos[0, 0].get_legend_handles_labels()
    eixos[1, 2].legend(handles, labels, loc="center", frameon=False)
    fig.supxlabel("Número de facilidades", y=0.09)
    fig.text(0.08, 0.033,
             "AvgGapBKS = 100 × (AvgV ÷ menor Best da instância − 1). Cada fonte usa seu próprio menor Best. "
             "A escala vertical varia por método.",
             fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.17, hspace=0.46, wspace=0.28)
    salvar(fig, pasta, "01_servidor_vs_claude_avg_gap_bks")


def plotar_metricas(resumo, referencias, pasta, *, versao="", metodos=METODOS):
    fig, (ax_bks, ax_gap, ax_detalhe) = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True)
    quantidade = {5: "cinco", 6: "seis"}.get(len(metodos), str(len(metodos)))
    fig.suptitle(f"Desempenho dos {quantidade} métodos nas instâncias do servidor{versao}",
                 fontsize=16, fontweight="bold")
    tamanhos = sorted(referencias)
    posicoes = range(len(tamanhos))
    estilos = {
        "Gulosa": ("#0059a8", "s", (0, (5, 2)), 6),
        "GRASP": ("#a64a00", "o", "-", 8),
        "GRASP + SA": ("#962363", "x", (0, (4, 2, 1, 2)), 5),
        "GRASP com grafos": ("#5b4aa5", "P", (0, (8, 3)), 7),
        "GRASP + SA com grafos": ("#00745c", "^", (0, (1, 2)), 7),
        "GA": ("#252e3b", "D", (0, (7, 2, 2, 2)), 6),
    }
    for metodo in metodos:
        cor, marcador, traco, tamanho = estilos[metodo]
        estilo_linha = dict(color=cor, marker=marcador, linestyle=traco, linewidth=1.7,
                            markersize=tamanho, markerfacecolor="none", markeredgewidth=1.35)
        label = ROTULOS.get(metodo, metodo)
        distancias = [avg_gap(resumo, referencias, j, metodo) for j in tamanhos]
        ax_bks.plot(posicoes, distancias, label=label, **estilo_linha)
        gaps = [resumo.get((j, metodo), {}).get("Gap") for j in tamanhos]
        gaps = [math.nan if gap is None else gap for gap in gaps]
        ax_gap.plot(posicoes, gaps, **estilo_linha)
        if metodo != "GA":
            ax_detalhe.plot(posicoes, gaps, **estilo_linha)

    ax_bks.set_title("Distância do custo médio ao menor Best da instância", loc="left", pad=10)
    ax_gap.set_title("Melhora em relação ao melhor custo inicial · Gap oficial", loc="left", pad=10)
    ax_detalhe.set_title("Gap oficial em detalhe · Gulosa e variantes do GRASP", loc="left", pad=10)
    for ax in (ax_bks, ax_gap, ax_detalhe):
        ax.yaxis.set_major_formatter(PercentFormatter())
        _, teto = ax.get_ylim()
        ax.set_ylim(bottom=-0.045 * teto)
        ax.grid(axis="y")
    ax_detalhe.set_xticks(list(posicoes), [rotulo_instancia(j) for j in tamanhos])
    ax_detalhe.set_xlabel("Instância")
    fig.legend(*ax_bks.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.94), ncol=len(metodos), frameon=False, handlelength=3.2)
    fig.text(0.08, 0.03,
             "Painel superior usa AvgV. Os dois painéis de Gap usam 100 × (BIni − Best) ÷ Best. "
             "Cada ponto usa dez rodadas viáveis.",
             fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.10, hspace=0.36)
    salvar(fig, pasta, "02_metricas_oficiais_servidor")


def plotar_variacao(rodadas, referencias, pasta, *, versao=""):
    fig, eixos = plt.subplots(3, 2, figsize=(14, 9.4))
    fig.suptitle("Variação do melhor custo final entre as dez sementes" + versao,
                 fontsize=16, fontweight="bold")
    tamanhos = sorted(referencias)
    for ax, metodo in zip(eixos.flat, METODOS):
        caixas, posicoes = [], []
        for posicao, tamanho in enumerate(tamanhos):
            custos = list(rodadas.get((tamanho, metodo), {}).values())
            if len(custos) == 10 and all(v is not None for v in custos) and referencias[tamanho]:
                caixas.append([percentual_acima(v, referencias[tamanho]) for v in custos])
                posicoes.append(posicao)
        cor = CORES[metodo]
        if caixas:
            ax.boxplot(caixas, positions=posicoes, widths=0.56, manage_ticks=False, patch_artist=True,
                       boxprops={"facecolor": cor, "edgecolor": cor, "alpha": 0.30},
                       medianprops={"color": cor, "linewidth": 1.8},
                       whiskerprops={"color": cor}, capprops={"color": cor},
                       flierprops={"markeredgecolor": cor, "markersize": 3})
        ax.set_title(ROTULOS.get(metodo, metodo), loc="left", fontweight="bold")
        ax.set_xticks(range(len(tamanhos)), [rotulo_instancia(j) for j in tamanhos],
                      rotation=45, ha="right", fontsize=8)
        ax.set_xlim(-0.55, len(tamanhos) - 0.45)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.grid(axis="y")
    eixos[2, 1].axis("off")
    eixos[2, 1].text(0.08, 0.60,
                     "Cada caixa resume os custos finais\nde dez sementes. Os valores estão em\n"
                     "percentual acima do menor Best\nobservado na mesma instância.",
                     transform=eixos[2, 1].transAxes, fontsize=11, linespacing=1.55)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.10, hspace=0.63, wspace=0.23)
    salvar(fig, pasta, "03_variacao_por_semente")


def plotar_pilotos(pasta):
    fig, eixos = plt.subplots(1, 3, figsize=(14, 5.3))
    fig.suptitle("Testes-piloto relatados no diagnóstico do Claude",
                 fontsize=16, fontweight="bold")
    for ax, (titulo, condicoes, rotulos, original, ajustado, gulosa, aproximados) in zip(
        eixos, PILOTOS_CLAUDE
    ):
        for indice, (valores, label, cor) in enumerate((
            (original, "Original · PDF", "#526274"),
            (ajustado, "Ajustado · PDF", "#167160"),
            (gulosa, "Gulosa · PDF", "#b46731"),
        )):
            barras = ax.bar([(i + (indice - 1) * 0.24) for i in range(len(rotulos))],
                            valores, width=0.22, label=label, color=cor)
            textos = [
                ("≈" if indice == 0 and i in aproximados else "") + f"{v / 1000:.1f}".replace(".", ",")
                for i, v in enumerate(valores)
            ]
            ax.bar_label(barras, labels=textos, fontsize=8, padding=4)
        ax.set_xticks(range(len(rotulos)), rotulos)
        ax.set_title(titulo, loc="left", fontweight="bold", pad=26)
        ax.text(0, 1.025, condicoes, transform=ax.transAxes, fontsize=9)
        ax.set_ylim(0, 1.17 * max(*original, *ajustado, *gulosa))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))
        ax.grid(axis="y")
    eixos[0].set_ylabel("Custo (mil)")
    fig.legend(*eixos[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.89), ncol=3, frameon=False)
    fig.text(0.075, 0.045,
             "Na I_50 e na I_100, a gulosa usa 50 s e 100 s por rodada, respectivamente. "
             "Na I_300, os três métodos usam 150 s. Fonte: Diagnóstico do GRASP, p. 5.",
             fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.69, bottom=0.17, wspace=0.25)
    salvar(fig, pasta, "04_testes_piloto_claude")


def plotar_ajuste(original, ajustado, pasta):
    comuns = {
        chave for chave in original.keys() & ajustado.keys()
        if original[chave]["AvgV"] and ajustado[chave]["AvgV"] is not None
    }
    if not comuns:
        return False
    tamanhos = sorted({tamanho for tamanho, _ in comuns})
    valores = [
        [
            100 * (original[j, metodo]["AvgV"] - ajustado[j, metodo]["AvgV"])
            / original[j, metodo]["AvgV"] if (j, metodo) in comuns else math.nan
            for j in tamanhos
        ]
        for metodo in METODOS
    ]
    limite = max(1, *(abs(v) for linha in valores for v in linha if math.isfinite(v)))
    fig, ax = plt.subplots(figsize=(max(8, len(tamanhos) * 0.90), 4.7), layout="constrained")
    imagem = ax.imshow(valores, cmap="BrBG", norm=TwoSlopeNorm(vmin=-limite, vcenter=0, vmax=limite),
                      aspect="auto")
    for i, linha in enumerate(valores):
        for j, valor in enumerate(linha):
            cor = "white" if abs(valor) > 0.64 * limite else "#182638"
            texto = f"{valor:+.1f}%" if math.isfinite(valor) else "—"
            ax.text(j, i, texto, ha="center", va="center", fontsize=9, color=cor)
    ax.set_xticks(range(len(tamanhos)), [rotulo_instancia(j) for j in tamanhos])
    ax.set_yticks(range(len(METODOS)), [ROTULOS.get(m, m) for m in METODOS])
    ax.set_title("Redução do custo médio após o ajuste · resultados do servidor",
                 fontweight="bold", pad=16)
    ax.set_xlabel("Positivo indica redução de AvgV. Cada célula usa dez rodadas viáveis por versão.")
    fig.colorbar(imagem, ax=ax, format=PercentFormatter(decimals=0), pad=0.02)
    salvar(fig, pasta, "05_servidor_original_vs_ajustado")
    return True


def plotar_experimento(resumo, rodadas, pasta, *, versao=""):
    pasta.mkdir(parents=True, exist_ok=True)
    referencias = melhor_observado(resumo)
    plotar_claude(resumo, referencias, pasta, rotulo_servidor=f"Servidor{versao}")
    plotar_metricas(resumo, referencias, pasta, versao=versao)
    if rodadas:
        plotar_variacao(rodadas, referencias, pasta, versao=versao)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ORIGINAL, help="pasta dos CSVs originais")
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--ajustado", type=Path, help="gera somente os PNGs da V2 com os CSVs desta pasta")
    modo.add_argument("--somente-original", action="store_true", help="gera somente os PNGs originais")
    modo.add_argument("--v3", type=Path, nargs="?", const=V3,
                      help="gera o plot 02 da V3, com opção de indicar a pasta do resumo")
    parser.add_argument("--saida", type=Path,
                        help="destino dos PNGs do modo selecionado")
    args = parser.parse_args()

    if args.v3 is not None:
        try:
            resumo = ler_resumo(args.v3)
            referencias = melhor_observado(resumo, metodos=METODOS_V3)
            if not referencias:
                raise ValueError("O resumo da V3 ainda não contém grupos com dez rodadas viáveis.")
            destino = args.saida or SAIDA_V3
            destino.mkdir(parents=True, exist_ok=True)
        except (OSError, KeyError, ValueError) as erro:
            parser.error(str(erro))
        estilo()
        plotar_metricas(resumo, referencias, destino, versao=" · V3", metodos=METODOS_V3)
        return 0

    somente_v2 = args.ajustado is not None
    pasta_ajustada = args.ajustado or AJUSTADO
    destino_original = SAIDA if somente_v2 else (args.saida or SAIDA)
    destino_ajustado = (args.saida or SAIDA_AJUSTADA) if somente_v2 else SAIDA_AJUSTADA
    if destino_original.resolve() == destino_ajustado.resolve():
        parser.error("Escolha pastas diferentes para os PNGs originais e da V2.")
    if not args.somente_original and args.original.resolve() == pasta_ajustada.resolve():
        parser.error("--original e --ajustado devem apontar para execuções diferentes.")

    try:
        original = ler_resumo(args.original)
        if not original:
            raise ValueError("O resumo original ainda não contém grupos com dez rodadas viáveis.")
        rodadas_originais = {} if somente_v2 else ler_rodadas(args.original)
        ajustado = {}
        rodadas_ajustadas = {}
        if not args.somente_original and (somente_v2 or (pasta_ajustada / "resumo_multif.csv").is_file()):
            ajustado = ler_resumo(pasta_ajustada)
            if somente_v2 and not ajustado:
                raise ValueError("O resumo da V2 ainda não contém grupos com dez rodadas viáveis.")
            if ajustado and (pasta_ajustada / "rodadas_multif.csv").is_file():
                rodadas_ajustadas = ler_rodadas(pasta_ajustada)
    except (OSError, KeyError, ValueError) as erro:
        parser.error(str(erro))

    estilo()
    if not somente_v2:
        plotar_experimento(original, rodadas_originais, destino_original)
        plotar_pilotos(destino_original)
    if ajustado:
        plotar_experimento(ajustado, rodadas_ajustadas, destino_ajustado, versao=" · V2 ajustada")
        if not rodadas_ajustadas:
            print(f"Boxplots da V2 aguardam rodadas_multif.csv em {pasta_ajustada}.")
        if not plotar_ajuste(original, ajustado, destino_ajustado):
            print("A comparação direta aguarda grupos completos em comum entre as duas versões.")
    elif not args.somente_original:
        print(f"Gráficos da V2 aguardam grupos completos em {pasta_ajustada}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
