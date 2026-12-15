#!/usr/bin/env bash
set -euo pipefail

pasta_mh=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
projeto="$pasta_mh/Test_Instance_MultiF"
python_bin=${PYTHON_BIN:-python3}
processos=4
tempo=600
saida=""
v2="$projeto/resultados_multif_cpu_v2/ajustado"
somente_consolidar=false
tamanhos=(1000 900 800 700 600 500 400 300 250 200 150 100 50 4)

ajuda() {
    cat <<'USO'
Uso: bash MH/rodar_referencia_scipy.sh [opções]

  --processos N           Instâncias em paralelo (padrão: 4)
  --tempo SEGUNDOS        Orçamento por instância (padrão: 600; 0 sem limite)
  --saida PASTA           Pasta dos CSVs (padrão: resultados_scipy/referencia_600s)
  --v2 PASTA              Pasta dos CSVs da V2 (padrão: perfil ajustado)
  --somente-consolidar    Atualiza os CSVs finais com as buscas já gravadas
  -h, --help              Mostra esta ajuda

Defina PYTHON_BIN para usar o Python de outro ambiente. A execução mantém um
CSV por instância e retoma as pendentes ao repetir o comando.
USO
}

falhar() {
    printf '%s\n' "$*" >&2
    exit 1
}

while (( $# )); do
    case "$1" in
        --processos|--tempo|--saida|--v2)
            (( $# >= 2 )) || falhar "Falta um valor para $1."
            case "$1" in
                --processos) processos=$2 ;;
                --tempo) tempo=$2 ;;
                --saida) saida=$2 ;;
                --v2) v2=$2 ;;
            esac
            shift 2
            ;;
        --somente-consolidar)
            somente_consolidar=true
            shift
            ;;
        -h|--help)
            ajuda
            exit 0
            ;;
        *)
            falhar "Opção desconhecida: $1. Use --help."
            ;;
    esac
done

[[ "$processos" =~ ^[1-9][0-9]*$ ]] || falhar "--processos precisa ser um inteiro positivo."
[[ "$tempo" =~ ^(0|[1-9][0-9]*)$ ]] || falhar "--tempo precisa ser um inteiro não negativo."
saida=${saida:-"$projeto/resultados_scipy/referencia_${tempo}s"}
mkdir -p -- "$saida"
exec 9>"$saida/.referencia.lock"
flock -n 9 || falhar "Já existe uma execução escrevendo em $saida."

config="$saida/tempo_por_instancia.txt"
if [[ -f "$config" ]] && [[ "$(<"$config")" != "$tempo" ]]; then
    falhar "Esta pasta foi usada com outro orçamento. Use o mesmo --tempo ou mude --saida."
fi

pendentes=()
for tamanho in "${tamanhos[@]}"; do
    if [[ ! -s "$saida/I_$tamanho.csv" ]]; then
        pendentes+=("$tamanho")
    fi
done
if (( ${#pendentes[@]} )) && "$somente_consolidar"; then
    falhar "Faltam CSVs do SciPy para consolidar os tamanhos: ${pendentes[*]}."
fi

if (( ${#pendentes[@]} )); then
    if [[ ! -f "$config" ]] && (( ${#pendentes[@]} < ${#tamanhos[@]} )); then
        falhar "A pasta contém resultados parciais sem orçamento registrado. Use outra saída."
    fi
    printf '%s\n' "$tempo" > "$config"
    printf '%s instância(s) pendente(s), até %s processos simultâneos.\n' "${#pendentes[@]}" "$processos"
    printf '%s\n' "${pendentes[@]}" |
        xargs -P "$processos" -I '{}' "$python_bin" "$projeto/resolver_otimos_scipy.py" \
            --instancias '{}' --tempo "$tempo" --saida "$saida/I_{}.csv"
fi

"$python_bin" - "$saida" "$projeto/resultados_multif_cpu" "$v2" "${tamanhos[@]}" <<'PYTHON'
import csv
import sys
from pathlib import Path

saida, original, ajustada = map(Path, sys.argv[1:4])
tamanhos = sorted(map(int, sys.argv[4:]))
fontes = (("Original", original), ("V2 ajustada", ajustada))
tolerancia = 1e-5


def ler_csv(caminho):
    with caminho.open(newline="", encoding="utf-8-sig") as arquivo:
        leitor = csv.DictReader(arquivo)
        return leitor.fieldnames, list(leitor)


def gravar_csv(caminho, campos, linhas):
    parcial = caminho.with_suffix(".csv.part")
    with parcial.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(linhas)
    parcial.replace(caminho)


def inteiro(valor):
    return int(valor) if valor else None


def menor_custo_mh():
    melhores = {}
    for versao, pasta in fontes:
        for arquivo in ("rodadas_multif.csv", "resumo_multif.csv"):
            caminho = pasta / arquivo
            if not caminho.is_file():
                continue
            _, linhas = ler_csv(caminho)
            for linha in linhas:
                nome, custo = linha["Inst"], inteiro(linha["Best"])
                if custo is not None and (nome not in melhores or custo < melhores[nome][0]):
                    melhores[nome] = custo, f"MH {versao}"
    return melhores


def consolidar_scipy():
    melhores = menor_custo_mh()
    campos_scipy, referencias = None, {}
    for tamanho in tamanhos:
        caminho = saida / f"I_{tamanho}.csv"
        campos, linhas = ler_csv(caminho)
        nome = "toy" if tamanho == 4 else f"InstanciaI_{tamanho}"
        if len(linhas) != 1 or linhas[0]["Inst"] != nome or (campos_scipy and campos != campos_scipy):
            raise ValueError(f"CSV inesperado em {caminho}.")
        campos_scipy = campos
        linha = linhas[0]
        mh, origem_mh = melhores.get(nome, (None, ""))
        mh_gravado = inteiro(linha["MelhorMH"])
        if mh_gravado is not None and (mh is None or mh_gravado < mh):
            mh, origem_mh = mh_gravado, "MH registrada na execução do SciPy"

        viavel = inteiro(linha["ViavelValidadoNoScript"])
        otimo = inteiro(linha["Otimo"])
        inferior = float(linha["LimiteInferior"]) if linha["LimiteInferior"] else None
        viaveis = [(custo, origem) for custo, origem in (
            (otimo, "Ótimo comprovado"), (viavel, "Solução validada pelo script SciPy"), (mh, origem_mh),
        ) if custo is not None]
        bks, origem = min(viaveis, key=lambda item: item[0]) if viaveis else (None, "")
        if bks is not None and (
            linha["Status"] == "INVIAVEL" or inferior is not None and inferior > bks + tolerancia
            or otimo is not None and bks < otimo
        ):
            raise ValueError(f"{nome}: o custo viável registrado contradiz a certificação do solver.")
        gap = None
        if inferior is not None and bks is not None:
            gap = 0.0 if bks == 0 else round(100 * max(0, bks - inferior) / bks, 8)
        linha.update(MelhorCustoConhecido=bks, OrigemMelhorCusto=origem, MelhorMH=mh, GapComprovacaoPct=gap)
        referencias[nome] = linha
    return campos_scipy, referencias


def gap_bks(custo, bks):
    return round(100 * (float(custo) - bks) / bks, 8) if bks and custo else None


def comparar(referencias):
    campos_mh = ("Inst", "MH", "BIni", "Best", "Gap", "Max", "AvgV", "StdV", "AvgT", "Rodadas", "Viáveis")
    campos = ("Versao", *campos_mh, "TipoReferencia", "BKS", "OrigemBKS", "LimiteInferior",
              "StatusSciPy", "GapComprovacaoPct", "GapBestBKS_pct", "AvgGapBKS_pct")
    linhas = []
    for versao, pasta in fontes:
        caminho = pasta / "resumo_multif.csv"
        if not caminho.is_file():
            print(f"{versao}: resumo ainda ausente em {pasta}.")
            continue
        _, resumo = ler_csv(caminho)
        quantidade = 0
        for linha in resumo:
            nome = linha["Inst"]
            if nome not in referencias or linha["Rodadas"] != "10" or linha["Viáveis"] != "10":
                continue
            referencia = referencias[nome]
            bks = referencia["MelhorCustoConhecido"]
            tipo = "Ótimo comprovado" if referencia["Otimo"] else ("BKS" if bks is not None else "")
            linhas.append({
                "Versao": versao, **{campo: linha[campo] for campo in campos_mh},
                "TipoReferencia": tipo, "BKS": bks, "OrigemBKS": referencia["OrigemMelhorCusto"],
                "LimiteInferior": referencia["LimiteInferior"], "StatusSciPy": referencia["Status"],
                "GapComprovacaoPct": referencia["GapComprovacaoPct"],
                "GapBestBKS_pct": gap_bks(linha["Best"], bks),
                "AvgGapBKS_pct": gap_bks(linha["AvgV"], bks),
            })
            quantidade += 1
        print(f"{versao}: {quantidade} pares instância/método com dez rodadas viáveis.")
    return campos, linhas


campos_scipy, referencias = consolidar_scipy()
campos_comparacao, comparacao = comparar(referencias)
gravar_csv(saida / "custos_scipy.csv", campos_scipy, referencias.values())
gravar_csv(saida / "comparativo_mh_scipy.csv", campos_comparacao, comparacao)
print(f"Referências das {len(referencias)} instâncias: {saida / 'custos_scipy.csv'}")
print(f"Comparativo por método e versão: {saida / 'comparativo_mh_scipy.csv'}")
PYTHON
