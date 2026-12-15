#!/usr/bin/env bash
set -euo pipefail

pasta_mh=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
projeto="$pasta_mh/Test_Instance_MultiF"
resultados="$projeto/resultados_scipy"
lote=${LOTE_SCIPY:-referencia_20x}
python_bin=${PYTHON_BIN:-python3}
processos=${PROCESSOS:-4}

if [[ $# -ne 0 ]]; then
    printf '%s\n' "Uso: [PYTHON_BIN=python3] [PROCESSOS=4] [LOTE_SCIPY=referencia_20x] bash $0" >&2
    exit 2
fi
if [[ ! "$processos" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' "PROCESSOS precisa ser um inteiro positivo." >&2
    exit 2
fi
if [[ ! "$lote" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]; then
    printf '%s\n' "LOTE_SCIPY precisa ser um nome de pasta com letras, números, hífen ou sublinhado." >&2
    exit 2
fi

saida="$resultados/$lote"
mkdir -p -- "$saida"
exec 9>"$saida/.referencia.lock"
if ! flock -n 9; then
    printf 'Já existe uma execução escrevendo em %s.\n' "$saida" >&2
    exit 1
fi

tamanhos=(1000 900 800 700 600 500 400 300 250 200 150 100)
pendentes=()
for tamanho in "${tamanhos[@]}"; do
    if [[ ! -s "$saida/I_$tamanho.csv" ]]; then
        pendentes+=("$tamanho")
    fi
done

if (( ${#pendentes[@]} )); then
    printf '%s instância(s) pendente(s) | até %s processos | 20 s por facilidade\n' "${#pendentes[@]}" "$processos"
    printf '%s\n' "${pendentes[@]}" |
        xargs -P "$processos" -I '{}' bash -c '
            j=$1
            exec "$2" -u "$3/resolver_otimos_scipy.py" \
                --instancias "$j" --tempo "$((20 * j))" --saida "$4/I_$j.csv"
        ' _ '{}' "$python_bin" "$projeto" "$saida"
else
    printf '%s\n' "Todas as instâncias já têm CSV."
fi

arquivos=()
for (( i=${#tamanhos[@]}-1; i>=0; i-- )); do
    arquivos+=("$saida/I_${tamanhos[i]}.csv")
done

consolidado="$saida/I100_and_I1000.csv"
if [[ "$lote" == referencia_20x ]]; then
    consolidado="$resultados/I100_and_I1000.csv"
fi
parcial="$consolidado.part"
awk 'FNR == 1 && NR != 1 {next} {print}' "${arquivos[@]}" > "$parcial"
mv -f -- "$parcial" "$consolidado"
printf 'CSV consolidado: %s\n' "$consolidado"
