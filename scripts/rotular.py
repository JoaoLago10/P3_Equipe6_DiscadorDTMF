"""Propõe o gabarito dados/rotulos.csv para a gravação real (a 8000 Hz).

A proposta usa a mesma segmentação por energia do notebook e atribui as teclas da sequência conhecida.
Ela PRECISA ser conferida à mão (figura gerada + Audacity em "amostras"); senão a avaliação fica circular.

Uso:
  python scripts/rotular.py                     # lê dados/real_8k.wav
  python scripts/rotular.py --forcar            # sobrescreve um rotulos.csv existente
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

FS, QUADRO, FATOR, DUR_SIL, DUR_MIN = 8000, 160, 4, 0.5, 0.1
RAIZ = Path(__file__).resolve().parent.parent


def segmentar(x):
    n_q = len(x) // QUADRO
    E = np.sum(x[: n_q * QUADRO].reshape(n_q, QUADRO) ** 2, axis=1)
    limiar = max(FATOR * E[: int(DUR_SIL * FS / QUADRO)].mean(), 1e-6 * E.max())
    ativo = E > limiar
    cortes, i = [], 0
    while i < len(ativo):
        if ativo[i]:
            j = i
            while j < len(ativo) and ativo[j]:
                j += 1
            if (j - i) * QUADRO >= DUR_MIN * FS:
                cortes.append((i * QUADRO, j * QUADRO))
            i = j
        else:
            i += 1
    return cortes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default=str(RAIZ / "dados" / "real_8k.wav"))
    ap.add_argument("--saida", default=str(RAIZ / "dados" / "rotulos.csv"))
    ap.add_argument("--sequencia", default="159*06#")
    ap.add_argument("--forcar", action="store_true")
    args = ap.parse_args()

    fs, y = wavfile.read(args.entrada)
    assert fs == FS, f"esperado {FS} Hz; rode scripts/gravar.py antes"
    x = y / 32767.0 if y.dtype == np.int16 else y.astype(float)

    cortes = segmentar(x)
    print(f"{len(cortes)} trechos encontrados (esperados {len(args.sequencia)}):")
    teclas = list(args.sequencia) if len(cortes) == len(args.sequencia) else ["?"] * len(cortes)
    if "?" in teclas:
        print("Número de trechos diferente da sequência: as teclas ficaram como '?' — ajuste à mão.")
    linhas = ["tecla,inicio,fim"] + [f"{t},{a},{b}" for t, (a, b) in zip(teclas, cortes)]
    for l, (a, b) in zip(linhas[1:], cortes):
        print(f"  {l:>20}   ({a / FS:.3f}–{b / FS:.3f} s, {(b - a) / FS * 1000:.0f} ms)")

    saida = Path(args.saida)
    if saida.exists() and not args.forcar:
        proposta = saida.with_name("rotulos_proposta.csv")
        print(f"{saida} já existe; proposta salva em {proposta} (use --forcar para sobrescrever).")
        saida = proposta
    saida.write_text("\n".join(linhas) + "\n")
    print(f"Salvo: {saida}")

    t = np.arange(len(x)) / FS
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, x, lw=0.4)
    for tecla, (a, b) in zip(teclas, cortes):
        ax.axvspan(a / FS, b / FS, color="C2", alpha=0.2)
        ax.text((a + b) / 2 / FS, np.abs(x).max() * 1.05, tecla, ha="center", weight="bold")
    ax.set(xlabel="tempo (s)", title="Proposta de rotulos.csv — confira início/fim de cada tom")
    fig.tight_layout()
    fig.savefig(RAIZ / "figuras" / "rotulos_conferencia.png", dpi=150)
    print("Figura: figuras/rotulos_conferencia.png. Confira no Audacity (formato de seleção em 'amostras').")
    plt.show()


if __name__ == "__main__":
    main()
