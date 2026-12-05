"""Grava (ou importa) a sequência DTMF real, confere clipagem e reamostra para 8000 Hz.

Exemplos:
  python scripts/gravar.py                       # grava 10 s pelo microfone padrão
  python scripts/gravar.py --duracao 12
  python scripts/gravar.py --entrada minha_gravacao.wav   # importa um WAV gravado no Audacity/celular

Saídas: dados/real_original.wav (taxa nativa) e dados/real_8k.wav (8000 Hz, mono, PCM 16 bits).
"""
import argparse
import time
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

FS_ALVO = 8000
DESCARTE_INI = 0.5
RAIZ = Path(__file__).resolve().parent.parent


def ler_wav(caminho):
    fs, y = wavfile.read(caminho)
    if np.issubdtype(y.dtype, np.integer):
        y = y / float(np.iinfo(y.dtype).max)
    y = np.asarray(y, dtype=float)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return fs, y


def salvar_wav(caminho, x, fs):
    wavfile.write(caminho, fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def gravar(duracao, fs):
    import sounddevice as sd

    if fs is None:
        fs = int(sd.query_devices(kind="input")["default_samplerate"])
    print(f"Microfone: {sd.query_devices(kind='input')['name']} @ {fs} Hz")
    print("Roteiro: fique 1 s em silêncio, digite 1 5 9 * 0 6 # (~0,4 s por tecla, ~0,2 s de pausa), "
          "e espere o fim da gravação.")
    for i in (3, 2, 1):
        print(f"  começando em {i}...")
        time.sleep(1)
    # O microfone gera um estalo ao ligar; os primeiros DESCARTE_INI s são gravados e jogados fora,
    # senão o estalo cai no silêncio inicial e infla o limiar de energia.
    n_desc = int(DESCARTE_INI * fs)
    y = sd.rec(int(duracao * fs) + n_desc, samplerate=fs, channels=1, dtype="float32")
    time.sleep(DESCARTE_INI)
    print(f"GRAVANDO ({duracao} s) — silêncio por 1 s antes da primeira tecla!")
    sd.wait()
    print("Fim da gravação.")
    return fs, y[n_desc:, 0].astype(float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", help="WAV já gravado (pula a gravação)")
    ap.add_argument("--duracao", type=float, default=10.0, help="duração da gravação em segundos")
    ap.add_argument("--taxa", type=int, default=None, help="taxa de gravação (padrão: a do microfone)")
    ap.add_argument("--saida", default=str(RAIZ / "dados"), help="pasta de saída")
    ap.add_argument("--cortar-inicio", type=float, default=0.0,
                    help="segundos a remover do início de um WAV importado (ex.: estalo do microfone)")
    args = ap.parse_args()

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    fs, y = ler_wav(args.entrada) if args.entrada else gravar(args.duracao, args.taxa)
    if args.cortar_inicio > 0:
        y = y[int(args.cortar_inicio * fs):]
        print(f"Removidos os primeiros {args.cortar_inicio} s.")

    pico = np.abs(y).max()
    frac_clip = np.mean(np.abs(y) >= 0.999)
    print(f"Duração: {len(y) / fs:.2f} s | pico = {pico:.3f} ({20 * np.log10(pico + 1e-12):.1f} dBFS) | "
          f"clipadas = {100 * frac_clip:.3f}%")
    if frac_clip > 0:
        print("ATENÇÃO: a gravação CLIPOU. Afaste o celular ou baixe o volume e refaça a tomada.")
    elif pico < 0.05:
        print("Aviso: sinal muito baixo; aproxime o celular ou aumente o volume.")

    q = int(0.02 * fs)
    E = np.sum(y[: len(y) // q * q].reshape(-1, q) ** 2, axis=1)
    if E[: int(0.5 * fs) // q].max() > 0.1 * E.max():
        print("Aviso: o primeiro 0,5 s não parece silencioso; o limiar de energia depende dele.")

    salvar_wav(saida / "real_original.wav", y, fs)
    g = gcd(fs, FS_ALVO)
    x8 = resample_poly(y, FS_ALVO // g, fs // g) if fs != FS_ALVO else y
    salvar_wav(saida / "real_8k.wav", x8, FS_ALVO)
    print(f"Salvo: {saida / 'real_original.wav'} ({fs} Hz) e {saida / 'real_8k.wav'} ({FS_ALVO} Hz, fator {FS_ALVO // g}/{fs // g})")
    print("Próximo passo: python scripts/rotular.py")


if __name__ == "__main__":
    main()
