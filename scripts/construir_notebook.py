"""Gera o notebook P3_Equipe6_DiscadorDTMF.ipynb a partir das células abaixo.

Uso:  python scripts/construir_notebook.py
Depois execute com:  jupyter nbconvert --to notebook --execute --inplace P3_Equipe6_DiscadorDTMF.ipynb
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "P3_Equipe6_DiscadorDTMF.ipynb"

celulas = []


def md(texto):
    celulas.append(new_markdown_cell(texto.strip("\n")))


def code(texto):
    celulas.append(new_code_cell(texto.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# P3 — Equipe 6 — Discador de Tons Telefônicos (DTMF)

**Projeto:** decodificação de teclas DTMF pelo par de frequências de cada tom, usando **FFT/espectro**.

**Equipe 6 — integrantes**

| Nome completo | Matrícula |
|---|---|
| João Guilherme Miranda Lago | 20260001320 |
| Luis Eduardo Baima do Lago Melonio Junior | 20260001366 |
| Luis Guilherme Freitas de Almeida Silva | 20250071616 |
| Wanderson Campos Soares | 20260001221 |
| Yasmin Serejo Lima | 20250071376 |

**Objetivo.** Recuperar a sequência `159*06#` digitada num teclado de 12 teclas, a partir de (i) um sinal
**sintético** de resposta conhecida e (ii) uma **gravação real** feita pela equipe, comparando os dois com a
mesma métrica.

**Métrica do projeto.** Acerto = $C/(C+S+D+I)$, com $C$ acertos, $S$ substituições, $D$ omissões e $I$
inserções. Nas teclas corretas, medimos também o desvio médio dos centros dos bins em relação às frequências
nominais da tabela DTMF.
**Metas:** 12/12 nas teclas isoladas, 7/7 na sequência sintética, $\geq$ 6/7 na gravação e desvio médio < 5 Hz
no sintético.

> O notebook é executável do início ao fim (*Ambiente de execução → Executar tudo*). Os sinais sintéticos
> são gerados aqui; o sinal real é baixado por link do repositório da equipe (seção 9). A semente aleatória é fixa.

**Resultados obtidos**

| Sinal | Decodificado | Acerto | Meta | Erro médio |
|---|---|---|---|---|
| 12 teclas isoladas (sintético) | `123456789*0#` | 12/12 | 12/12 | 1,54 Hz |
| Sequência `159*06#` (sintético) | `159*06#` | 7/7 | 7/7 | 1,77 Hz |
| Sequência `159*06#` (gravação real) | `159*06#?` | 7/8 (87,5 %) | ≥ 6/7 (85,7 %) | 1,77 Hz |

Repositório: <https://github.com/JoaoLago10/P3_Equipe6_DiscadorDTMF>
""")

md(r"""
## Sumário

1. Configuração (bibliotecas, semente, parâmetros do briefing)
2. Teoria (DTMF, DFT/FFT, resolução, janela de Hann, segmentação)
3. Cálculo à mão ($\Delta f$, bins das 7 frequências, conferidos com `assert`)
4. Sinal sintético de controle (`gerar_dtmf`)
5. FFT nas duas faixas (`espectro`, `decodificar_tom`) e validação nas 12 teclas isoladas
6. Segmentação pela energia (`segmentar`)
7. Métricas (`avaliar`)
8. Sequência sintética: pipeline completo
9. Sinal real: obtenção, reamostragem, decodificação e comparação com o sintético
10. Comparação antes × depois (janela retangular × Hann; limpo × ruidoso; sintético × real)
11. Limitações
12. Conclusão e referências
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Configuração
""")

code(r"""
import os
import urllib.request
from math import gcd
from struct import error as ErroEstruturaWav

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import resample_poly
from IPython.display import Audio, display

# Semente fixa: o único passo aleatório é o ruído branco da seção 10.
SEMENTE = 42

os.makedirs("dados", exist_ok=True)
os.makedirs("figuras", exist_ok=True)

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
pd.set_option("display.precision", 2)
""")

code(r"""
# ---------------- Parâmetros do briefing ----------------
FS = 8000            # taxa de amostragem de trabalho (Hz), mono
N_FFT = 1024         # pontos da FFT (128 ms para preencher com amostras)
DF = FS / N_FFT      # espaçamento da grade de frequências (Hz por bin)

LINHAS = [697, 770, 852, 941]        # grupo baixo (Hz)
COLUNAS = [1209, 1336, 1477]         # grupo alto (Hz)
TECLADO = [["1", "2", "3"],
           ["4", "5", "6"],
           ["7", "8", "9"],
           ["*", "0", "#"]]

FAIXA_LINHA = (650, 1000)    # busca do pico da linha (exclui DC)
FAIXA_COLUNA = (1150, 1550)  # busca do pico da coluna (ver nota abaixo sobre 2 x 697 Hz)
TOL_HZ = 20                  # distância máxima do pico à frequência da tabela

QUADRO = 160          # quadro de energia: 20 ms
FATOR_LIMIAR = 4      # quadro é "tom" se energia > 4 x energia do silêncio inicial
DUR_SILENCIO = 0.5    # silêncio inicial usado para medir o ruído (s)
DUR_MIN = 0.1         # trechos mais curtos que isso são descartados (s)
PISO_REL = 1e-6       # piso do limiar relativo ao quadro mais forte (necessário quando o silêncio é exatamente zero)

SEQUENCIA = "159*06#"

# Tabelas auxiliares: tecla -> (f_linha, f_coluna) e (f_linha, f_coluna) -> tecla
FREQ_TECLA = {TECLADO[i][j]: (LINHAS[i], COLUNAS[j]) for i in range(4) for j in range(3)}
TECLA_DO_PAR = {v: k for k, v in FREQ_TECLA.items()}

pd.DataFrame(TECLADO, index=[f"{f} Hz" for f in LINHAS], columns=[f"{f} Hz" for f in COLUNAS])
""")

md(r"""
**Nota sobre as faixas.** Elas abrangem as frequências nominais e a margem de ±20 Hz. Os segundos
harmônicos $2\cdot697=1394$ Hz e $2\cdot770=1540$ Hz caem na faixa alta. A decisão funciona quando a
componente DTMF de coluna domina esses harmônicos. Os 8 kHz deixam todas as frequências DTMF abaixo de
Nyquist (4 kHz), e a tolerância de 20 Hz supera o desvio ideal de arredondamento sem sobrepor as regiões
de aceitação das frequências vizinhas, que distam pelo menos 73 Hz.
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Teoria

**DTMF.** Cada tecla soma duas senoides: uma do grupo baixo (linha) e uma do grupo alto (coluna):
$$x[n] = A\sin\!\left(2\pi \tfrac{f_1}{f_s} n\right) + A\sin\!\left(2\pi \tfrac{f_2}{f_s} n\right).$$
Aqui $x[n]$ é a amostra no índice $n$, $A$ é a amplitude de cada senoide sintética, $f_1$ e $f_2$
são as frequências de linha e coluna em Hz e $f_s$ é a taxa de amostragem em Hz.

**DFT/FFT.** Se $L$ amostras são observadas, a FFT calcula
$$X[k] = \sum_{n=0}^{L-1} w[n],x[n],e^{-j2\pi kn/N_{FFT}}.$$
$X[k]$ é o coeficiente complexo do bin de índice $k$, $w[n]$ é a janela, $j$ é a unidade imaginária e
$N_{FFT}$ é o tamanho da transformada. O centro do bin é $f_k=kf_s/N_{FFT}$. A FFT calcula a DFT em
$O(N_{FFT}\log N_{FFT})$. O espaçamento da grade é $\Delta f=f_s/N_{FFT}$. A capacidade de distinguir
duas componentes depende da duração observada e da janela. Quando $L<N_{FFT}$, completar com zeros
adensa a grade em relação à FFT de $L$ pontos, sem acrescentar informação às $L$ amostras observadas.
Para uma frequência $f$, arredondar $fN_{FFT}/f_s$ ao bin mais próximo gera desvio de até $\Delta f/2$.
Esse limite vale para a quantização ideal. O maior pico observado pode cair em outro bin sob ruído ou
interferência.

**Janela de Hann.** A janela retangular tem primeiro lóbulo lateral de cerca de −13 dB. A janela de Hann
$w[n]=0{,}5-0{,}5\cos(2\pi n/(L-1))$, para $0\le n<L$, reduz esse lóbulo para cerca de −31 dB, com queda
de 18 dB/oitava, ao custo de um lóbulo principal cerca de duas vezes mais largo. Com o bloco completo de
1024 amostras, os primeiros nulos de Hann delimitam cerca de 31 Hz, uma largura compatível com a
separação mínima de 73 Hz entre as frequências nominais.

**Decisão.** O maior pico em 650–1000 Hz é o candidato a linha e o maior em 1150–1550 Hz é o candidato
a coluna. O par vira tecla se cada pico estiver a no máximo 20 Hz da frequência nominal mais próxima.

**Segmentação.** Medimos a energia em quadros de 20 ms para separar os tons longos e as pausas da
coleta. Cinco quadros ativos consecutivos são exigidos para reduzir a aceitação de eventos curtos.
A fórmula do limiar está na seção 6.
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Cálculo à mão (caso pequeno)

Com $f_s = 8000$ Hz e $N_{FFT} = 1024$: $\Delta f = 8000/1024 = 7{,}8125$ Hz. O bloco dura $1024/8000 = 0{,}128$ s
e cabe no centro de um tom de 0,4 s (3200 amostras). Para cada frequência nominal $f$: $k_* = fN_{FFT}/f_s$, bin = inteiro mais
próximo, centro = bin·Δf. A célula abaixo refaz a tabela feita à mão e confere com `assert`.
""")

code(r"""
tab_mao = []
for f in LINHAS + COLUNAS:
    k = f * N_FFT / FS            # posição "contínua" do pico
    b = int(round(k))             # bin mais próximo
    centro = b * DF               # frequência lida
    tab_mao.append({"freq (Hz)": f, "k* = f N_FFT / fs": round(k, 2), "bin": b,
                    "centro (Hz)": round(centro, 1), "desvio (Hz)": round(abs(centro - f), 1)})
tab_mao = pd.DataFrame(tab_mao)
display(tab_mao)

# Conferência com a tabela feita à mão no briefing
assert DF == 7.8125
assert list(tab_mao["bin"]) == [89, 99, 109, 120, 155, 171, 189]
assert list(tab_mao["desvio (Hz)"]) == [1.7, 3.4, 0.4, 3.5, 1.9, 0.1, 0.4]

viz = min(np.diff(LINHAS).min(), np.diff(COLUNAS).min())
print(f"Δf = {DF} Hz | bloco = {N_FFT / FS * 1000:.0f} ms | pior erro de centro = {tab_mao['desvio (Hz)'].max()} Hz")
print(f"Tecla 5 -> bins {round(770 * N_FFT / FS)} e {round(1336 * N_FFT / FS)}; "
      f"vizinha mais próxima a {viz} Hz, então ±{TOL_HZ} Hz não troca a tecla.")
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Sinal sintético de controle

`gerar_dtmf` usa durações controladas: 0,5 s de silêncio inicial, tons de 0,4 s (3200 amostras) e pausas
de 0,2 s (1600 amostras). Na gravação, as durações dos tons e das pausas variam. No tom, $x[n] = 0{,}5\sin(2\pi f_1 n/8000) + 0{,}5\sin(2\pi f_2 n/8000)$;
no silêncio, $x[n]=0$. Devolve o áudio e o gabarito no formato do `rotulos.csv` (`tecla, inicio, fim`, em
amostras; `fim` é exclusivo).
""")

code(r"""
def gerar_dtmf(teclas, fs=FS, dur_tom=0.4, dur_pausa=0.2, silencio_ini=0.5, silencio_fim=0.5, amp=0.5):
    # Gera a sequência DTMF e o gabarito (DataFrame tecla/inicio/fim).
    n_tom, n_pausa = int(round(dur_tom * fs)), int(round(dur_pausa * fs))
    partes = [np.zeros(int(round(silencio_ini * fs)))]
    pos = len(partes[0])
    rotulos = []
    for i, t in enumerate(teclas):
        f1, f2 = FREQ_TECLA[t]
        n = np.arange(pos, pos + n_tom)                       # índice global de amostra
        partes.append(amp * np.sin(2 * np.pi * f1 * n / fs) + amp * np.sin(2 * np.pi * f2 * n / fs))
        rotulos.append((t, pos, pos + n_tom))
        pos += n_tom
        if i < len(teclas) - 1:                               # pausa entre tons
            partes.append(np.zeros(n_pausa))
            pos += n_pausa
    partes.append(np.zeros(int(round(silencio_fim * fs))))
    return np.concatenate(partes), pd.DataFrame(rotulos, columns=["tecla", "inicio", "fim"])


def salvar_wav(caminho, x, fs=FS):
    # WAV PCM 16 bits, sem compressão.
    wavfile.write(caminho, fs, (np.clip(x, -1, 1) * 32767).astype(np.int16))


# (a) as 12 teclas isoladas, para conferir a FFT num trecho já conhecido
x_iso, gab_iso = gerar_dtmf("123456789*0#")
# (b) a sequência do experimento
x_seq, gab_seq = gerar_dtmf(SEQUENCIA)

salvar_wav("dados/sintetico_isoladas.wav", x_iso); gab_iso.to_csv("dados/sintetico_isoladas.csv", index=False)
salvar_wav("dados/sintetico_sequencia.wav", x_seq); gab_seq.to_csv("dados/sintetico_sequencia.csv", index=False)

print(f"Isoladas: {len(x_iso)} amostras ({len(x_iso) / FS:.2f} s) | Sequência: {len(x_seq)} amostras ({len(x_seq) / FS:.2f} s)")
display(gab_seq)
display(Audio(x_seq, rate=FS))
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. FFT nas duas faixas

`espectro` usa até 1024 amostras do **centro** do trecho, aplica a janela e calcula a FFT real de 1024
pontos. O recorte central evita as transições dos tons longos. Para trechos menores que 128 ms, a FFT
completa o bloco janelado com zeros. `decodificar_tom` procura o maior pico em cada faixa e transforma o par em tecla
se ambos estiverem a no máximo 20 Hz da tabela (caso contrário devolve `?`).
""")

code(r"""
def espectro(seg, fs=FS, n_fft=N_FFT, janela="hann"):
    # Magnitude da FFT das n_fft amostras centrais do trecho (zero-padding se o trecho for menor).
    seg = np.asarray(seg, dtype=float)
    L = min(len(seg), n_fft)
    c = len(seg) // 2
    bloco = seg[c - L // 2: c - L // 2 + L]
    w = np.hanning(L) if janela == "hann" else np.ones(L)
    X = np.abs(np.fft.rfft(bloco * w, n=n_fft))
    f = np.arange(len(X)) * fs / n_fft
    return f, X


def pico_na_faixa(f, X, faixa):
    # Bin e frequência (centro do bin) do maior pico dentro da faixa.
    idx = np.flatnonzero((f >= faixa[0]) & (f <= faixa[1]))
    k = idx[np.argmax(X[idx])]
    return int(k), float(f[k])


def decodificar_tom(seg, janela="hann"):
    f, X = espectro(seg, janela=janela)
    k_lin, f_lin = pico_na_faixa(f, X, FAIXA_LINHA)
    k_col, f_col = pico_na_faixa(f, X, FAIXA_COLUNA)
    ref_lin = min(LINHAS, key=lambda r: abs(r - f_lin))     # frequência da tabela mais próxima
    ref_col = min(COLUNAS, key=lambda r: abs(r - f_col))
    valido = abs(f_lin - ref_lin) <= TOL_HZ and abs(f_col - ref_col) <= TOL_HZ
    return {"tecla": TECLA_DO_PAR[(ref_lin, ref_col)] if valido else "?",
            "bin_linha": k_lin, "f_linha": f_lin, "bin_coluna": k_col, "f_coluna": f_col}


def decodificar_cortes(x, cortes, janela="hann"):
    # Decodifica cada trecho [inicio, fim) de um DataFrame de cortes.
    linhas = []
    for _, c in cortes.iterrows():
        r = decodificar_tom(x[int(c["inicio"]):int(c["fim"])], janela=janela)
        linhas.append({"inicio": int(c["inicio"]), "fim": int(c["fim"]), **r})
    return pd.DataFrame(linhas, columns=["inicio", "fim", "tecla", "bin_linha", "f_linha", "bin_coluna", "f_coluna"])
""")

md(r"""
### 5.1 Teclas isoladas: o bin observado fecha com a tabela?

Aqui os cortes vêm do gabarito (sem segmentação), para testar só a FFT.
""")

code(r"""
dec_iso = decodificar_cortes(x_iso, gab_iso)
conf = dec_iso.assign(gabarito=gab_iso["tecla"].values)
conf["bins esperados"] = [f"{round(FREQ_TECLA[t][0] * N_FFT / FS)}/{round(FREQ_TECLA[t][1] * N_FFT / FS)}" for t in conf["gabarito"]]
conf["bins observados"] = conf["bin_linha"].astype(str) + "/" + conf["bin_coluna"].astype(str)
conf["desvio médio (Hz)"] = [np.mean([abs(r.f_linha - FREQ_TECLA[r.gabarito][0]), abs(r.f_coluna - FREQ_TECLA[r.gabarito][1])])
                           for r in conf.itertuples()]
conf["ok"] = conf["tecla"] == conf["gabarito"]
display(conf[["gabarito", "tecla", "bins esperados", "bins observados", "f_linha", "f_coluna", "desvio médio (Hz)", "ok"]])
assert (conf["bins esperados"] == conf["bins observados"]).all(), "bin observado diferente do cálculo à mão"
print(f"Teclas isoladas: {conf['ok'].sum()}/12 corretas; desvio médio = {conf['desvio médio (Hz)'].mean():.2f} Hz")
""")

code(r"""
# Figura: FFT da tecla 5 com os bins 99 e 171 marcados
t5 = gab_iso[gab_iso["tecla"] == "5"].iloc[0]
f, X = espectro(x_iso[t5["inicio"]:t5["fim"]])
XdB = 20 * np.log10(X / X.max() + 1e-12)

fig, ax = plt.subplots(figsize=(10, 4))
ax.axvspan(*FAIXA_LINHA, color="C0", alpha=0.08, label="faixa da linha (650–1000 Hz)")
ax.axvspan(*FAIXA_COLUNA, color="C1", alpha=0.08, label="faixa da coluna (1150–1550 Hz)")
ax.plot(f, XdB, color="k", lw=1)
for k, cor in [(99, "C0"), (171, "C1")]:
    ax.axvline(k * DF, color=cor, ls="--", lw=1)
    ax.annotate(f"bin {k}\n{k * DF:.1f} Hz", (k * DF, 0), xytext=(8, -25), textcoords="offset points", color=cor)
ax.set(xlim=(0, 2000), ylim=(-100, 8), xlabel="Frequência (Hz)", ylabel="Magnitude (dB, normalizada)",
       title="FFT da tecla 5 (770 + 1336 Hz), N = 1024, janela de Hann")
ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig("figuras/fft_tecla5.png", dpi=150); plt.show()
""")

code(r"""
# Figura: espectros das 12 teclas isoladas
fig, axs = plt.subplots(4, 3, figsize=(12, 9), sharex=True, sharey=True)
for ax, r in zip(axs.ravel(), dec_iso.itertuples()):
    f, X = espectro(x_iso[r.inicio:r.fim])
    ax.plot(f, 20 * np.log10(X / X.max() + 1e-12), lw=0.8, color="k")
    for fr in FREQ_TECLA[r.tecla]:
        ax.axvline(fr, color="C3", ls=":", lw=1)
    ax.set_title(f"tecla {r.tecla}: bins {r.bin_linha}/{r.bin_coluna}", fontsize=9)
    ax.set_xlim(500, 1700); ax.set_ylim(-90, 5)
for ax in axs[-1]: ax.set_xlabel("Hz")
for ax in axs[:, 0]: ax.set_ylabel("dB")
fig.suptitle("Espectro das 12 teclas (linhas pontilhadas: frequências da tabela)")
fig.tight_layout(); fig.savefig("figuras/espectro_12_teclas.png", dpi=150); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Segmentação pela energia

Para cada quadro de índice $m$, calculamos $E_m=\sum_{n=0}^{q-1} x[mq+n]^2$, com $q=160$ amostras
(20 ms) e $n$ o índice dentro do quadro. Seja $\bar E_{sil}$ a média de $E_m$ nos 25 quadros dos
primeiros 0,5 s. O limiar é $T=\max(4\bar E_{sil},10^{-6}\max_m E_m)$. O fator quatro exige cerca de 6 dB
acima da energia média de fundo. Quadros com $E_m>T$ são ativos e cada sequência de pelo menos cinco
quadros ativos (100 ms) forma um trecho.

No silêncio exatamente nulo, $E_m=0$ fica inativo pela comparação estrita, mesmo se $T=0$. O piso relativo
de $10^{-6}$ (−60 dB em relação ao quadro mais forte) evita que qualquer energia positiva residual
ative um quadro quando a estimativa do fundo é zero. No WAV real, $4\bar E_{sil}$ domina o piso.
""")

code(r"""
def energia_quadros(x, q=QUADRO):
    n_q = len(x) // q
    return np.sum(np.asarray(x[:n_q * q], dtype=float).reshape(n_q, q) ** 2, axis=1)


def segmentar(x, fs=FS, q=QUADRO, fator=FATOR_LIMIAR, dur_sil=DUR_SILENCIO, dur_min=DUR_MIN):
    # Devolve (cortes, energia por quadro, limiar). Cortes em amostras, fim exclusivo.
    E = energia_quadros(x, q)
    E_sil = E[:int(dur_sil * fs / q)].mean()
    limiar = max(fator * E_sil, PISO_REL * E.max())
    ativo = E > limiar
    cortes, i = [], 0
    while i < len(ativo):
        if ativo[i]:
            j = i
            while j < len(ativo) and ativo[j]:
                j += 1
            if (j - i) * q >= dur_min * fs:          # descarta trechos curtos (cliques, ruído)
                cortes.append((i * q, j * q))
            i = j
        else:
            i += 1
    return pd.DataFrame(cortes, columns=["inicio", "fim"]), E, limiar


def decodificar_audio(x, janela="hann"):
    # Pipeline completo: segmentação -> FFT -> string de teclas.
    cortes, E, limiar = segmentar(x)
    det = decodificar_cortes(x, cortes, janela=janela)
    return det, E, limiar
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Métricas

O pareamento é um a um, em ordem temporal, e exige sobreposição de duração positiva. Entre os
alinhamentos possíveis, escolhemos o que dá mais acertos, depois menos erros e, por fim, maior soma
das durações sobrepostas.

* **Contagens.** $C$ é o número de pares corretos, $S$ o de pares com tecla diferente (substituições),
  $D$ o de rótulos sem par (omissões) e $I$ o de detecções sem par (inserções).
* **Acerto adotado no projeto.** $C/(C+S+D+I)$ é a proporção de ocorrências corretas entre as ocorrências
  contabilizadas pelo pareamento. Um ensaio sem rótulos nem detecções tem acerto indefinido (`NaN`).
* **Desvio em Hz.** Média de $|f_{bin}-f_{nom}|$ sobre as duas componentes de cada par correto,
  em que $f_{bin}$ é o centro do bin selecionado e $f_{nom}$ é a frequência nominal da tabela DTMF.
  Sem pares corretos, o desvio é indefinido (`NaN`).
""")

code(r"""
def avaliar(det, gab):
    det = list(det.sort_values(["inicio", "fim"], kind="stable").itertuples(index=False))
    gab = list(gab.sort_values(["inicio", "fim"], kind="stable").itertuples(index=False))
    n, m = len(gab), len(det)

    # Cada posição (i, j) guarda o melhor alinhamento dos prefixos de tamanhos i e j.
    # Comparação lexicográfica: mais acertos, menos erros, mais amostras sobrepostas.
    pontos = [[(0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    passos = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        pontos[i][0], passos[i][0] = (0, -i, 0), "D"
    for j in range(1, m + 1):
        pontos[0][j], passos[0][j] = (0, -j, 0), "I"

    for i, g in enumerate(gab, start=1):
        for j, d in enumerate(det, start=1):
            candidatos = []
            sobreposicao = min(g.fim, d.fim) - max(g.inicio, d.inicio)
            if sobreposicao > 0:
                c, neg_erros, dur = pontos[i - 1][j - 1]
                igual = g.tecla == d.tecla
                candidatos.append(((c + igual, neg_erros - (not igual), dur + sobreposicao),
                                   "C" if igual else "S"))
            c, neg_erros, dur = pontos[i - 1][j]
            candidatos.append(((c, neg_erros - 1, dur), "D"))
            c, neg_erros, dur = pontos[i][j - 1]
            candidatos.append(((c, neg_erros - 1, dur), "I"))
            # Empate exato: max mantém o primeiro candidato (par, omissão, inserção).
            pontos[i][j], passos[i][j] = max(candidatos, key=lambda candidato: candidato[0])

    # Recupera a classificação de cada ocorrência percorrendo o alinhamento de trás para frente.
    contagens = dict.fromkeys("CSDI", 0)
    detalhes, desvios = [], []
    i, j = n, m
    while i or j:
        evento = passos[i][j]
        contagens[evento] += 1
        g = gab[i - 1] if evento != "I" else None
        d = det[j - 1] if evento != "D" else None
        erro = np.nan
        if evento == "C":
            f1, f2 = FREQ_TECLA[g.tecla]
            erro = (abs(d.f_linha - f1) + abs(d.f_coluna - f2)) / 2
            desvios.append(erro)
        detalhes.append({"gabarito": g.tecla if g is not None else "-",
                         "decodificada": d.tecla if d is not None else "-",
                         "evento": evento, "ok": evento == "C", "erro (Hz)": erro})
        i -= g is not None
        j -= d is not None

    total = sum(contagens.values())
    return {**contagens, "corretas": contagens["C"], "total": total,
            "acerto": contagens["C"] / total if total else np.nan,
            "erro_hz": float(np.mean(desvios)) if desvios else np.nan,
            "string": "".join(d.tecla for d in det),
            "detalhes": pd.DataFrame(detalhes[::-1], columns=[
                "gabarito", "decodificada", "evento", "ok", "erro (Hz)"])}

res_iso = avaliar(dec_iso, gab_iso)
print(f"Teclas isoladas : {res_iso['corretas']}/{res_iso['total']}  desvio médio = {res_iso['erro_hz']:.2f} Hz")
""")

code(r"""
# Rótulos e detecções artificiais: cada tupla é (tecla, início, fim), em amostras.
def testar_avaliar():
    um = ("1", 0, 100)
    dois = ("2", 200, 300)
    extra = ("?", 400, 500)
    casos = [
        ("perfeita", [um, dois], [um, dois], (2, 0, 0, 0)),
        ("substituição", [um, dois], [um, ("3", 200, 300)], (1, 1, 0, 0)),
        ("omissão", [um, dois], [um], (1, 0, 1, 0)),
        ("inserção", [um], [um, extra], (1, 0, 0, 1)),
        ("inserção e omissão", [um, dois], [um, extra], (1, 0, 1, 1)),
        ("uma detecção sobre dois rótulos iguais", [um, ("1", 200, 300)],
         [("1", 0, 300)], (1, 0, 1, 0)),
        ("duas detecções para um rótulo", [um],
         [("1", 0, 30), ("1", 30, 100)], (1, 0, 0, 1)),
        ("sem detecções", [um], [], (0, 0, 1, 0)),
        ("sem rótulos nem detecções", [], [], (0, 0, 0, 0)),
        ("intervalos apenas encostam", [um], [("1", 100, 200)], (0, 0, 1, 1)),
    ]
    colunas = ["tecla", "inicio", "fim"]
    for nome, rotulos, deteccoes, esperado in casos:
        gab = pd.DataFrame(rotulos, columns=colunas)
        det = pd.DataFrame(deteccoes, columns=colunas).assign(f_linha=697, f_coluna=1209)
        r = avaliar(det, gab)
        C, S, D, I = (r[k] for k in "CSDI")
        assert (C, S, D, I) == esperado, nome
        assert C + S + D == len(gab) and C + S + I == len(det), nome
        total = sum(esperado)
        assert r["total"] == total, nome
        assert (r["acerto"] == esperado[0] / total if total else np.isnan(r["acerto"])), nome
        if not C:
            assert np.isnan(r["erro_hz"]), nome

    # Um único rótulo pode casar com dois trechos: o trecho mais longo deve vencer o empate.
    det = pd.DataFrame([("1", 0, 30), ("1", 30, 100)], columns=colunas)
    det = det.assign(f_linha=[700, 697], f_coluna=1209)
    assert avaliar(det, pd.DataFrame([um], columns=colunas))["erro_hz"] == 0

    print(f"Métrica: {len(casos)} casos de contagem e teste de desempate aprovados.")


testar_avaliar()
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Sequência sintética: pipeline completo
""")

code(r"""
def plot_onda_cortes(x, det, E, limiar, gab=None, titulo="", arquivo=None, fs=FS):
    # Forma de onda com cortes detectados (tracejado) e gabarito (faixas verdes), mais a energia por quadro.
    t = np.arange(len(x)) / fs
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.5]})
    a1.plot(t, x, lw=0.4, color="C0")
    if gab is not None:
        for g in gab.itertuples():
            a1.axvspan(g.inicio / fs, g.fim / fs, color="C2", alpha=0.18, lw=0)
    ymax = np.abs(x).max() * 1.25
    for d in det.itertuples():
        for b in (d.inicio, d.fim):
            a1.axvline(b / fs, color="C3", ls="--", lw=0.9)
        a1.text((d.inicio + d.fim) / 2 / fs, ymax * 0.88, d.tecla, ha="center", fontsize=12, weight="bold", color="C3")
    a1.set(ylim=(-ymax, ymax), ylabel="amplitude", title=titulo)
    a1.plot([], [], color="C3", ls="--", label="cortes detectados")
    if gab is not None:
        a1.fill_between([], [], color="C2", alpha=0.18, label="gabarito")
    a1.legend(loc="lower right", fontsize=8)
    tq = (np.arange(len(E)) + 0.5) * QUADRO / fs
    a2.semilogy(tq, E + 1e-15, color="k", lw=0.8, label="energia do quadro")
    a2.axhline(limiar, color="C3", lw=1, label="limiar")
    a2.set(ylim=(limiar / 100, E.max() * 3), xlabel="tempo (s)", ylabel="energia")
    a2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if arquivo:
        fig.savefig(arquivo, dpi=150)
    plt.show()


det_seq, E_seq, lim_seq = decodificar_audio(x_seq)
res_seq = avaliar(det_seq, gab_seq)
display(det_seq)
print(f"Sequência sintética: decodificada '{res_seq['string']}' (gabarito '{SEQUENCIA}') -> "
      f"{res_seq['corretas']}/{res_seq['total']}, desvio médio = {res_seq['erro_hz']:.2f} Hz")
plot_onda_cortes(x_seq, det_seq, E_seq, lim_seq, gab_seq,
                 titulo=f"Sintético '{SEQUENCIA}': decodificado '{res_seq['string']}'", arquivo="figuras/onda_sintetico.png")
""")

# ---------------------------------------------------------------------------
md(r"""
## 9. Sinal real (gravação da equipe)

**Como foi obtido (05/12).** A sequência `159*06#` foi tocada no teclado de discagem de um celular em
**modo avião** e **Não perturbe**, campo de discagem vazio (sem fazer a chamada). O celular foi **segurado
na mão, no ar**, a ~15 cm do microfone embutido de um MacBook Air (volume de entrada do macOS em 100 %),
e a gravação foi feita pelo script `scripts/gravar.py` (WAV PCM 16 bits, mono, **48000 Hz**). Várias
tomadas foram necessárias: pancadas do dedo pela mesa (resolvido segurando o celular no ar), ganho baixo
do microfone, um som do próprio celular no meio de uma tomada e o **estalo do microfone ao ligar**, que
inflava o limiar de energia. A tomada final teve os primeiros 0,5 s descartados (`--cortar-inicio 0.5`),
pico de −23,3 dBFS e **0 % de amostras clipadas**. O gabarito `rotulos.csv` (`tecla, inicio, fim`, em
amostras a 8000 Hz) foi proposto pela segmentação e **conferido à mão** (figura `figuras/rotulos_conferencia.png`).

**Reamostragem.** O microfone não grava em 8 kHz, então o sinal é reamostrado com `resample_poly`
(48000→8000 = fator 1/6), que aplica um filtro passa-baixas FIR anti-aliasing antes da decimação. Todas as
frequências DTMF (< 1,5 kHz) ficam bem abaixo da nova frequência de Nyquist (4 kHz).

O WAV e o CSV são obrigatórios. O notebook usa os arquivos locais em `dados/` quando disponíveis e
busca no GitHub os que faltarem. Se uma entrada estiver indisponível ou inválida, esta seção interrompe
a execução e informa qual arquivo deve ser recuperado.
""")

code(r"""
# Links "raw" do repositório da equipe no GitHub
REPO_RAW = "https://raw.githubusercontent.com/JoaoLago10/P3_Equipe6_DiscadorDTMF/main/dados"
URL_WAV_REAL = f"{REPO_RAW}/real_original.wav"
URL_ROTULOS = f"{REPO_RAW}/rotulos.csv"

ARQ_WAV_REAL = "dados/real_original.wav"
ARQ_ROTULOS = "dados/rotulos.csv"


def obter_arquivo(url, destino):
    if not os.path.exists(destino):
        print(f"Baixando {url} ...")
        temporario = destino + ".part"
        try:
            urllib.request.urlretrieve(url, temporario)
            os.replace(temporario, destino)
        except OSError as erro:
            if os.path.exists(temporario):
                os.remove(temporario)
            raise RuntimeError(
                f"Não foi possível obter {destino}. Verifique a conexão ou copie o arquivo "
                f"oficial de {url} para {destino} e execute novamente."
            ) from erro


def ler_wav(caminho):
    fs, amostras = wavfile.read(caminho)
    if fs <= 0 or amostras.dtype != np.int16 or amostras.ndim != 1 or amostras.size == 0:
        raise ValueError("esperado WAV PCM de 16 bits mono, com amostras e taxa válida")
    y = amostras.astype(float) / 32767
    if not np.any(y != y[0]):
        raise ValueError("o sinal é constante")
    return fs, y, float(np.mean(np.abs(y) >= 0.999))


def para_8k(y, fs_orig, fs=FS):
    if fs_orig == fs:
        return y
    g = gcd(int(fs_orig), fs)
    return resample_poly(y, fs // g, int(fs_orig) // g)


def ler_rotulos(caminho, n_amostras):
    gab = pd.read_csv(caminho, dtype={"tecla": str})
    if set(gab.columns) != {"tecla", "inicio", "fim"}:
        raise ValueError("esperadas exatamente as colunas tecla, inicio e fim")
    if gab["tecla"].tolist() != list(SEQUENCIA):
        raise ValueError(f"esperada a sequência {SEQUENCIA}, em ordem")
    inicio, fim = gab["inicio"], gab["fim"]
    if inicio.dtype.kind not in "iu" or fim.dtype.kind not in "iu":
        raise ValueError("inicio e fim devem ser inteiros em amostras a 8000 Hz")
    if not ((inicio >= 0) & (inicio < fim) & (fim <= n_amostras)).all():
        raise ValueError("cada intervalo deve satisfazer 0 <= inicio < fim <= tamanho do sinal a 8000 Hz")
    if (inicio.to_numpy()[1:] < fim.to_numpy()[:-1]).any():
        raise ValueError("os intervalos devem estar ordenados e sem sobreposição")
    return gab


obter_arquivo(URL_WAV_REAL, ARQ_WAV_REAL)
obter_arquivo(URL_ROTULOS, ARQ_ROTULOS)
try:
    fs_orig, y_orig, frac_clip = ler_wav(ARQ_WAV_REAL)
    x_real = para_8k(y_orig, fs_orig)
    if len(x_real) < int(DUR_SILENCIO * FS) or not np.isfinite(x_real).all() or not np.any(x_real):
        raise ValueError("sinal reamostrado nulo, não finito ou menor que 0,5 s")
except (OSError, ValueError, EOFError, ErroEstruturaWav) as erro:
    raise ValueError(f"WAV inválido em {ARQ_WAV_REAL}. Restaure o WAV oficial e execute novamente. "
                     f"Detalhe: {erro}") from erro

try:
    gab_real = ler_rotulos(ARQ_ROTULOS, len(x_real))
except (OSError, ValueError) as erro:
    raise ValueError(f"Gabarito inválido em {ARQ_ROTULOS}. Restaure o CSV oficial e execute novamente. "
                     f"Detalhe: {erro}") from erro

salvar_wav("dados/real_8k.wav", x_real)
print(f"Gravação: {fs_orig} Hz, {len(y_orig) / fs_orig:.2f} s -> {len(x_real)} amostras a {FS} Hz")
print(f"Pico = {np.abs(y_orig).max():.3f} ({20 * np.log10(np.abs(y_orig).max()):.1f} dBFS); "
      f"amostras clipadas = {100 * frac_clip:.3f}%")
if frac_clip > 0:
    print("ATENÇÃO: a gravação clipou -> refazer a tomada (briefing, seção 3).")
display(Audio(x_real, rate=FS))
""")

code(r"""
det_real, E_real, lim_real = decodificar_audio(x_real)
display(det_real)
res_real = avaliar(det_real, gab_real)
display(res_real["detalhes"])
print(f"Real: decodificada '{res_real['string']}' (esperado '{SEQUENCIA}') -> "
      f"{res_real['corretas']}/{res_real['total']}, desvio médio = {res_real['erro_hz']:.2f} Hz")
plot_onda_cortes(x_real, det_real, E_real, lim_real, gab_real,
                 titulo=f"Gravação real: decodificado '{res_real['string']}'", arquivo="figuras/onda_real.png")

# FFT da tecla 5 real, comparada à sintética
d5 = det_real[det_real["tecla"] == "5"]
if len(d5):
    r5 = d5.iloc[0]
    f, Xr = espectro(x_real[r5["inicio"]:r5["fim"]])
    _, Xs = espectro(x_iso[t5["inicio"]:t5["fim"]])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(f, 20 * np.log10(Xs / Xs.max() + 1e-12), color="k", lw=0.8, label="sintético")
    ax.plot(f, 20 * np.log10(Xr / Xr.max() + 1e-12), color="C3", lw=0.8, label="real")
    for k in (99, 171):
        ax.axvline(k * DF, color="C0", ls="--", lw=0.8)
    ax.set(xlim=(0, 4000), ylim=(-100, 8), xlabel="Frequência (Hz)", ylabel="dB (normalizado)",
           title=f"Tecla 5: real (bins {r5['bin_linha']}/{r5['bin_coluna']}) x sintético (99/171)")
    ax.legend(); fig.tight_layout(); fig.savefig("figuras/fft_tecla5_real.png", dpi=150); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 10. Comparação antes × depois

### 10.1 Janela retangular (antes) × Hann (depois)

Sem janela, o corte abrupto do bloco espalha energia por todo o espectro (vazamento). Medimos o
**vazamento** como a fração da soma das magnitudes quadráticas da FFT unilateral que fica fora
de ±3 bins em torno de cada pico, em porcentagem. Também comparamos o acerto e o desvio em Hz nas 12 teclas.
""")

code(r"""
def vazamento(seg, janela):
    f, X = espectro(seg, janela=janela)
    P = X ** 2
    fora = np.ones(len(P), dtype=bool)
    for faixa in (FAIXA_LINHA, FAIXA_COLUNA):
        k, _ = pico_na_faixa(f, X, faixa)
        fora[max(0, k - 3):k + 4] = False
    return 100 * P[fora].sum() / P.sum()


comp_jan = []
for jan in ("retangular", "hann"):
    dec = decodificar_cortes(x_iso, gab_iso, janela=jan)
    r = avaliar(dec, gab_iso)
    vaz = np.mean([vazamento(x_iso[g.inicio:g.fim], jan) for g in gab_iso.itertuples()])
    comp_jan.append({"janela": jan, "acerto isoladas": f"{r['corretas']}/{r['total']}",
                     "desvio médio (Hz)": r["erro_hz"], "vazamento médio (%)": f"{vaz:.4f}"})
comp_jan = pd.DataFrame(comp_jan)
display(comp_jan)

f, Xr = espectro(x_iso[t5["inicio"]:t5["fim"]], janela="retangular")
_, Xh = espectro(x_iso[t5["inicio"]:t5["fim"]], janela="hann")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(f, 20 * np.log10(Xr / Xr.max() + 1e-12), color="C3", lw=0.9, label="retangular (antes)")
ax.plot(f, 20 * np.log10(Xh / Xh.max() + 1e-12), color="k", lw=0.9, label="Hann (depois)")
ax.set(xlim=(500, 1700), ylim=(-100, 5), xlabel="Frequência (Hz)", ylabel="dB (normalizado)",
       title="Tecla 5: vazamento espectral com janela retangular × Hann")
ax.legend(); fig.tight_layout(); fig.savefig("figuras/janela_retangular_hann.png", dpi=150); plt.show()
""")

md(r"""
### 10.2 Robustez a ruído (sinal limpo → sinal ruidoso)

Somamos ruído branco gaussiano (semente fixa) à sequência sintética, com SNR definida pela potência do tom
(0,25) sobre a potência do ruído. Comparamos o acerto do **pipeline completo** (segmentação + FFT) com o da
**FFT sozinha** (cortes do gabarito), média de 10 realizações por SNR.
""")

code(r"""
rng = np.random.default_rng(SEMENTE)
P_TOM = 2 * 0.5 ** 2 / 2          # potência de duas senoides de amplitude 0,5
snrs = [30, 20, 10, 5, 0, -5, -10, -15, -20]
N_REAL = 10
curva = []
for snr in snrs:
    sigma = np.sqrt(P_TOM / 10 ** (snr / 10))
    ac_pipe, ac_fft = [], []
    for _ in range(N_REAL):
        xr = x_seq + rng.normal(0, sigma, len(x_seq))
        ac_pipe.append(avaliar(decodificar_audio(xr)[0], gab_seq)["acerto"])
        ac_fft.append(avaliar(decodificar_cortes(xr, gab_seq), gab_seq)["acerto"])
    curva.append({"SNR (dB)": snr, "acerto pipeline": np.mean(ac_pipe), "acerto só FFT": np.mean(ac_fft)})
curva = pd.DataFrame(curva)
display(curva)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curva["SNR (dB)"], 100 * curva["acerto só FFT"], "o-", label="só FFT (cortes do gabarito)")
ax.plot(curva["SNR (dB)"], 100 * curva["acerto pipeline"], "s-", label="pipeline completo (energia + FFT)")
ax.axhline(100 * 6 / 7, color="gray", ls=":", label="meta da gravação (6/7)")
ax.set(xlabel="SNR (dB)", ylabel="acerto (%)", ylim=(-5, 105), title="Acerto na sequência sintética com ruído branco")
ax.invert_xaxis(); ax.legend(); fig.tight_layout(); fig.savefig("figuras/acerto_snr.png", dpi=150); plt.show()
""")

md(r"""
### 10.3 Sintético × real com a mesma métrica
""")

code(r"""
def linha(nome, r, meta):
    return {"sinal": nome, "decodificada": r["string"], "acerto": f"{r['C']}/{r['total']}",
            "acerto (%)": 100 * r["acerto"], **{k: r[k] for k in "CSDI"},
            "desvio médio (Hz)": r["erro_hz"], "meta": meta}


resumo = pd.DataFrame([
    linha("12 teclas isoladas (sintético)", res_iso, "12/12, desvio < 5 Hz"),
    linha("sequência 159*06# (sintético)", res_seq, "7/7, desvio < 5 Hz"),
    linha("sequência 159*06# (gravação real)", res_real, ">= 6/7"),
])
resumo.to_csv("dados/resumo_resultados.csv", index=False)
display(resumo)

assert res_iso["corretas"] == 12 and res_iso["erro_hz"] < 5, "meta das teclas isoladas não atingida"
assert res_seq["corretas"] == 7 and res_seq["total"] == 7 and res_seq["erro_hz"] < 5, "meta da sequência sintética não atingida"
print("Meta da gravação real (>= 6/7):", "atingida" if res_real["acerto"] >= 6 / 7 else "NÃO atingida")
""")

# ---------------------------------------------------------------------------
md(r"""
## 11. Limitações

1. **Duração observada e resolução.** Preencher 1024 amostras observadas exige 128 ms. O segmentador
   aceita trechos a partir de 100 ms. Entre 100 e 128 ms, o zero-padding mantém a grade de 7,8125 Hz,
   mas a observação mais curta alarga o lóbulo principal. A tabela A-1 da ITU-T Q.24 traz exemplos
   com duração mínima de operação de 40 ms. Goertzel é uma alternativa para avaliar seletivamente
   frequências de interesse em vez de calcular todos os bins da FFT.
2. **Limiar fixo de energia.** Se o ruído mudar durante a gravação ou a SNR for baixa, a segmentação
   pode errar antes da FFT. Num teste real, o estalo inicial do microfone elevou o limiar acima dos
   tons e zerou as detecções. O descarte dos primeiros 0,5 s dessa tomada retirou o estalo.
3. **Validação espectral simplificada.** O detector usa máximos por faixa e tolerância fixa. Voz e os
   harmônicos de 1394 Hz e 1540 Hz podem interferir. A pancada grave de cerca de 62 Hz e 160 ms,
   cerca de 2,7 s após o `#`, passou na segmentação. A decisão espectral a rejeitou como tecla DTMF
   e devolveu `?`. Esse evento continua contabilizado como inserção do pipeline.
4. **Estimativa pelo centro do bin.** $\Delta f/2\approx3{,}9$ Hz limita somente o desvio do
   arredondamento ideal. O desvio medido aqui usa as frequências nominais como referência, e o maior
   pico pode mudar de bin com ruído ou interferência.

O projeto é um detector acadêmico de 12 teclas. As recomendações ITU-T são referências para o
contexto de telefonia e incluem critérios fora do escopo do detector, como níveis, diferença de nível
entre os tons (*twist*) e requisitos de duração e tolerância.
""")

md(r"""
## 12. Conclusão

A FFT de 1024 pontos com janela de Hann identifica corretamente as 12 teclas isoladas e a sequência
sintética `159*06#`, com o bin observado igual ao previsto no cálculo à mão e desvio médio de frequência
abaixo de 5 Hz em relação às frequências nominais. A janela de Hann reduz o vazamento espectral em
~30 dB em relação à retangular. Com ruído, o elo mais fraco é a segmentação por energia, não a FFT.

Na gravação real, os **bins observados foram idênticos aos do sintético** e o desvio médio também
(1,77 Hz em relação à tabela). Os bins descrevem a estimativa discretizada do detector. A segmentação
aceitou uma pancada grave como evento extra (`159*06#?`, **7/8 = 87,5 %**, meta ≥ 6/7 atingida). A
equipe manteve essa tomada de propósito, porque o resultado é honesto e ilustra a limitação do limiar de
energia.

**Referências**

* A. V. Oppenheim, R. W. Schafer. *Discrete-Time Signal Processing*, 3ª ed. Pearson, 2010.
* ITU-T Recommendation Q.23 — *Technical features of push-button telephone sets*, 1988.
* ITU-T Recommendation Q.24 — *Multifrequency push-button signal reception*, 1988.
* F. J. Harris. On the use of windows for harmonic analysis with the discrete Fourier transform. *Proc. IEEE*, 66(1), 1978.
* NumPy (`numpy.fft`) e SciPy (`scipy.signal.resample_poly`, `scipy.io.wavfile`) — documentação oficial.
""")

nb = new_notebook(cells=celulas)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nb.metadata["colab"] = {"provenance": []}
nbformat.write(nb, SAIDA)
print(f"Notebook gerado: {SAIDA}")
