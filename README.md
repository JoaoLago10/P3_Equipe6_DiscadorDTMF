# P3 — Equipe 6 — Discador de Tons Telefônicos (DTMF)

Decodificação das teclas de um telefone pelo **par de frequências de cada tom**, usando **FFT** (NumPy/SciPy),
aplicada a um **sinal sintético** de resposta conhecida e a uma **gravação real** feita pela equipe.

Disciplina: Processamento Digital de Sinais — UFMA.

| Integrante | Matrícula |
|---|---|
| João Guilherme Miranda Lago | 20260001320 |
| Luis Eduardo Baima do Lago Melonio Junior | 20260001366 |
| Luis Guilherme Freitas de Almeida Silva | 20250071616 |
| Wanderson Campos Soares | 20260001221 |
| Yasmin Serejo Lima | 20250071376 |

---

## Sumário

1. [O que o projeto faz](#1-o-que-o-projeto-faz)
2. [Estado atual: o que já foi feito](#2-estado-atual-o-que-já-foi-feito)
3. [O que ainda falta: campos a preencher com dados reais](#3-o-que-ainda-falta-campos-a-preencher-com-dados-reais)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Como executar](#5-como-executar)
6. [Como gravar o sinal real (passo a passo)](#6-como-gravar-o-sinal-real-passo-a-passo)
7. [Papel de cada integrante e o que cada um precisa fazer](#7-papel-de-cada-integrante-e-o-que-cada-um-precisa-fazer)
8. [Ordem de execução (quem faz o quê, e quando)](#8-ordem-de-execução-quem-faz-o-quê-e-quando)
9. [Entregáveis e prazos](#9-entregáveis-e-prazos)
10. [Observações técnicas](#10-observações-técnicas)

---

## 1. O que o projeto faz

Cada tecla DTMF soma uma frequência **baixa** (linha) e uma **alta** (coluna):

| | 1209 Hz | 1336 Hz | 1477 Hz |
|---|:-:|:-:|:-:|
| **697 Hz** | 1 | 2 | 3 |
| **770 Hz** | 4 | 5 | 6 |
| **852 Hz** | 7 | 8 | 9 |
| **941 Hz** | * | 0 | # |

O objetivo é recuperar a sequência **`159*06#`** (passa pelas 7 frequências). O pipeline é:

```
WAV  ->  reamostra p/ 8000 Hz  ->  energia em quadros de 20 ms (separa os tons)
     ->  1024 amostras centrais de cada tom + janela de Hann + FFT
     ->  maior pico em 650–1000 Hz (linha) e em 1150–1550 Hz (coluna)
     ->  tabela, com tolerância de ±20 Hz  ->  string de teclas  ->  métrica
```

**Parâmetros (do briefing):** fs = 8000 Hz, N = 1024 (128 ms), Δf = 8000/1024 = 7,8125 Hz;
quadro de energia = 160 amostras; tom se energia > 4 × energia do silêncio inicial (0,5 s);
trechos < 0,1 s descartados.

**Métrica:** acerto = teclas corretas / teclas do gabarito (tecla a mais ou a menos conta como erro) e erro
médio |f_bin − f| das duas senoides nas teclas certas.
**Metas:** 12/12 nas teclas isoladas, 7/7 na sequência sintética, **≥ 6/7 na gravação real**, erro < 5 Hz no sintético.

---

## 2. Estado atual: o que já foi feito

| Item | Status | Onde |
|---|---|---|
| Gerador sintético `gerar_dtmf` (12 teclas isoladas + `159*06#` + CSV de gabarito) | ✅ pronto | notebook, seção 4; `dados/sintetico_*` |
| Cálculo à mão (Δf, k, bin, centro, erro) conferido com `assert` | ✅ pronto | notebook, seção 3; anexo do relatório |
| FFT nas duas faixas, tolerância 20 Hz; bins das 12 teclas fecham com a tabela | ✅ pronto | notebook, seção 5 |
| Segmentação por energia | ✅ pronto | notebook, seção 6 |
| Métricas (acerto e erro em Hz) | ✅ pronto | notebook, seção 7 |
| Comparação antes × depois: janela retangular × Hann; sinal limpo × ruidoso (SNR); sintético × real | ✅ pronto | notebook, seção 10 |
| Figuras (onda com cortes, FFT da tecla 5 com bins 99/171, 12 espectros, janelas, acerto × SNR) | ✅ prontas | `figuras/` |
| Leitura do WAV real por link, checagem de clipagem, reamostragem, avaliação e figuras do real | ✅ pronto e validado com a gravação real | notebook, seção 9 |
| Scripts para gravar/reamostrar e propor o gabarito | ✅ prontos (com descarte do estalo inicial do microfone) | `scripts/gravar.py`, `scripts/rotular.py` |
| **Gravação real `159*06#` + `rotulos.csv` conferido à mão** | ✅ **feito em 05/12 (João Guilherme)** — ver [2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme) | `dados/real_original.wav`, `dados/real_8k.wav`, `dados/rotulos.csv` |
| Notebook executado **com** a gravação real (saídas salvas no `.ipynb` e figuras do real) | ⏳ **próximo passo: Wanderson** | `P3_Equipe6_DiscadorDTMF.ipynb`, `figuras/onda_real.png`, `figuras/fft_tecla5_real.png` |
| Relatório (LaTeX, 2 páginas + anexo) | ✅ escrito; ⏳ macros do real a preencher (valores já conhecidos, ver 3.3) | `relatorio/` |
| Apresentação (LaTeX Beamer, tema Metropolis) | ✅ escrita; ⏳ macros e figuras do real a preencher | `apresentacao/` |

**Resultados já obtidos (sintético):**

| Sinal | Decodificado | Acerto | Erro médio |
|---|---|---|---|
| 12 teclas isoladas | `123456789*0#` | **12/12** | **1,54 Hz** |
| Sequência sintética | `159*06#` | **7/7** | **1,77 Hz** |
| Janela retangular × Hann | — | 12/12 nas duas | vazamento: 2,21 % × 0,0024 % (~30 dB a menos) |
| Ruído branco (10 realizações, semente 42) | — | só FFT: 100 % até −10 dB; pipeline: 100 % até 10 dB, 39 % em 5 dB, 0 % em 0 dB | — |

**Resultado da gravação real** (validação do notebook completo com `dados/real_original.wav` + `dados/rotulos.csv`):

| Sinal | Decodificado | Acerto | Meta | Erro médio |
|---|---|---|---|---|
| Gravação real `159*06#` | `159*06#?` | **7/8 (87,5 %)** | ≥ 6/7 (85,7 %) → **atingida** | **1,77 Hz** |

As 7 teclas foram decodificadas certas, com **os mesmos bins do sintético** (89/155, 99/171, 109/189,
120/155, 120/171, 99/189, 120/189). O `?` final é uma **tecla a mais**: uma pancada grave (≈ 62 Hz) de
160 ms, 3 s depois do `#`, provavelmente a mão mexendo no celular. Pela métrica do briefing ela conta como
erro (denominador 8). A equipe **decidiu manter esta tomada** em vez de regravar, porque o resultado é
honesto, atinge a meta e dá um exemplo concreto de limitação (o sistema não rejeita sons graves não-DTMF
com mais de 0,1 s).

### 2.1 Gravação real: o que foi feito (João Guilherme)

Registro do que aconteceu em 05/12, para o relatório, os slides e a apresentação.

**Equipamento e configuração final**

| Item | Valor |
|---|---|
| Fonte dos tons | teclado de discagem do celular do João, em **modo avião** e **Não perturbe**, campo de discagem vazio, volume no máximo |
| Posição | celular **segurado na mão, no ar**, a ~15 cm do microfone, sem encostar na mesa |
| Microfone | microfone embutido do **MacBook Air**, taxa nativa **48000 Hz**, mono, volume de entrada do macOS em **100 %** durante a gravação |
| Gravação | `python scripts/gravar.py --duracao 14` (WAV PCM 16 bits) |
| Pós-processamento | 0,5 s iniciais removidos (estalo do microfone ao ligar) com `--cortar-inicio 0.5`; reamostragem 48000 → 8000 Hz (fator 1/6, `resample_poly`) |
| Arquivo final | 13,5 s; pico **−23,3 dBFS**; **0 % de amostras clipadas**; 2,2 s de silêncio antes do 1º tom; tom ≈ 35 dB acima do ruído |
| Gabarito | proposto por `scripts/rotular.py`, **conferido visualmente pelo João** (figura `figuras/rotulos_conferencia.png`) e aprovado; contém só as 7 teclas digitadas |

**Gabarito (`dados/rotulos.csv`, amostras a 8000 Hz)**

| Tecla | Início | Fim | Tempo | Duração | Frequências lidas (Hz) |
|---|---|---|---|---|---|
| 1 | 17600 | 20000 | 2,20 s | 300 ms | 695,3 / 1210,9 |
| 5 | 26400 | 29760 | 3,30 s | 420 ms | 773,4 / 1335,9 |
| 9 | 34720 | 38240 | 4,34 s | 440 ms | 851,6 / 1476,6 |
| * | 49120 | 52480 | 6,14 s | 420 ms | 937,5 / 1210,9 |
| 0 | 59840 | 63520 | 7,48 s | 460 ms | 937,5 / 1335,9 |
| 6 | 67840 | 72000 | 8,48 s | 520 ms | 773,4 / 1476,6 |
| # | 75360 | 80160 | 9,42 s | 600 ms | 937,5 / 1476,6 |

Na tecla `0` o tom começa a subir ~40 ms antes do início marcado (≈ amostra 59500); como a FFT usa só as
1024 amostras centrais, isso não altera o resultado, e o gabarito foi aprovado assim.

**Tomadas e problemas encontrados (material para "limitações" e para a apresentação)**

| # | O que foi feito | Problema observado | Solução |
|---|---|---|---|
| 1 | teste com 3 teclas, celular apoiado na mesa | sinal fraco (pico −38 dBFS, tom só 17 dB acima do ruído); ~20 estalos curtos | — (diagnóstico) |
| 2 | teste 8, 9, 3 | decodificou **8, 9, 3** corretamente, mas pico ainda −35 dBFS | volume de entrada do microfone do macOS estava em **50 %** → subido para **100 %** |
| 3 | teste 1, 5, 9 | decodificou **1, 5, 9**; pico −18,8 dBFS; um som extra de 180 ms no fim | — |
| 4 | teste (1, 5, 9 de novo) | estalo nos primeiros 0,5 s → limiar alto (margem só 13 dB) | — |
| 5 | teste `*`, `0`, `6`, `#` | `*`, `6`, `#` certos; o `0` (toque curto) partiu em dois; pancadas graves (70–140 Hz) viraram trechos extras | **pancadas vinham do dedo batendo no celular e passando pela mesa** → segurar o celular no ar; segurar cada tecla ~0,4 s com firmeza |
| 6 | 1ª tomada valendo | `1 5 9 *` perfeitos; depois o **celular tocou um som** (provável função de toque longo/ligação) e houve um estalo que **clipou** | **modo avião**, Não perturbe, campo de discagem vazio, não segurar demais as teclas |
| 7 | 2ª tomada valendo | os 7 tons estavam perfeitos, mas **0 trechos detectados**: o **estalo do microfone ao ligar** caiu no silêncio inicial e inflou o limiar acima dos tons | `gravar.py` passou a **descartar os primeiros 0,5 s**; a tomada 7 foi reaproveitada com `--cortar-inicio 0.5` → **tomada final** |

**Lições (já incorporadas na [seção 6](#6-como-gravar-o-sinal-real-passo-a-passo))**: o limiar de energia é
muito sensível a qualquer som no silêncio inicial; sons mecânicos chegam ao microfone pela mesa; funções do
discador (toque longo, ligações) podem gerar áudio no meio da gravação; o microfone do Mac precisa de ganho
alto para tons de alto-falante de celular.

---

## 3. O que ainda falta: campos a preencher com dados reais

### 3.1 Arquivos da gravação (prontos)

| Arquivo | Conteúdo | Status |
|---|---|---|
| `dados/real_original.wav` | gravação de `159*06#`, WAV PCM 16 bits, mono, 48000 Hz, 13,5 s, sem clipagem | ✅ no repositório |
| `dados/real_8k.wav` | a mesma gravação reamostrada para 8000 Hz | ✅ no repositório |
| `dados/rotulos.csv` | gabarito `tecla,inicio,fim` (7 teclas) em amostras a 8000 Hz, conferido à mão | ✅ no repositório |

**Não regravar nem alterar esses arquivos** — todos os números abaixo dependem deles.

### 3.2 Notebook: falta executar com a gravação

Os links da seção 9 já apontam para os arquivos acima (e respondem):

```python
REPO_RAW = "https://raw.githubusercontent.com/JoaoLago10/P3_Equipe6_DiscadorDTMF/main/dados"
URL_WAV_REAL = f"{REPO_RAW}/real_original.wav"
URL_ROTULOS = f"{REPO_RAW}/rotulos.csv"
```

O `.ipynb` que está no repositório ainda tem as **saídas antigas** (sem o real). Falta **reexecutá-lo inteiro e
salvar** (etapa 2, Wanderson), o que também gera `figuras/onda_real.png` e `figuras/fft_tecla5_real.png`.

Textos (markdown) do notebook que precisam refletir a [seção 2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme):

* **Seção 9, "Como foi obtido"**: hoje diz que a gravação foi feita no Audacity com o celular parado. O correto
  é: celular em modo avião, segurado na mão a ~15 cm do MacBook Air, gravado pelo `scripts/gravar.py` a 48 kHz,
  0,5 s iniciais descartados (estalo do microfone), gabarito conferido à mão.
* **Seção 12, Conclusão**: incluir o resultado real (`159*06#?`, 7/8, erro 1,77 Hz, mesmos bins do sintético)
  e a tecla extra.
* **Seção 11, Limitações**: citar a pancada de 62 Hz detectada como tecla extra como exemplo real da
  limitação 2/3 (um filtro passa-altas em ~500 Hz, ou exigir pico DTMF válido para aceitar o trecho,
  eliminaria esse erro).

### 3.3 Macros no relatório (`relatorio/P3_Equipe6_DiscadorDTMF.tex`, topo do arquivo)

Os valores **já são conhecidos** (validação feita com a gravação final; o Wanderson só confirma na etapa 2):

| Macro | Valor a colocar | Onde aparece no notebook |
|---|---|---|
| `\taxaReal` | `48000` | seção 9: "Gravação: 48000 Hz" |
| `\picoReal` | `-23,3` | seção 9: "Pico = 0.068 (-23.3 dBFS)" |
| `\stringReal` | `\texttt{159*06\#?}` | seção 9 / tabela de resumo (10.3) |
| `\acertoReal` | `7/8` | tabela de resumo (10.3) |
| `\erroReal` | `1,77` | tabela de resumo (10.3) |

```latex
\newcommand{\taxaReal}{48000}
\newcommand{\picoReal}{-23,3}
\newcommand{\stringReal}{\texttt{159*06\#?}}
\newcommand{\acertoReal}{7/8}
\newcommand{\erroReal}{1,77}
```

Atenção: no LaTeX `#` vira `\#` e o separador decimal é vírgula.

### 3.4 Macros e figuras na apresentação (`apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex`)

* Mesmas macros, com os mesmos valores: `\taxaReal`, `\stringReal`, `\acertoReal`, `\erroReal` (os slides não usam `\picoReal`).
* No slide **"Antes × depois (3): sintético × real"**, descomentar as duas linhas
  `\includegraphics{onda_real.png}` e `\includegraphics{fft_tecla5_real.png}` — **só depois** que o Wanderson
  subir essas figuras.

### 3.5 Textos do relatório e dos slides que devem ser revistos

* **Relatório, parágrafo "Sinais"**: trocar "gravada pelo microfone de um computador" por algo como
  "tocada no teclado de um celular em modo avião, segurado a ~15 cm do microfone de um MacBook Air, gravada a
  48 kHz pelo script `gravar.py` (0,5 s iniciais descartados por causa do estalo do microfone ao ligar)".
* **Relatório, "Antes × depois (c)"**: o real teve **o mesmo erro médio do sintético (1,77 Hz) e os mesmos
  bins** — o celular gera as frequências muito próximas das nominais; a diferença está na **segmentação**,
  que aceitou uma pancada grave como tecla extra (7/8).
* **Relatório, "Conclusões e limitações"**: usar a tecla extra como exemplo concreto da limitação (2) ou (3).
* **Slides "Antes × depois (3)" e "Conclusão"**: mesmos pontos, em tópicos.
* **Relatório**: a frase "Na gravação, o acerto foi ... e o erro médio ..." já usa as macros — conferir a concordância.

---

## 4. Estrutura do repositório

```
P3_Equipe6_DiscadorDTMF.ipynb        notebook principal (Colab), já executado com saídas
dados/
  sintetico_isoladas.wav/.csv        12 teclas isoladas + gabarito
  sintetico_sequencia.wav/.csv       159*06# sintético + gabarito
  resumo_resultados.csv              tabela de resumo gerada pelo notebook
  real_original.wav                  gravação real 159*06# (48 kHz, 0,5 s iniciais removidos)
  real_8k.wav                        gravação real reamostrada para 8000 Hz
  rotulos.csv                        gabarito da gravação real (7 teclas, conferido à mão)
figuras/                             PNGs gerados pelo notebook (usados no LaTeX)
  rotulos_conferencia.png            conferência do gabarito real (cada tom ampliado com início/fim)
relatorio/P3_Equipe6_DiscadorDTMF.tex            relatório (pdfLaTeX)
apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex  slides (Beamer, Metropolis)
scripts/
  gravar.py                 grava/importa, checa clipagem, reamostra p/ 8000 Hz
  rotular.py                propõe rotulos.csv a partir da energia (conferir à mão!)
  construir_notebook.py     regenera o .ipynb a partir do código-fonte das células
requirements.txt
```

---

## 5. Como executar

### 5.1 No Google Colab (forma de entrega)

1. Abra direto: [abrir no Colab](https://colab.research.google.com/github/JoaoLago10/P3_Equipe6_DiscadorDTMF/blob/main/P3_Equipe6_DiscadorDTMF.ipynb)
   (ou *Arquivo → Abrir notebook → GitHub* → `JoaoLago10/P3_Equipe6_DiscadorDTMF`).
2. *Ambiente de execução → Executar tudo*. As bibliotecas já vêm instaladas no Colab.
3. A seção 9 baixa a gravação real deste repositório (`dados/real_original.wav` e `dados/rotulos.csv`);
   enquanto eles não existirem, ela só avisa e o resto roda normalmente.

### 5.2 Localmente

```bash
git clone https://github.com/JoaoLago10/P3_Equipe6_DiscadorDTMF.git
cd P3_Equipe6_DiscadorDTMF
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# abrir e rodar interativamente
jupyter notebook P3_Equipe6_DiscadorDTMF.ipynb

# ou executar tudo e salvar as saídas no próprio arquivo
jupyter nbconvert --to notebook --execute --inplace P3_Equipe6_DiscadorDTMF.ipynb
```

Se alguém alterar o **código** das células, o ideal é editar `scripts/construir_notebook.py` e rodar
`python scripts/construir_notebook.py` seguido do `nbconvert` acima (assim o notebook fica sempre igual ao
fonte). Edições pequenas direto no notebook também servem — só não rode o construtor depois, senão elas
são sobrescritas.

### 5.3 Relatório e slides (PDF)

Não é preciso instalar LaTeX: no [Overleaf](https://www.overleaf.com), crie um projeto em branco, envie o
`.tex` **e a pasta `figuras/`** (o `\graphicspath` procura em `figuras/` e `../figuras/`), compilador
**pdfLaTeX**. Os nomes dos PDFs devem seguir o padrão `P3_Equipe6_DiscadorDTMF`.

---

## 6. Como gravar o sinal real (passo a passo)

> **A gravação oficial já foi feita** ([seção 2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme)).
> Esta seção fica como referência caso seja preciso repetir.

**Material:** um celular com som do teclado de discagem ligado (Android: *Configurações → Sons → Tons do
teclado*, de preferência duração "Longo"; iPhone: fora do modo silencioso) e um computador com microfone.
Ambiente silencioso.

**Antes de gravar (lições da gravação oficial):**

* Celular em **modo avião** + **Não perturbe**, campo de discagem **vazio** (toque longo em `1` pode ligar
  para a caixa postal; notificações e ligações geram áudio no meio da gravação).
* **Segure o celular na mão, no ar**, a ~15 cm do microfone — apoiado na mesa, a batida do dedo na tela
  chega ao microfone como pancada grave e vira "tecla" extra.
* No macOS, deixe o **volume de entrada do microfone alto** (*Ajustes → Som → Entrada*; usamos 100 %).
  Pico ideal entre −25 e −6 dBFS, sem clipagem.
* O microfone do Mac solta um **estalo ao ligar**; o `gravar.py` já descarta os primeiros 0,5 s. Para um WAV
  gravado por fora, use `--cortar-inicio 0.5`.

### Opção A — com o script (recomendada)

```bash
source .venv/bin/activate
python scripts/gravar.py --duracao 14
```

O script conta 3-2-1 e grava. Durante a gravação:

1. **Fique parado e em silêncio pelo menos 1 s** depois de aparecer "GRAVANDO" (o primeiro 0,5 s mede o
   ruído e define o limiar — qualquer som ali estraga a segmentação).
2. Digite **1 5 9 \* 0 6 #**, com toque firme de **~0,4 s** por tecla (sem segurar demais) e pausa de
   **~0,3 s** entre elas. **Não aperte "ligar".**
3. Depois do `#`, fique **imóvel e em silêncio** até "Fim da gravação".

Ele mostra o pico (dBFS) e avisa se **clipou** ou se o primeiro 0,5 s não está silencioso — nesses casos,
**refaça a tomada**. Salva `dados/real_original.wav` e `dados/real_8k.wav`.
(No macOS, o app que roda o terminal — Cursor/Terminal — precisa de permissão em *Ajustes → Privacidade →
Microfone*.)

### Opção B — com o Audacity

1. Projeto em 48000 Hz, mono; gravar como acima; *Exibir → Mostrar clipagem* para conferir.
2. *Arquivo → Exportar → WAV, PCM 16 bits*.
3. `python scripts/gravar.py --entrada minha_gravacao.wav --cortar-inicio 0.5` (remove o início, checa
   clipagem e reamostra).

Não use o Gravador do iPhone/QuickTime direto: eles salvam `.m4a` (comprimido); o briefing pede WAV sem compressão.

### Gabarito (`rotulos.csv`)

```bash
python scripts/rotular.py
```

Propõe `dados/rotulos.csv` pela energia e gera `figuras/rotulos_conferencia.png`. **Confira à mão:** abra
`dados/real_8k.wav` no Audacity, mude o formato da barra de seleção para **"amostras"**, selecione cada tom
pela forma de onda e corrija `inicio`/`fim` no CSV se necessário. (O gabarito não pode vir só do algoritmo,
senão a validação fica circular.) Formato:

```
tecla,inicio,fim
1,6400,9440
5,11200,14880
...
```

Requisitos: cada tom com **≥ 150 ms** (a FFT usa 128 ms do centro), sem clipagem, silêncio inicial ≥ 0,5 s.
Façam 2–3 tomadas e fiquem com a melhor.

### Publicar a gravação

```bash
git add dados/real_original.wav dados/real_8k.wav dados/rotulos.csv
git commit -m "Adiciona gravação real e gabarito"
git push
```

O notebook já aponta para esses arquivos (seção 3.2 deste README); depois do push, é só reexecutá-lo.

---

## 7. Papel de cada integrante e o que cada um precisa fazer

Divisão definida no briefing da equipe:

| Integrante | Responsabilidade (briefing) | Já feito | O que ainda precisa fazer |
|---|---|---|---|
| **João Guilherme** | WAV da sequência, versão a 8000 Hz e `rotulos.csv` | ✅ **Concluído.** Scripts `gravar.py`/`rotular.py`; gravação real (7 tomadas, ver [2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme)); `real_original.wav`, `real_8k.wav`, `rotulos.csv` conferido à mão e enviados; validação completa (7/8, meta atingida) | Apresentar "Problema e sinais" (com o Luis Eduardo), incluindo como a gravação foi feita e os problemas encontrados; tirar dúvidas da equipe sobre a gravação |
| **Luis Eduardo** | `gerar_dtmf`, as 12 teclas isoladas, a sequência e o CSV | notebook seção 4; `dados/sintetico_*` | Revisar a seção 4 no Colab; preparar a explicação do gerador no slide "Sinais" |
| **Luis Guilherme** | FFT nas duas faixas; nas 12 teclas, o bin observado fecha com a tabela | notebook seção 5 (+ `assert` dos bins); figura `espectro_12_teclas.png` | Revisar seções 3 e 5 / anexo; depois do Wanderson, conferir os bins do real (são **iguais** aos do sintético) e escrever 2–3 frases para a Yasmin |
| **Wanderson** | Corte pela energia e a string dos dois áudios, com tolerância de 20 Hz | notebook seção 6 e 8; figura `onda_sintetico.png` | **Próximo da fila:** atualizar os textos do notebook (3.2), reexecutá-lo com a gravação, conferir o resultado esperado (8 trechos, `159*06#?`, 7/8) e subir notebook + figuras do real |
| **Yasmin** | Acerto, erro em Hz, figura da onda com os cortes e FFT da tecla 5 com bins 99 e 171 | notebook seções 7, 10; figuras `fft_tecla5.png`, `janela_retangular_hann.png`, `acerto_snr.png`; tabela de resumo | Preencher macros (valores já na seção 3.3), revisar textos (3.5), descomentar figuras reais nos slides, compilar os PDFs no Overleaf |
| **Todos** | Revisão e entrega (05/12) | — | Revisar textos (relatório ≤ 2 páginas de texto), ensaiar a apresentação seguindo o roteiro, conferir identificação (equipe, projeto, nomes, matrículas) nas primeiras páginas |

---

## 8. Ordem de execução (quem faz o quê, e quando)

**A ordem importa.** A gravação real (etapa 1 do João) **já foi concluída**. O gargalo agora é o
**Wanderson** (etapa 2): a Yasmin e o Luis Guilherme dependem das saídas e figuras que ele vai subir.

```mermaid
flowchart TD
    J0["Todos: aceitar o convite de colaborador"] --> J1["João: gravar, gabarito, subir dados (CONCLUÍDO)"]
    LE["Luis Eduardo: revisar gerador e slide Sinais"]
    LG["Luis Guilherme: revisar FFT e cálculo à mão"]
    J1 --> W["Wanderson: textos do notebook, reexecutar, subir figuras do real (PRÓXIMO)"]
    W --> LG2["Luis Guilherme: conferir bins no real"]
    W --> Y["Yasmin: macros, textos, compilar PDFs"]
    LG2 --> Y
    LE --> T["Todos: revisão final e ensaio"]
    LG --> T
    Y --> T
```

| Etapa | Quem | Status |
|---|---|---|
| 0 — aceitar convite | todos | ⏳ cada um confere |
| 1 — gravação e gabarito | João | ✅ concluída |
| 1 — revisão do gerador | Luis Eduardo | ⏳ pode fazer agora |
| 1 — revisão da FFT | Luis Guilherme | ⏳ pode fazer agora |
| 2 — notebook com o real | Wanderson | ⏳ **pode começar agora** |
| 3 — bins do real | Luis Guilherme | ⏸ espera o Wanderson |
| 3 — relatório e slides | Yasmin | ⏸ macros podem ser preenchidas já; figuras do real esperam o Wanderson |
| 4 — revisão, ensaio, entrega | todos | ⏸ espera as etapas 2 e 3 |

### Regras para não dar conflito no git

* **Sempre `git pull` antes de começar** e `git push` logo depois de terminar.
* **Só uma pessoa edita o notebook (`.ipynb`) por vez** — conflito em notebook é muito difícil de resolver.
  Na etapa 2, só o Wanderson mexe nele.
* Os `.tex` ficam com a Yasmin na etapa 3; quem quiser sugerir texto manda no grupo para ela.
* Quem só vai revisar usa o Colab (não precisa clonar nem dar push).

### Etapa 0 — todos (5 min)

Aceitar o convite de colaborador (chega por e-mail, ou em
<https://github.com/JoaoLago10/P3_Equipe6_DiscadorDTMF/invitations>, logado na própria conta). Sem aceitar,
não é possível dar `push`. O convite expira em 7 dias.

### Etapa 1 — em paralelo (ninguém depende de ninguém)

**João Guilherme — gravação** ✅ **concluída em 05/12**

Gravação, gabarito conferido à mão e validação completa enviados ao repositório (commit
"Adiciona gravação real 159*06# e gabarito..."). Detalhes, tomadas e problemas na
[seção 2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme). Daqui em diante: preparar a parte "Problema e
sinais" da apresentação e tirar dúvidas sobre a gravação.

**Luis Eduardo — revisar o gerador**

1. Abrir o notebook no [Colab](https://colab.research.google.com/github/JoaoLago10/P3_Equipe6_DiscadorDTMF/blob/main/P3_Equipe6_DiscadorDTMF.ipynb)
   e *Executar tudo*.
2. Ler a seção 4 (`gerar_dtmf`), ouvir os áudios e se preparar para explicar no slide "Sinais": a fórmula de
   `x[n]`, as durações (3200 amostras de tom, 1600 de pausa) e o formato do CSV de gabarito.
3. Não editar o notebook; erros encontrados → avisar no grupo.

**Luis Guilherme — revisar FFT e cálculo à mão**

1. No Colab, ler as seções 3 e 5; conferir que os bins (89, 99, 109, 120, 155, 171, 189) batem com o anexo
   do relatório.
2. Preparar a explicação dos slides "Teoria" e "Cálculo à mão": Δf = 7,8125 Hz, k = fN/fs e por que
   ±20 Hz é seguro (vizinha mais próxima a 73 Hz).

### Etapa 2 — Wanderson (pode começar agora: a gravação já está no repositório)

1. Clonar ([seção 5.2](#52-localmente), inclui criar o `.venv` e `pip install -r requirements.txt`) ou, se
   já clonou, `git pull`.
2. **Atualizar os textos do notebook** listados na [seção 3.2](#32-notebook-falta-executar-com-a-gravação)
   (markdown das seções 9, 11 e 12), editando **direto no notebook** (`jupyter notebook P3_Equipe6_DiscadorDTMF.ipynb`,
   duplo clique na célula de texto, editar, Shift+Enter, salvar). **Não rode** `scripts/construir_notebook.py`
   depois, senão as edições são apagadas.
3. Reexecutar tudo e salvar as saídas:
   ```bash
   source .venv/bin/activate
   jupyter nbconvert --to notebook --execute --inplace P3_Equipe6_DiscadorDTMF.ipynb
   ```
4. Conferir o **resultado esperado** na seção 9 e na tabela de resumo (10.3):
   * "Gravação: 48000 Hz, 13.50 s"; "Pico = 0.068 (-23.3 dBFS); amostras clipadas = 0.000%";
   * **8 trechos** detectados: as 7 teclas certas + um `?` em ~12,7 s (a pancada de 62 Hz);
   * `Real: decodificada '159*06#?' ... -> 7/8, erro médio = 1.77 Hz`;
   * "Meta da gravação real (>= 6/7): atingida".
   * Em `figuras/onda_real.png`, os cortes vermelhos devem coincidir com as faixas verdes do gabarito.

   O trecho extra é **esperado** (a equipe decidiu manter a tomada) — **não** pedir nova gravação nem mudar
   parâmetros do briefing. Se o resultado for diferente do acima, avisar o João.
5. Subir o resultado:
   ```bash
   git add P3_Equipe6_DiscadorDTMF.ipynb figuras/ dados/
   git commit -m "Executa notebook com a gravação real"
   git push
   ```
6. Avisar no grupo que o notebook e as figuras `onda_real.png` e `fft_tecla5_real.png` estão no repositório
   e confirmar os números para a Yasmin (seção 3.3).
7. Testar no [Colab](https://colab.research.google.com/github/JoaoLago10/P3_Equipe6_DiscadorDTMF/blob/main/P3_Equipe6_DiscadorDTMF.ipynb)
   (*Executar tudo*): deve baixar a gravação pelo link e dar o mesmo resultado.
8. Preparar a parte "Implementação" da apresentação (pipeline e segmentação), incluindo **por que a pancada
   virou tecla extra** (energia > 4 × silêncio e duração ≥ 0,1 s, sem checar se o espectro é DTMF).

### Etapa 3 — depois do Wanderson

**Luis Guilherme — conferir os bins no real (15 min)**

1. `git pull` (ou abrir no Colab); ver a tabela da seção 9 e `figuras/fft_tecla5_real.png`.
2. Comparar os bins do real com os do sintético. **Já se sabe que são idênticos** (89/155, 99/171, 109/189,
   120/155, 120/171, 99/189, 120/189) e o erro médio também (1,77 Hz): o desvio de frequência do celular é
   menor que meio bin (3,9 Hz).
3. Escrever 2–3 frases sobre isso (e sobre o `?` extra, que tem pico em 62 Hz, fora das faixas DTMF) e mandar
   para a Yasmin.
4. Preparar "Teoria" e "Cálculo à mão" para a apresentação.

**Yasmin — relatório e slides**

1. `git pull`.
2. Preencher as macros do relatório e dos slides ([seções 3.3 e 3.4](#33-macros-no-relatório-relatoriop3_equipe6_discadordtmftex-topo-do-arquivo))
   — **pode fazer já**, os valores são conhecidos:
   ```latex
   \newcommand{\taxaReal}{48000}
   \newcommand{\picoReal}{-23,3}
   \newcommand{\stringReal}{\texttt{159*06\#?}}
   \newcommand{\acertoReal}{7/8}
   \newcommand{\erroReal}{1,77}
   ```
3. Nos slides, descomentar as duas linhas `\includegraphics` do slide "sintético × real" (**depois** que o
   Wanderson subir `onda_real.png` e `fft_tecla5_real.png`).
4. Revisar os textos listados na [seção 3.5](#35-textos-do-relatório-e-dos-slides-que-devem-ser-revistos)
   ("Sinais", "Antes × depois (c)", limitações, slides), usando a [seção 2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme)
   e as frases do Luis Guilherme.
5. Compilar no [Overleaf](https://www.overleaf.com) (pdfLaTeX, enviando o `.tex` + a pasta `figuras/`);
   relatório com no máximo 2 páginas de texto + anexo; baixar como `P3_Equipe6_DiscadorDTMF.pdf` e
   `P3_Equipe6_DiscadorDTMF_slides.pdf`.
6. Subir os `.tex` atualizados (`git add/commit/push`).

### Etapa 4 — todos (final)

1. Rodar o notebook no Colab do início ao fim, sem erros.
2. Conferir nome completo e matrícula na 1ª célula do notebook, na 1ª página do relatório e no slide de título.
3. Ensaiar a apresentação seguindo o roteiro:

   | Parte do roteiro | Quem apresenta |
   |---|---|
   | Problema e sinais | João Guilherme e Luis Eduardo |
   | Teoria da técnica e cálculo à mão | Luis Guilherme |
   | Implementação (pipeline e segmentação) | Wanderson |
   | Resultados e validação com métrica; limitações e conclusão | Yasmin |

4. Entregar: link do Colab (ou o `.ipynb`) + os dois PDFs.

> A gravação já está pronta; agora, se a etapa 2 (Wanderson) atrasar, a Yasmin e o Luis Guilherme ficam
> travados na parte das figuras do real.

---

## 9. Entregáveis e prazos

Nome dos arquivos: **`P3_Equipe6_DiscadorDTMF`**.

| Entregável | Arquivo | Status |
|---|---|---|
| Notebook Colab executável do início ao fim, com sinais por link e semente fixa | `P3_Equipe6_DiscadorDTMF.ipynb` | ⏳ gravação pronta; falta reexecutar e salvar (Wanderson) |
| Relatório PDF (≤ 2 páginas de texto + anexo do cálculo à mão) | `relatorio/P3_Equipe6_DiscadorDTMF.tex` → PDF | ⏳ macros do real (valores conhecidos) + textos + compilar |
| Apresentação (roteiro: problema e sinais; teoria; cálculo à mão; implementação; resultados e métrica; limitações e conclusão) | `apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex` → PDF | ⏳ macros/figuras do real + compilar |

Cronograma do briefing: 29/11 gerador e FFT ✅ · 01/12 gravação e gabarito ✅ (feito em 05/12) ·
02/12 segmentação ✅ · 03/12 decodificação dos dois áudios ✅ (real validado: `159*06#?`, 7/8) ·
04/12 métricas e figuras ✅ (figuras do real: falta o Wanderson subir) · **05/12 revisão e entrega**.

### Checklist final

- [x] `dados/real_original.wav`, `dados/real_8k.wav`, `dados/rotulos.csv` no repositório (João, 05/12)
- [x] Meta da gravação (≥ 6/7) verificada: 7/8 = 87,5 % (validação do João, 05/12)
- [ ] Textos do notebook (seções 9, 11, 12) atualizados com a gravação real
- [ ] Notebook reexecutado do início ao fim (saídas salvas), com `onda_real.png` e `fft_tecla5_real.png`, e testado no Colab
- [ ] Macros `\taxaReal`, `\picoReal`, `\stringReal`, `\acertoReal`, `\erroReal` preenchidas no relatório
- [ ] Macros e figuras reais preenchidas nos slides
- [ ] Textos da gravação (seção 9 do notebook, "Sinais" no relatório) conferidos
- [ ] PDFs compilados no Overleaf com o nome `P3_Equipe6_DiscadorDTMF`

---

## 10. Observações técnicas

* **Silêncio exatamente nulo no sintético:** 4 × 0 = 0 tornaria qualquer quadro "tom"; por isso o limiar
  tem um piso de 10⁻⁶ (−60 dB) do quadro mais forte. No real o termo 4 × silêncio domina.
* **Harmônico de 697 Hz:** o briefing diz que as faixas o excluem, mas 2 × 697 = 1394 Hz cai **dentro** da
  faixa das colunas (1150–1550 Hz). Funciona porque a decisão usa o **maior** pico da faixa; isso está
  citado como limitação. Ajustem esse trecho em qualquer texto copiado do briefing.
* **Reamostragem:** 48000 → 8000 (fator 1/6) ou 44100 → 8000 (80/441) com `scipy.signal.resample_poly`,
  que filtra antes de decimar (anti-*aliasing*). Responde à dúvida da seção 8 do briefing: sim, gravar em
  44,1/48 kHz e reamostrar.
* **Teste do caminho real:** antes da gravação, o código da seção 9 foi testado com uma gravação
  **simulada** (não incluída no repositório); depois foi validado com a **gravação real**: `159*06#?`, 7/8,
  erro 1,77 Hz.
* **Estalo do microfone ao ligar:** o microfone do MacBook gera um transiente nos primeiros milissegundos.
  Como o limiar é 4 × a energia média do primeiro 0,5 s, esse estalo elevou o limiar acima de todos os tons
  (0 trechos detectados em uma tomada). O `gravar.py` agora grava 0,5 s a mais e os descarta; a tomada final
  foi processada com `--cortar-inicio 0.5`.
* **Métrica com tecla a mais:** o acerto usa denominador `max(#gabarito, #detectadas)`, então 7 certas + 1
  extra = 7/8. A checagem de meta no notebook compara o acerto com 6/7 (≥ 85,7 %), ou seja, aceita no máximo
  um erro, como no briefing.
* **Volume de entrada do microfone:** foi necessário subir de 50 % para 100 % no macOS para a gravação
  (depois foi devolvido a 50 %).
* **Semente fixa:** `SEMENTE = 42` (único passo aleatório: ruído da seção 10.2).
