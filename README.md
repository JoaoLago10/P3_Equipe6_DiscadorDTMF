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
3. [O que ainda falta](#3-o-que-ainda-falta)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Como executar](#5-como-executar)
6. [Como gravar o sinal real (passo a passo)](#6-como-gravar-o-sinal-real-passo-a-passo)
7. [Papel de cada integrante](#7-papel-de-cada-integrante-e-o-que-cada-um-precisa-fazer)
8. [Guia da apresentação (Yasmin) — 15 a 20 min](#8-guia-da-apresentação-yasmin--15-a-20-min)
9. [Entregáveis e checklist](#9-entregáveis-e-checklist)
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
| Notebook executado **com** a gravação real (saídas salvas + figuras do real) | ✅ pronto | `P3_Equipe6_DiscadorDTMF.ipynb`, `figuras/onda_real.png`, `figuras/fft_tecla5_real.png` |
| Relatório (LaTeX, 2 páginas + anexo) | ✅ macros e textos do real preenchidos — **compilar no Overleaf** | `relatorio/P3_Equipe6_DiscadorDTMF.tex` |
| Apresentação (LaTeX Beamer, rascunho) | ⏳ **tarefa da Yasmin** — rascunho + guia detalhado na [seção 8](#8-guia-da-apresentação-yasmin--15-a-20-min) | `apresentacao/` |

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

## 3. O que ainda falta

Quase tudo técnico está pronto. Resta:

| Item | Quem | O que fazer |
|---|---|---|
| **Apresentação (15–20 min)** | **Yasmin** | Seguir o [guia da seção 8](#8-guia-da-apresentação-yasmin--15-a-20-min). Há um rascunho Beamer em `apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex` (macros e figuras do real já preenchidas). |
| **PDF do relatório** | qualquer um | Compilar `relatorio/P3_Equipe6_DiscadorDTMF.tex` no Overleaf (enviar o `.tex` + pasta `figuras/`), pdfLaTeX. Texto ≤ 2 páginas + anexo. |
| **Ensaio e entrega** | todos | Rodar o notebook no Colab uma vez; ensaiar com o roteiro da seção 8; entregar link do Colab + PDFs. |

**Já concluído e não deve ser alterado sem necessidade:** gravação (`dados/real_*`, `rotulos.csv`), notebook executado com saídas, figuras sintéticas e reais, relatório `.tex` com macros e textos do real.

---

## 4. Estrutura do repositório

```
P3_Equipe6_DiscadorDTMF.ipynb        notebook Colab (16 células de código + 18 de texto), executado com saídas
dados/
  sintetico_isoladas.wav/.csv        12 teclas isoladas + gabarito
  sintetico_sequencia.wav/.csv       159*06# sintético + gabarito
  resumo_resultados.csv              tabela de resumo gerada pelo notebook
  real_original.wav                  gravação real 159*06# (48 kHz, 0,5 s iniciais removidos)
  real_8k.wav                        gravação real reamostrada para 8000 Hz
  rotulos.csv                        gabarito da gravação real (7 teclas, conferido à mão)
figuras/
  fft_tecla5.png                     FFT da tecla 5 (bins 99 e 171)
  fft_tecla5_real.png                tecla 5: espectro real × sintético
  onda_sintetico.png                 sequência sintética com cortes
  onda_real.png                      sequência real com cortes (+ tecla ?)
  espectro_12_teclas.png             grade das 12 teclas isoladas
  janela_retangular_hann.png         comparação de vazamento
  acerto_snr.png                     acerto × SNR
  rotulos_conferencia.png            conferência do gabarito real
relatorio/P3_Equipe6_DiscadorDTMF.tex            relatório pronto (compilar no Overleaf)
apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex  rascunho Beamer (Yasmin finaliza — ver seção 8)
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
3. A seção 9 baixa a gravação real deste repositório (`dados/real_original.wav` e `dados/rotulos.csv`).
   O notebook já foi executado com as saídas salvas; *Executar tudo* deve reproduzir `159*06#?`, 7/8.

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

O notebook já aponta para esses arquivos; depois do push, reexecute o notebook para atualizar as saídas.

---

## 7. Papel de cada integrante e o que cada um precisa fazer

| Integrante | Responsabilidade (briefing) | Status | O que ainda precisa fazer |
|---|---|---|---|
| **João Guilherme** | WAV, 8000 Hz e `rotulos.csv` | ✅ Concluído (gravação + gabarito + validação) | Apresentar "Problema e sinais" (com Luis Eduardo); contar como a gravação foi feita ([2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme)) |
| **Luis Eduardo** | `gerar_dtmf`, isoladas, sequência e CSV | ✅ Código pronto | Revisar seção 4 no Colab; apresentar o gerador no slide "Sinais" |
| **Luis Guilherme** | FFT nas duas faixas; bins = tabela | ✅ Código pronto; bins do real = sintético | Revisar seções 3 e 5; apresentar "Teoria" e "Cálculo à mão" |
| **Wanderson** | Segmentação e string dos dois áudios | ✅ Notebook reexecutado com o real | Apresentar "Implementação" (pipeline + por que a pancada virou `?`) |
| **Yasmin** | Métricas, figuras, relatório/slides | ✅ Relatório `.tex` pronto; ⏳ **slides** | **Finalizar a apresentação** ([seção 8](#8-guia-da-apresentação-yasmin--15-a-20-min)); compilar PDF no Overleaf; apresentar resultados/limitações |
| **Todos** | Revisão e entrega | — | Rodar Colab uma vez; ensaiar; entregar |

---

## 8. Guia da apresentação (Yasmin) — 15 a 20 min

**Objetivo.** Montar e apresentar slides de **15 a 20 minutos**, seguindo o roteiro exigido: problema e
sinais; teoria; cálculo à mão; implementação; resultados e validação com métrica; limitações e conclusão.

**Arquivo-base.** Já existe um rascunho Beamer (tema Metropolis) em
[`apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex`](apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex), com:

* identificação da equipe no título;
* macros do real preenchidas (`\taxaReal=48000`, `\stringReal=\texttt{159*06\#?}`, `\acertoReal=7/8`, `\erroReal=1,77`);
* figuras do real já incluídas (`onda_real.png`, `fft_tecla5_real.png`).

Você pode **usar esse rascunho e ajustar** (recomendado) ou montar do zero no PowerPoint/Google Slides /
Canva — o importante é o conteúdo e o tempo abaixo. No Overleaf: envie o `.tex` + a pasta `figuras/`,
compilador **pdfLaTeX**.

### 8.1 Distribuição de tempo (total ≈ 18 min)

| Bloco | Tempo | Quem fala | Slides sugeridos |
|---|---|---|---|
| Título + objetivo | 1 min | Yasmin (abre) | 1 |
| Problema e sinais | 3 min | João + Luis Eduardo | 2–3 |
| Teoria da técnica | 3 min | Luis Guilherme | 4–5 |
| Cálculo à mão | 2 min | Luis Guilherme | 6 |
| Implementação | 3 min | Wanderson | 7–8 |
| Resultados e métrica | 3–4 min | Yasmin | 9–13 |
| Limitações e conclusão | 2 min | Yasmin | 14–15 |
| Perguntas | restante | todos | 16 |

Se precisarem enxugar para 15 min: cortem 30 s de teoria e 30 s de implementação; mantenham resultados e a
tecla `?` (é o ponto mais interessante da gravação).

### 8.2 O que colocar em cada slide

**Slide 1 — Título**

* Título: *Discador de Tons Telefônicos (DTMF) — decodificação por FFT*
* Equipe 6, os 5 nomes com matrícula, disciplina, data
* Uma frase de objetivo: recuperar `159*06#` com FFT em sinal sintético e real

**Slide 2 — Problema**

* Teclado 12 teclas = linha (697/770/852/941 Hz) + coluna (1209/1336/1477 Hz)
* Tabela 4×3 com a tecla 5 destacada
* Sequência do experimento: `159*06#` (passa pelas 7 frequências; linha e coluna mudam juntas na maior parte das trocas)
* Métrica e metas: acerto posicional + erro médio em Hz; 12/12, 7/7, ≥ 6/7, erro < 5 Hz

**Slide 3 — Sinais**

* **Sintético:** fórmula `x[n] = 0,5 sin(…) + 0,5 sin(…)`; silêncio nulo; 0,5 s / 0,4 s / 0,2 s; 12 isoladas + sequência
* **Real:** celular em modo avião, ~15 cm do MacBook Air, `gravar.py` a 48 kHz, pico −23,3 dBFS, 0,5 s iniciais descartados (estalo do microfone), gabarito à mão
* Mencionar (1 frase) os problemas da gravação: pancadas pela mesa, ganho baixo, som do celular, estalo — ver [2.1](#21-gravação-real-o-que-foi-feito-joão-guilherme)

**Slide 4 — Teoria (FFT)**

* DFT → bin `k ↔ k·fs/N`; FFT em `O(N log N)`
* Resolução `Δf = fs/N = 7,8125 Hz`
* Vazamento da janela retangular (−13 dB) × Hann (−31 dB); lóbulo principal 2× mais largo, ok porque as frequências distam ≥ 73 Hz (~9 bins)

**Slide 5 — Teoria (segmentação e decisão)**

* Energia em quadros de 20 ms; limiar = 4 × silêncio inicial; trechos < 0,1 s descartados
* Por tom: 1024 amostras centrais + Hann + FFT
* Pico em 650–1000 Hz = linha; 1150–1550 Hz = coluna; tolerância ±20 Hz

**Slide 6 — Cálculo à mão**

* Tabela das 7 frequências: `k`, bin, centro, erro (já no anexo do relatório e no notebook seção 3)
* Exemplo tecla 5: bins **99** e **171**
* Vizinha a 73 Hz ⇒ ±20 Hz não troca a tecla; pior erro de centro = 3,5 Hz

**Slide 7 — Implementação (pipeline)**

* Diagrama: WAV → 8000 Hz → energia → 1024+Hann+FFT → picos → tabela ±20 Hz → string → métrica
* Funções: `gerar_dtmf`, `espectro`, `decodificar_tom`, `segmentar`, `avaliar`
* NumPy/SciPy; notebook Colab; semente 42

**Slide 8 — Implementação (segmentação no real)**

* Mostrar `onda_real.png`
* Explicar por que apareceu o `?`: pancada ~62 Hz, 160 ms, passou no teste de energia e duração, sem checar se o espectro é DTMF
* Mencionar o estalo do microfone que, numa tomada anterior, zerou a detecção

**Slide 9 — Resultado: FFT da tecla 5**

* Figura `fft_tecla5.png` (bins 99 e 171)
* Nas 12 isoladas: bins observados = cálculo à mão; 12/12; erro médio 1,54 Hz

**Slide 10 — Resultado: sequência sintética**

* Figura `onda_sintetico.png`
* Decodificado `159*06#`; 7/7; erro 1,77 Hz

**Slide 11 — Tabela de métrica (antes × depois começa aqui)**

| Sinal | Decodificado | Acerto | Erro médio |
|---|---|---|---|
| 12 isoladas | `123456789*0#` | 12/12 | 1,54 Hz |
| Sequência sintética | `159*06#` | 7/7 | 1,77 Hz |
| Gravação real | `159*06#?` | **7/8 (87,5 %)** | 1,77 Hz |

Meta do real ≥ 6/7 → **atingida**.

**Slide 12 — Antes × depois: janela**

* Figura `janela_retangular_hann.png`
* Vazamento: retangular 2,21 % × Hann 0,0024 % (~30 dB a menos); acerto igual no sinal limpo

**Slide 13 — Antes × depois: ruído e real**

* Figura `acerto_snr.png`: só FFT aguenta até −10 dB; pipeline cai em 5 dB → elo fraco = segmentação
* Figuras `onda_real.png` + `fft_tecla5_real.png`: bins do real = sintético; diferença = tecla extra

**Slide 14 — Limitações (mínimo 2, justificadas)**

1. Resolução × duração (N=1024 precisa de ≥ 128 ms; norma aceita ~40 ms)
2. Limiar fixo de energia (estalo do microfone; pancada de 62 Hz → `?`)
3. Sem verificação de *twist*/norma ±1,5 %; Goertzel seria mais barato

**Slide 15 — Conclusão**

* Metas do sintético atingidas; real 7/8 com mesmos bins
* Hann reduz vazamento; segmentação é o elo fraco
* 1–2 referências (Oppenheim; ITU-T Q.23/Q.24; Harris 1978)

**Slide 16 — Obrigado / perguntas**

### 8.3 Frases prontas (colar no discurso)

* *“No sintético acertamos 7/7 com erro de 1,77 Hz, limitado pela resolução de 7,8 Hz.”*
* *“No real os bins foram idênticos aos do sintético: o celular gera as frequências quase nominais.”*
* *“A diferença foi uma pancada grave de 62 Hz que a segmentação aceitou como tecla: 7/8, ainda acima da meta de 6/7.”*
* *“Com ruído, a FFT sozinha aguenta até −10 dB; o pipeline completo cai em 5 dB — o limiar de energia falha antes da FFT.”*

### 8.4 Checklist da Yasmin

- [ ] Abrir o rascunho `.tex` (ou remontar no PowerPoint/Canva) seguindo a lista de slides 1–16
- [ ] Conferir nomes e matrículas no slide de título
- [ ] Incluir as figuras de `figuras/` (já listadas acima)
- [ ] Cronometrar o ensaio (15–20 min); ajustar se passar
- [ ] Compilar PDF no Overleaf (se usar Beamer) ou exportar PDF dos slides
- [ ] Nome do arquivo: `P3_Equipe6_DiscadorDTMF_slides.pdf`
- [ ] Combinar com o João o texto da gravação (slide 3) e com o Wanderson a explicação do `?` (slide 8)

---

## 9. Entregáveis e checklist

Nome dos arquivos: **`P3_Equipe6_DiscadorDTMF`**.

| Entregável | Arquivo | Status |
|---|---|---|
| Notebook Colab executável do início ao fim | `P3_Equipe6_DiscadorDTMF.ipynb` | ✅ executado com saídas (sintético + real) |
| Relatório (≤ 2 páginas + anexo) | `relatorio/P3_Equipe6_DiscadorDTMF.tex` | ✅ `.tex` pronto — **compilar no Overleaf** |
| Apresentação 15–20 min | `apresentacao/…_slides.tex` → PDF | ⏳ **Yasmin** (guia na seção 8) |

### Checklist final

- [x] `dados/real_original.wav`, `dados/real_8k.wav`, `dados/rotulos.csv` no repositório
- [x] Meta da gravação (≥ 6/7) verificada: 7/8 = 87,5 %
- [x] Textos do notebook (seções 9, 11, 12) atualizados com a gravação real
- [x] Notebook reexecutado do início ao fim, com `onda_real.png` e `fft_tecla5_real.png`
- [x] Macros e textos do real preenchidos no relatório `.tex`
- [x] Macros e figuras do real no rascunho dos slides
- [ ] PDF do relatório compilado no Overleaf
- [ ] Apresentação finalizada pela Yasmin (seção 8) e PDF gerado
- [ ] Notebook testado no Colab (*Executar tudo*)
- [ ] Ensaio da equipe e entrega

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
