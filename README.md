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
| Comparação antes × depois: janela retangular × Hann; sinal limpo × ruidoso (SNR); sintético × real | ✅ pronto (parte real aguarda a gravação) | notebook, seção 10 |
| Figuras (onda com cortes, FFT da tecla 5 com bins 99/171, 12 espectros, janelas, acerto × SNR) | ✅ prontas | `figuras/` |
| Leitura do WAV real por link, checagem de clipagem, reamostragem, avaliação e figuras do real | ✅ código pronto e testado com gravação simulada | notebook, seção 9 |
| Scripts para gravar/reamostrar e propor o gabarito | ✅ prontos | `scripts/gravar.py`, `scripts/rotular.py` |
| Relatório (LaTeX, 2 páginas + anexo) | ✅ escrito; ⏳ números do real a preencher | `relatorio/` |
| Apresentação (LaTeX Beamer, tema Metropolis) | ✅ escrita; ⏳ números/figuras do real a preencher | `apresentacao/` |
| **Gravação real `159*06#` + `rotulos.csv`** | ❌ **falta fazer** | `dados/` |

**Resultados já obtidos (sintético):**

| Sinal | Decodificado | Acerto | Erro médio |
|---|---|---|---|
| 12 teclas isoladas | `123456789*0#` | **12/12** | **1,54 Hz** |
| Sequência sintética | `159*06#` | **7/7** | **1,77 Hz** |
| Janela retangular × Hann | — | 12/12 nas duas | vazamento: 2,21 % × 0,0024 % (~30 dB a menos) |
| Ruído branco (10 realizações, semente 42) | — | só FFT: 100 % até −10 dB; pipeline: 100 % até 10 dB, 39 % em 5 dB, 0 % em 0 dB | — |

---

## 3. O que ainda falta: campos a preencher com dados reais

### 3.1 Arquivos que precisam existir (gravação)

| Arquivo | Conteúdo | Quem gera |
|---|---|---|
| `dados/real_original.wav` | gravação de `159*06#`, WAV PCM 16 bits, mono, taxa do microfone (44,1/48 kHz), **sem clipagem** | `scripts/gravar.py` |
| `dados/real_8k.wav` | a mesma gravação reamostrada para 8000 Hz | `scripts/gravar.py` (o notebook também gera) |
| `dados/rotulos.csv` | gabarito `tecla,inicio,fim` em **amostras a 8000 Hz**, conferido à mão | `scripts/rotular.py` + conferência manual |

### 3.2 Notebook (`P3_Equipe6_DiscadorDTMF.ipynb`, seção 9)

Os links já estão preenchidos e apontam para este repositório:

```python
REPO_RAW = "https://raw.githubusercontent.com/JoaoLago10/P3_Equipe6_DiscadorDTMF/main/dados"
URL_WAV_REAL = f"{REPO_RAW}/real_original.wav"
URL_ROTULOS = f"{REPO_RAW}/rotulos.csv"
```

Basta **subir os arquivos com esses nomes exatos** em `dados/` e **reexecutar o notebook inteiro** (as saídas
salvas são as que o professor verá). Enquanto não existirem, a seção 9 só mostra um aviso.

### 3.3 Macros no relatório (`relatorio/P3_Equipe6_DiscadorDTMF.tex`, topo do arquivo)

| Macro | O que colocar | De onde tirar |
|---|---|---|
| `\taxaReal` | taxa original do microfone, ex.: `48000` | saída da seção 9 do notebook ("Gravação: ... Hz") |
| `\picoReal` | pico em dBFS, ex.: `-5,0` | saída da seção 9 ("Pico = ... dBFS") |
| `\stringReal` | string decodificada, ex.: `\texttt{159*06\#}` | seção 9 / tabela de resumo (10.3) |
| `\acertoReal` | ex.: `7/7` | tabela de resumo (10.3) |
| `\erroReal` | erro médio em Hz, ex.: `4,85` | tabela de resumo (10.3) |

Atenção: no LaTeX `#` vira `\#` e o separador decimal é vírgula.

### 3.4 Macros e figuras na apresentação (`apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex`)

* Mesmas macros: `\taxaReal`, `\stringReal`, `\acertoReal`, `\erroReal`.
* No slide **"Antes × depois (3): sintético × real"**, descomentar as duas linhas
  `\includegraphics{onda_real.png}` e `\includegraphics{fft_tecla5_real.png}` (o notebook gera essas figuras
  em `figuras/` quando a gravação existe).

### 3.5 Texto que deve ser revisto após a gravação

* Relatório, seção "Sinais": confirmar a descrição de como a gravação foi feita (celular usado, distância,
  Audacity, etc.) — ajustar se for diferente.
* Notebook, seção 9 (markdown "Como foi obtido") e seção 12 (Conclusão): ajustar ao que de fato ocorreu.
* Relatório/slides, "Antes × depois (3)": comentar a diferença entre real e sintético com os números reais
  (ex.: erro maior por causa do desvio de frequência do celular, ruído, eco).

---

## 4. Estrutura do repositório

```
P3_Equipe6_DiscadorDTMF.ipynb        notebook principal (Colab), já executado com saídas
dados/
  sintetico_isoladas.wav/.csv        12 teclas isoladas + gabarito
  sintetico_sequencia.wav/.csv       159*06# sintético + gabarito
  resumo_resultados.csv              tabela de resumo gerada pelo notebook
  (real_original.wav, real_8k.wav, rotulos.csv)   <- A GRAVAR
figuras/                             PNGs gerados pelo notebook (usados no LaTeX)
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

**Material:** um celular com som do teclado de discagem ligado (Android: *Configurações → Sons → Tons do
teclado*, de preferência duração "Longo"; iPhone: fora do modo silencioso) e um computador com microfone.
Ambiente silencioso.

### Opção A — com o script (recomendada)

```bash
source .venv/bin/activate
python scripts/gravar.py --duracao 10
```

O script conta 3-2-1 e grava. Durante a gravação:

1. **Fique pelo menos 1 s em silêncio** (o primeiro 0,5 s mede o ruído e define o limiar).
2. No discador do celular, a ~20–30 cm do microfone, digite **1 5 9 \* 0 6 #**, segurando cada tecla
   **~0,4 s** e pausando **~0,2 s** entre elas. **Não aperte "ligar".**
3. Espere o fim da gravação em silêncio.

Ele mostra o pico (dBFS) e avisa se **clipou** — nesse caso afaste o celular / baixe o volume e **refaça a
tomada**. Salva `dados/real_original.wav` e `dados/real_8k.wav`.
(No macOS, o Terminal precisa de permissão de microfone em *Ajustes → Privacidade → Microfone*.)

### Opção B — com o Audacity

1. Projeto em 48000 Hz, mono; gravar como acima; *Exibir → Mostrar clipagem* para conferir.
2. *Arquivo → Exportar → WAV, PCM 16 bits*.
3. `python scripts/gravar.py --entrada minha_gravacao.wav` (checa clipagem e reamostra).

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
| **João Guilherme** | WAV da sequência, versão a 8000 Hz e `rotulos.csv` | scripts `gravar.py` e `rotular.py`; leitura/reamostragem no notebook | **Gravar** `159*06#` (seção 6), conferir clipagem, gerar `real_8k.wav`, **conferir à mão** o `rotulos.csv`, subir os 3 arquivos em `dados/` (nomes exatos) e reexecutar o notebook |
| **Luis Eduardo** | `gerar_dtmf`, as 12 teclas isoladas, a sequência e o CSV | notebook seção 4; `dados/sintetico_*` | Revisar o código/comentários da seção 4; estar pronto para explicar o gerador na apresentação (slide "Sinais") |
| **Luis Guilherme** | FFT nas duas faixas; nas 12 teclas, o bin observado fecha com a tabela | notebook seção 5 (+ `assert` dos bins); figura `espectro_12_teclas.png` | Revisar a seção 5 e o cálculo à mão (seção 3 / anexo); quando houver gravação, verificar os bins observados no real (tabela da seção 9) e comentar desvios |
| **Wanderson** | Corte pela energia e a string dos dois áudios, com tolerância de 20 Hz | notebook seção 6 e 8; figura `onda_sintetico.png` | Quando houver gravação, conferir se a segmentação acha exatamente 7 trechos no real (figura `onda_real.png`); se não achar, investigar (ruído no início, tom curto, eco) e documentar |
| **Yasmin** | Acerto, erro em Hz, figura da onda com os cortes e FFT da tecla 5 com bins 99 e 171 | notebook seções 7, 10; figuras `fft_tecla5.png`, `janela_retangular_hann.png`, `acerto_snr.png`; tabela de resumo | Após a gravação: preencher as macros do **relatório** e dos **slides** (seções 3.3/3.4), descomentar as figuras reais nos slides, compilar os PDFs no Overleaf |
| **Todos** | Revisão e entrega (05/12) | — | Revisar textos (relatório ≤ 2 páginas de texto), ensaiar a apresentação seguindo o roteiro, conferir identificação (equipe, projeto, nomes, matrículas) nas primeiras páginas |

---

## 8. Ordem de execução (quem faz o quê, e quando)

**A ordem importa.** Quase tudo o que falta depende da **gravação real do João**. As revisões do Luis
Eduardo e do Luis Guilherme não dependem de ninguém e podem começar já, em paralelo.

```mermaid
flowchart TD
    J0["Todos: aceitar o convite de colaborador"] --> J1["João: gravar, gerar gabarito, subir dados"]
    LE["Luis Eduardo: revisar gerador e slide Sinais"]
    LG["Luis Guilherme: revisar FFT e cálculo à mão"]
    J1 --> W["Wanderson: reexecutar notebook e validar segmentação no real"]
    W --> LG2["Luis Guilherme: conferir bins no real"]
    W --> Y["Yasmin: preencher macros e compilar PDFs"]
    LG2 --> Y
    LE --> T["Todos: revisão final e ensaio"]
    LG --> T
    Y --> T
```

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

**João Guilherme — gravação (tarefa crítica: comece primeiro)**

1. Seguir a [seção 6](#6-como-gravar-o-sinal-real-passo-a-passo): `python scripts/gravar.py --duracao 10`,
   regravar se clipar, `python scripts/rotular.py` (precisa achar **7 trechos**), conferir o `rotulos.csv`
   no Audacity em "amostras".
2. Subir os 3 arquivos (`real_original.wav`, `real_8k.wav`, `rotulos.csv`) com `git add/commit/push`.
3. Avisar no grupo e **anotar para a Yasmin**: celular usado, distância do microfone, se gravou pelo script
   ou pelo Audacity.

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

### Etapa 2 — Wanderson (depois do push do João)

1. `git pull` (ou clonar, [seção 5.2](#52-localmente)).
2. Reexecutar e salvar as saídas:
   ```bash
   source .venv/bin/activate
   jupyter nbconvert --to notebook --execute --inplace P3_Equipe6_DiscadorDTMF.ipynb
   ```
3. Conferir na seção 9 do notebook: **7 trechos** encontrados, cortes de `figuras/onda_real.png` alinhados
   com o gabarito, meta ≥ 6/7 atingida.
4. Se não achar 7 trechos, descobrir a causa (barulho no primeiro 0,5 s, tom com menos de 150 ms, eco que
   emenda dois tons) e **pedir nova tomada ao João** — não alterar os parâmetros do briefing.
5. Subir o resultado:
   ```bash
   git add P3_Equipe6_DiscadorDTMF.ipynb figuras/ dados/
   git commit -m "Executa notebook com a gravação real"
   git push
   ```
6. Passar para a Yasmin e o Luis Guilherme: **taxa original, pico (dBFS), string decodificada, acerto e erro médio**
   (saída da seção 9 e tabela de resumo da seção 10.3 do notebook).

### Etapa 3 — depois do Wanderson

**Luis Guilherme — conferir os bins no real (15 min)**

1. `git pull`; ver a tabela da seção 9 e `figuras/fft_tecla5_real.png`.
2. Comparar os bins do real com os do sintético (é normal cair ±1 bin: o celular não gera exatamente a
   frequência nominal).
3. Escrever 2–3 frases sobre a diferença e mandar para a Yasmin.

**Yasmin — relatório e slides**

1. `git pull`.
2. Preencher as macros do relatório e dos slides ([seções 3.3 e 3.4](#33-macros-no-relatório-relatoriop3_equipe6_discadordtmftex-topo-do-arquivo)).
   Exemplo (use os números reais do Wanderson):
   ```latex
   \newcommand{\taxaReal}{48000}
   \newcommand{\picoReal}{-5,0}
   \newcommand{\stringReal}{\texttt{159*06\#}}
   \newcommand{\acertoReal}{7/7}
   \newcommand{\erroReal}{4,85}
   ```
3. Nos slides, descomentar as duas linhas `\includegraphics` do slide "sintético × real".
4. Ajustar o parágrafo "Sinais" do relatório com as anotações do João e o item "Antes × depois (c)" com as
   frases do Luis Guilherme.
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

> Se a gravação atrasar, todos ficam travados a partir da etapa 2.

---

## 9. Entregáveis e prazos

Nome dos arquivos: **`P3_Equipe6_DiscadorDTMF`**.

| Entregável | Arquivo | Status |
|---|---|---|
| Notebook Colab executável do início ao fim, com sinais por link e semente fixa | `P3_Equipe6_DiscadorDTMF.ipynb` | ⏳ falta a parte real |
| Relatório PDF (≤ 2 páginas de texto + anexo do cálculo à mão) | `relatorio/P3_Equipe6_DiscadorDTMF.tex` → PDF | ⏳ macros do real + compilar |
| Apresentação (roteiro: problema e sinais; teoria; cálculo à mão; implementação; resultados e métrica; limitações e conclusão) | `apresentacao/P3_Equipe6_DiscadorDTMF_slides.tex` → PDF | ⏳ macros/figuras do real + compilar |

Cronograma do briefing: 29/11 gerador e FFT ✅ · 01/12 gravação e gabarito ❌ · 02/12 segmentação ✅ ·
03/12 decodificação dos dois áudios (sintético ✅, real ❌) · 04/12 métricas e figuras ✅ (real ❌) ·
**05/12 revisão e entrega**.

### Checklist final

- [ ] `dados/real_original.wav`, `dados/real_8k.wav`, `dados/rotulos.csv` no repositório
- [ ] Notebook reexecutado do início ao fim (saídas salvas) e testado no Colab
- [ ] Meta da gravação (≥ 6/7) verificada na tabela de resumo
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
* **Teste do caminho real:** o código da seção 9 foi testado com uma gravação **simulada** a 48 kHz (ruído,
  harmônico, frequências 0,4 % fora do nominal, durações variáveis): resultado 7/7, erro 4,85 Hz. Esse
  arquivo de teste **não** está no repositório — a gravação real precisa ser feita pela equipe.
* **Semente fixa:** `SEMENTE = 42` (único passo aleatório: ruído da seção 10.2).
