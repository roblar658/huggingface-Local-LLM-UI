# Hugging Face Local Assistant

En Windows-applikasjon i Rust for utforsking, nedlasting og lokal kjøring av moderne GGUF-språkmodeller — inkludert **Google Gemma 4** (E2B, E4B, 12B, 26B-A4B MoE og 31B), **Gemma 3**, **Qwen 3 / 3.5**, **DeepSeek-R1**, **Llama 3.2/3.1** og **Phi-4** — med en egenutviklet hybrid GPU- og CPU-inferensmotor (70 CUDA Driver API PTX-kjerner med DP4A `Q8_1`, CUDA Graphs, Parallell Split-FFN, GPU MoE, GPU Top-K hurtigsampling og 4-raders AVX2/FMA/F16C SIMD), minnekartlegging, Prefix KV-Cache gjenbruk og dynamisk ressursstyring.

<img width="959" height="562" alt="image" src="https://github.com/user-attachments/assets/ef508b6a-1fc8-4662-aa68-fac10bbd8838" />
<img width="959" height="562" alt="image" src="https://github.com/user-attachments/assets/d56d255f-6054-45f5-85de-0c00027449f0" />
<img width="959" height="563" alt="image" src="https://github.com/user-attachments/assets/4120b1a6-7e16-467d-adf5-e209c05e2533" />




---

## Oversikt

Applikasjonen tilbyr et komplett miljø for å finne, vurdere og kjøre åpne språkmodeller lokalt på Windows. Løsningen inkluderer maskinvareanalyse via Windows DXGI og NVIDIA NVML, integrasjon mot Hugging Face Hub API, automatisk nedlasting av vekter og tokenizere, samt en egenutviklet hybrid GPU/CPU-inferensmotor med dynamisk ressursregulering implementert direkte i Rust.

---

## Funksjonalitet og arkitektur

### 1. Maskinvareanalyse og dynamisk ressursstyring (`ResourceGovernor`)
- Registrerer CPU-arkitektur, antall logiske kjerner, totalt og ledig systemminne (RAM) samt tilgjengelig sidevekslingsfil via Win32 `GlobalMemoryStatusEx`.
- Identifiserer dedikert GPU-videominne (VRAM), sanntids GPU-last, VRAM-bruk og GPU-temperatur via Windows DXGI (`IDXGIFactory1`) og NVIDIA Management Library (`nvml.dll`).
- **Trygg sub-maksimal ressursbruk (GPU og CPU)**:
  - **VRAM-sikkerhetsmargin**: Ved modellinnlasting reserveres alltid minst 1,2–1,6 GB som fri margin slik at Windows Desktop Window Manager (DWM), brukergrensesnittet og andre åpne programmer aldri går tomme for videominne.
  - **Dynamisk GPU- og CPU-skalering**: Under normal drift reguleres antall samtidige CUDA thread-blocks på GPU og aktive `rayon`-arbeidstråder på CPU (~75 % av logiske kjerner med `THREAD_PRIORITY_BELOW_NORMAL`) slik at maskinen yter maksimalt innenfor trygge rammer.
- **Fokusbevisst skalering ved programbytte (`Alt+Tab`)**: Når applikasjonsvinduet mister fokus, skaleres både GPU-grid-størrelse, aktive CPU-tråder og UI-oppdateringsfrekvens automatisk ned for å gi full prioritet til det aktive programmet, og skaleres opp igjen når brukeren vender tilbake.
- **Automatisk håndtering av lavt minne og overbelastning**: Ved lavt tilgjengelig RAM/VRAM eller høy GPU-temperatur reduseres ressursbruken dynamisk med korte, avbrytbare mikropauser for å gi systemet pusterom uten at genereringen henger seg opp eller forårsaker sidefeil i minnekartlagte vekter.

### 2. Hugging Face Hub-integrasjon
- Søk og filtrering i åpne GGUF-modeller via Hugging Face REST API (Topp 120 + direkte live-søk, inkludert `any-to-any` og `image-text-to-text`-modeller som Google Gemma 4).
- Kuratert bibliotek med nyeste modeller: **Google Gemma 4** (E2B, E4B, 12B, 26B-A4B MoE, 31B — Unsloth, Google QAT og ggml-org), **Gemma 3**, **Qwen 3 / 3.5**, **Phi-4**, **DeepSeek-R1**, **Llama 3.2 / 3.1**, **Mistral** og **SmolLM2**.
- Automatisk filtrering av `mmproj`- og `mtp-`-filer samt visning av eksakt filstørrelse i GB og anbefalt kvantisering (`UD-Q4_K_M`, `Q4_K_M`, `Q4_0`, `IQ4_XS`, `MXFP4`, m.fl.).
- Valgfritt Hugging Face-token (`HF_TOKEN` eller direkte i GUI) for modeller med lisenskrav.

### 3. Nedlasting og tokenisering
- **Atomisk og gjenopptakbar nedlasting**: Laster ned til `.part`-fil med HTTP `Range`-gjenopptakelse og avbryt-knapp, slik at avbrutte nedlastinger aldri gir ødelagte GGUF-filer.
- **Modellspesifikk tokenizer-oppløsning + innebygd GGUF-fallback**: Leser `general.base_model.0.repo_url` og `general.architecture` direkte fra GGUF-headeren og lagrer hver modells tokenizer separat under `models/tokenizers/`. Ved frakoblet bruk bygges en komplett tokenizer automatisk direkte fra GGUF-filens innebygde ordliste!

### 4. Egenutviklet GPU- og CPU-inferensmotor
- **Direkte GPU-akselerasjon via CUDA Driver API (`nvcuda.dll`), CUDA Graphs, Pinned Async DMA og 70 PTX-kjerner**:
  - Super-fusjonerte 32-lane warp-kooperative `__dp4a` `Q8_1`-kjerner (`Q4_0`, `Q4_K`, `Q6_K`, `Q5_K`, `Q5_1`, `Q5_0`, `Q4_1`, `Q8_0`, `MXFP4`, `IQ4_XS`, m.fl.), 1-kall CUDA Graph-avspilling, null-sync GPU MoE, GPU-resident PLE, `CUevent`-overlappet **Parallell Split-FFN** (GPU+CPU samtidig på alle Dense-lag), rad-delt output-hode og 1-rundturs GPU Top-K hurtigsampling.
  - Dedikert ikke-blokkerende CUDA-stream med page-locked pinned host-buffere (`cuMemHostAlloc` + `cuMemcpy*Async`) og skalert GPU-grid for maksimal utskriftshastighet (`tok/s`).
  - Smart VRAM-allokering (opptil 80 % VRAM med trygg sikkerhetsmargin) slik at bl.a. **Gemma 4 E2B**, **E4B** og **12B QAT Q4_0** kjører 100 % på 8 GB GPU med CUDA Graphs, og **Gemma 4 26B-A4B MoE** fordeler eksperter jevnt over alle 30 lag med GPU+CPU-overlapp.
- **Ekte 4-raders AVX2 + FMA + F16C CPU-kjerner og FP16 KV-cache**: Full SIMD-vektorisering for alle kvantiseringsformater, 4-veis/2-veis FP16 GQA-attention, forhåndsberegnet AVX2 RoPE og lat FP16 KV-cache (halvert RAM-forbruk uten OOM på 16 GB RAM).
- **Prefix KV-Cache Gjenbruk & Gemma 4 KV-Shared Prefill Pruning**:
  - Gjenbruker eksisterende KV-cache på tvers av samtale-turer slik at oppfølgingsspørsmål starter utskrift umiddelbart.
  - På Gemma 4 E2B/E4B (med 20 delte KV-lag) beskjæres ikke-siste tokens før de delte lagene under prefill — over **2x raskere Time-To-First-Token (TTFT)**.
- **Støttede modellarkitekturer**:
  - `gemma4`: Komplett støtte for **Google Gemma 4** (E2B, E4B med Per-Layer Embeddings + KV-deling, 12B, 26B-A4B MoE med 128 eksperter/top-8, og 31B Dense), inkl. dual head-dim (256/512), dual RoPE + proportional `rope_freqs`, uvektet V-RMSNorm, `V=K` alternative attention, GeGLU, `layer_output_scale`, `final_logit_softcapping` og native `<|turn>` / `<|think|>` / `<|channel>thought`-mal.
  - `qwen35`: Hybridarkitektur med Gated DeltaNet SSM + Full Attention og ubegrenset dynamisk RoPE.
  - Moderne Standard Transformer: **Gemma 2 / Gemma 3** (GeGLU, SWA, post-norms, softcap), **Qwen 3 / 2.5** (Q/K RMSNorm), **Llama 3.2 / 3.1** (korrekt interleaved NORM RoPE), **Phi-3 / Phi-4** (fusjonert QKV), **Mistral**, **DeepSeek-R1** og **SmolLM2**.
- **Sampling, stabilitet og sanntids telemetri**: Temperatur, Top-K, Top-P, Min-P og repetisjonsstraff, panikk-sikrede bakgrunnstråder (`catch_unwind`), giftfri muteks-håndtering, 60 Hz UI-strømming og sanntids visning av `tok/s` og `TTFT`.

### 5. Brukergrensesnitt
- **Grafisk grensesnitt (GUI)**: Bygget med `eframe` og `egui`.
  - **100 % ikke-blokkerende trådmodell**: Hovedtråden benytter `try_lock()` og asynkrone kanaler slik at brukergrensesnittet holder jevn 60 FPS og aldri fryser under krevende inferens.
  - **Animert timeglass**: Under ventetid (prefill og generering) vises et animert timeglass i prompt-feltet, i chat-visningen og i statuslinjen nederst.
  - Topp-panel med sanntidsoversikt over maskinvare, aktiv ressursmodus, mengde modellvekter i GPU VRAM, GPU-last (%), GPU-temperatur, aktive CPU-tråder og tilgjengelig systemminne.
  - Modellutforsker med hurtigfiltre, direkte live-søk og sanntids fargekoding.
  - Lokal filoversikt med status for nedlastede vekter og tokenizere.
  - Dedikert fane for vurdering, justering og forhåndsgodkjenning av systeminstruksjoner (System Prompt).
  - Samtalepanel med høykontrast-tekst, justerbare inferensparametere og avbryt-funksjon.
  - Samtalekontekst med støtte for fler-stegs samtaler formatert kronologisk med `[bruker]` og `[AI]` adskilt med mellomrom, samt tilhørende tolkningsinstruks i System Prompt.
  - **Integrert OCR Strata (`ocr_strata_trainer`) og bildevedlegg i prompt**:
    - Mulighet for å lime inn flere bilder direkte inn i promptfeltet (via utklippstavle med `Ctrl+V`, skjermklipp via `Win+Shift+S`, dra-og-slipp, eller eksplisitt knapp).
    - Hvert vedlagte bilde vises som et miniatyrbilde (thumbnail) med knapp for fjerning og redigering av utlest OCR-tekst.
    - Bruker utelukkende den egenutviklede 2D ResNet-CNN + Transformer-modellen (`ocr_strata_trainer`, Iterasjon 7 `6×96` 8,02M — 93,30 % test EM, 0,73 % CER, `best_model.pt`) via varm bakgrunnsprosess med støtte for norsk/engelsk ren tekst, alle 55 greske symboler, rik blandet tekst+matematikk+gresk, 2D-matematikk, automatisk omforming av tabeller til ASCII-tabeller og rammer/kodekort til ASCII-ruter, avkrysningsbokser (`[ ]`/`[x]`) og `[COPY]`-ikoner (dokumentmodus med beam search, hurtig greedy-modus og enkeltlinje-/formelmodus).
  - **Tilstandsbasert automatisk selvvurdering og fortsettelse (Auto-vurder og fortsett)**:
    - Dersom genereringen treffer token-grensen midt i en setning, fullføres den påbegynte setningen sømløst direkte fra eksisterende token-posisjon.
    - Deretter gjenbrukes eksisterende KV-cache og SSM-tilstand til å raskt vurdere om svaret er fullstendig og godt nok uten å måtte prosessere hele samtalen på nytt. Hvis svaret er ufullstendig, fortsetter modellen automatisk inntil svaret er komplett.
  - Egen funksjon for øyeblikkelig nullstilling av samtalelogg (Reset chat).
- **Kommandolinjegrensesnitt (CLI)**: Støtte for ren terminalbasert interaksjon via flagget `--cli` med støtte for samtalehistorikk og `reset`-kommando.

---

## Systemkrav

- Operativsystem: Windows 10 eller Windows 11 (64-bit x86_64)
- Prosessor: x86_64-prosessor med støtte for AVX2 og FMA instruksjonssett
- Grafikkort (valgfritt, anbefalt): NVIDIA GPU med CUDA Driver API (`nvcuda.dll`) for maskinvareakselerert GGUF-inferens i VRAM
- Kompilator: Rust 1.75 eller nyere (ved kompilering fra kildekode)

---

## Kompilering og oppstart

### Kompilering (Release)
```powershell
cargo build --release
```

### Starte grafisk grensesnitt (GUI)
Kjør enten batch-skriptet eller PowerShell direkte:
```cmd
run.bat
```
eller
```powershell
.\run.ps1
```

### Starte kommandolinjegrensesnitt (CLI)
```cmd
run-cli.bat
```
eller
```powershell
.\run-cli.ps1
```

### Bygge Windows MSI-installasjonspakke
For å bygge en frittstående Windows MSI-installasjonspakke (`HuggingFaceLocalAssistant.msi`), kjør enten batch-skriptet eller PowerShell:
```cmd
build_msi.bat
```
eller
```powershell
powershell -ExecutionPolicy Bypass -File installer\build_msi.ps1
```
Installasjonspakken oppretter automatisk snarveier på skrivebordet og i Start-menyen, installerer applikasjonen og nødvendige biblioteker i `Program Files`, og gir en ren avinstallasjonsmulighet via Windows *Legg til eller fjern programmer*.

---

## Prosjektstruktur

```
docs/
  ARCHITECTURE.md     Komplett arkitekturspesifikasjon med diagrammer
installer/
  Package.wxs         WiX Toolset v4 definisjon for MSI-installasjonspakken
  License.rtf         Sluttbrukeravtale (EULA) for installasjonsveiviseren
  build_msi.ps1       Byggescript for release-kompilering og MSI-pakking
src/
  main.rs             Inngangspunkt for applikasjonen (velger GUI eller CLI)
  ui.rs               Grafisk brukergrensesnitt implementert med egui/eframe (inkl. tok/s & Gemma 4 tenkemodus)
  gpu.rs              CUDA Driver API (nvcuda.dll) Pinned Async DMA + 19 PTX-kjerner og NVML-telemetri
  gguf_kernels.cu     CUDA-kildekode for alle 19 kvantiserte GEMV/GEMM- og GeGLU/SwiGLU-kjerner
  gguf_kernels.ptx    Forhåndskompilerte CUDA PTX-kjerner (sm_75)
  gemma4.rs           Dedikert Google Gemma 4-motor (E2B/E4B PLE, KV-deling, SWA, 26B-A4B MoE, 31B)
  chat_template.rs    Modellspesifikke chat-maler (Gemma 4/3/2, Llama 3, ChatML, Phi-4, Mistral) & innebygd GGUF-tokenizer
  inference.rs        GGUF-parser, Win32 mmap, 18 kvantiseringsformater, AVX2+FMA SIMD, Qwen3.5/Standard-motor, Prefix KV-cache
  ocr.rs              OCR Strata-integrasjon (varm PyTorch-daemon) og utklippstavlehåndtering
  hardware.rs         Maskinvaredeteksjon via Windows DXGI/NVML og dynamisk ressursstyring (ResourceGovernor)
  hf_client.rs        Klient mot Hugging Face Hub API med Gemma 4-katalog, filstørrelser og token-støtte
  recommender.rs      Beregning av minnebehov (inkl. E2B/E4B PLE og MoE) og maskinvarekompatibilitet
  downloader.rs       Atomisk, gjenopptakbar nedlasting (.part/Range) og per-modell tokenizer-oppløser
tools/
  ocr_strata_server.py       Varm JSON-lines daemon og CLI for OCR Strata + utklippstavle/thumbnails
  ocr_strata/                Integrert 2D CNN + Transformer inferenspakke og checkpoints/best_model.pt
```
