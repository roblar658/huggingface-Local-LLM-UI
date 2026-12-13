# Hugging Face Local Assistant

En Windows-applikasjon i Rust for utforsking, nedlasting og lokal kjøring av moderne GGUF-språkmodeller — inkludert **Google Gemma 4** (E2B, E4B, 12B, 26B-A4B MoE og 31B), **Gemma 3**, **Qwen 3 / 3.5**, **DeepSeek-R1**, **Llama 3.2/3.1** og **Phi-4** — med en egenutviklet hybrid GPU- og CPU-inferensmotor (19 CUDA Driver API PTX-kjerner med pinned async DMA og AVX2/FMA SIMD), minnekartlegging, Prefix KV-Cache gjenbruk og dynamisk ressursstyring.
<img width="955" height="524" alt="image" src="https://github.com/user-attachments/assets/22db2ff2-9ec5-4dda-b34f-a51a0649bf63" />
<img width="956" height="533" alt="image" src="https://github.com/user-attachments/assets/4f94dae6-9173-4d60-b359-f49551d5b650" />
<img width="957" height="545" alt="image" src="https://github.com/user-attachments/assets/921df855-9dfc-40ee-9b9a-735c6f3c4573" />
<img width="956" height="539" alt="image" src="https://github.com/user-attachments/assets/2c9e66d1-6070-45bc-a674-45c5f1725e20" />
<img width="950" height="543" alt="image" src="https://github.com/user-attachments/assets/a1a452cd-6644-4281-86fe-008c4cd65551" />
<img width="959" height="542" alt="image" src="https://github.com/user-attachments/assets/e29af3ef-d758-4f42-a0ac-2549dc08b4c8" />


---

## Oversikt

Applikasjonen tilbyr et komplett miljø for å finne, vurdere og kjøre åpne språkmodeller lokalt på Windows. Løsningen inkluderer maskinvareanalyse via Windows DXGI og NVIDIA NVML, integrasjon mot Hugging Face Hub API, automatisk nedlasting av vekter og tokenizere, samt en egenutviklet hybrid GPU/CPU-inferensmotor med dynamisk ressursregulering implementert direkte i Rust.

---

## Arkitektur og kommunikasjonsflyt

### 1. Overordnet systemarkitektur

Systemet er organisert i uavhengige, asynkrone lag som sikrer høy ytelse, lav latens og fullstendig separasjon mellom brukergrensesnitt og regnekrevende matriseoperasjoner.

```mermaid
flowchart TD
    subgraph UI["Brukergrensesnitt"]
        GUI["Windows GUI (eframe / egui)"]
        CLI["CLI-grensesnitt (Terminal)"]
        EventLoop["Ikke-blokkerende Event-Loop (60 FPS, try_lock)"]
        Hourglass["Animert timeglass-indikator"]
    end

    subgraph Telemetry["Maskinvareovervåking og ressursstyring"]
        DXGI["Windows DXGI (GPU-deteksjon)"]
        NVML["NVIDIA NVML (VRAM, Last %, Temp °C)"]
        WinMem["Win32 GlobalMemoryStatusEx (RAM og Paging)"]
        Gov["ResourceGovernor (Rayon trådpooler og prioritering)"]
    end

    subgraph Catalog["Modellkatalog og Hugging Face Hub"]
        CuratedList["Kuratert bibliotek (30+ modeller fra 0.1B til 70B)"]
        HFHubApi["Hugging Face REST API (Topp 120 + Live-søk)"]
        Recommender["Recommender og FitLevel (Full GPU / Partiell / For stor)"]
        Downloader["Downloader (SHA-256 og fremdrift)"]
        TokResolver["Tokenizer Resolver (Automatisk oppslag)"]
    end

    subgraph Preproc["Multimodal bilde- og tekstbehandling"]
        Clipboard["Utklippstavle / Skjermklipp (Ctrl+V / Win+Shift+S)"]
        Upscaler["2x Bikubisk oppskalering og kontrast"]
        OCR["RapidOCR / Windows Media OCR"]
        TrapCorrection["Gjenoppretting av seriftall (f.eks. '100' vs 'ioo')"]
        PromptBuilder["Sammensatt prompt (Bilder + Kontekst + Instruksjon)"]
    end

    subgraph Engine["Egenutviklet hybrid GPU/CPU inferensmotor"]
        Mmap["Zero-Copy Win32 MapViewOfFile (.gguf)"]
        Parser["GGUF Parser (Metadata, Tensordata)"]
        DynamicPlanner["Dynamisk lagplanlegger (VRAM-margin og flyt)"]
        CUDA_PTX["CUDA Driver API (nvcuda.dll) PTX-kjerner"]
        CPU_AVX["CPU AVX2+FMA SIMD (Rayon trådpool)"]
        ModelArch["Modellarkitekturer (Gemma 4 PLE/MoE/SWA, Gemma 2/3, Qwen 3/3.5, Llama 3, Phi-4)"]
        Sampler["Sampler (Temperatur, Top-P, Repetisjonssperre)"]
        AutoEval["Auto-vurder og fortsett (Gjenbruk av KV-cache)"]
    end

    GUI --> EventLoop
    CLI --> Engine
    EventLoop --> Telemetry
    Telemetry --> Gov
    Gov --> DXGI
    Gov --> NVML
    Gov --> WinMem

    EventLoop --> Catalog
    Catalog --> HFHubApi
    Catalog --> CuratedList
    HFHubApi --> Recommender
    Recommender --> Downloader
    Downloader --> TokResolver
    Downloader --> Mmap

    EventLoop --> Preproc
    Clipboard --> Upscaler
    Upscaler --> OCR
    OCR --> TrapCorrection
    TrapCorrection --> PromptBuilder
    PromptBuilder --> Engine

    Mmap --> Parser
    Parser --> DynamicPlanner
    DynamicPlanner -->|GPU-lag| CUDA_PTX
    DynamicPlanner -->|CPU-lag| CPU_AVX
    CUDA_PTX --> ModelArch
    CPU_AVX --> ModelArch
    ModelArch --> Sampler
    Sampler --> AutoEval
    AutoEval -.->|Strømmer tokens| EventLoop
    EventLoop -.-> Hourglass
```

---

### 2. Tråd- og kommunikasjonsarkitektur (Sekvens)

Under inferens arbeider bakgrunnstråden og inferensmotoren i en egen tråd uten å blokkere Windows-hovedtråden. GUI-tråden leser modell- og hybridstatus via `try_lock()`, og tokens strømmes umiddelbart over en asynkron kanal.

```mermaid
sequenceDiagram
    autonumber
    actor Bruker as Bruker
    participant UI as GUI-tråd (eframe/egui)
    participant Channel as mpsc::channel (AppEvent)
    participant Worker as Bakgrunnstråd (thread::spawn)
    participant Engine as Inferensmotor (LocalLlm)
    participant Hardware as Maskinvare (NVML/DXGI)

    Bruker->>UI: Skriver melding / limer inn bilde (Ctrl+V) og trykker Send
    UI->>UI: Viser animert timeglass og oppretter melding i logg
    UI->>Worker: Starter asynkron oppgave (thread::spawn)
    
    opt Bilde vedlagt
        Worker->>Worker: 2x Bikubisk oppskalering og OCR-prosessering
        Worker->>Worker: Korrigerer seriftall (f.eks. 'ioo' -> '100')
        Worker->>Channel: Send CompositePromptReady
        Channel-->>UI: Oppdaterer promptvisning i chatlogg
    end

    Worker->>Engine: Låser modellmuteks (guard = llm.lock())
    
    loop Prefill og token-generering
        Worker->>Hardware: Henter hurtigbufret telemetri (sample_cached 150ms)
        opt Hvert 4. sekund
            Worker->>Engine: dynamically_adjust_placement(snap)
        end
        Worker->>Engine: forward(&[token], pos) (PTX på GPU / AVX2 på CPU)
        Engine-->>Worker: Neste token generert
        Worker->>Channel: Send AppEvent::InferenceToken(token)
        Worker->>UI: ctx.request_repaint() (vekker UI-tråden)
        
        Note over UI: UI-tråd kaller try_lock() (ikke-blokkerende)<br/>Tegner 60 FPS og animerer timeglass<br/>Null frys under generering
        Channel-->>UI: try_recv() henter token og oppdaterer tekst
    end

    opt Auto-vurder og fortsett
        Worker->>Engine: evaluate_and_continue (gjenbruker KV-cache)
        Worker->>Channel: Send resterende tokens
        Channel-->>UI: Oppdaterer chat
    end

    Worker->>Channel: Send AppEvent::InferenceFinished
    Worker-->>Engine: Frigjør modellmuteks (drop guard)
    Channel-->>UI: Status = Ferdig, fjerner timeglass
    UI-->>Bruker: Komplett svar synlig og klar for ny prompt
```

---

### 3. Hybrid GPU/CPU-fordeling og dynamisk VRAM-håndtering

Når en modell overstiger dedikert GPU-minne, fordeler motoren lagene sømløst mellom GPU VRAM og system-RAM. Underveis overvåkes VRAM-forbruk med en 4-sekunders hysterese-cooldown for å forhindre unødig PCIe-overføring.

```mermaid
flowchart TD
    subgraph Storage["Disk / Lagring"]
        DiskFile["GGUF-modellfil på disk (f.eks. 9B / 14B / 32B)"]
    end

    subgraph MemoryMapping["Minnekartlegging"]
        Mmap["Win32 CreateFileMappingW og MapViewOfFile (Zero-Copy)"]
    end

    subgraph Placement["Dynamisk hybrid allokeringsmotor"]
        CheckVram["Sjekk faktisk VRAM via NVML (Trekk fra 1600 MB sikkerhetsmargin)"]
        SplitCalc["Beregn optimal splitting: N lag på GPU, M lag på CPU"]
        GpuLayers["GPU-lag (0..K): Fusjonerte PTX Q/K/V og SwiGLU FFN"]
        CpuLayers["CPU-lag (K..Totalt): Rayon AVX2+FMA SIMD-arbeidstråder"]
    end

    subgraph RealtimeFeedback["Sanntids ressursregulering under inferens"]
        Monitor["NVML Sanntidsovervåking (Hvert 150ms, Cooldown: 4 sekunder)"]
        Condition{"VRAM-press eller minnemangel?"}
        Evict["Flytt lag fra GPU til CPU VRAM (cuMemFree)"]
        Promote["Forfrem lag fra CPU til GPU VRAM (cuMemAlloc + HtoD)"]
        Stable["Behold stabil lagfordeling"]
    end

    DiskFile --> Mmap
    Mmap --> CheckVram
    CheckVram --> SplitCalc
    SplitCalc --> GpuLayers
    SplitCalc --> CpuLayers

    GpuLayers -.-> Monitor
    CpuLayers -.-> Monitor
    Monitor --> Condition
    Condition -- "VRAM under press (> 90% eller < 450 MB ledig)" --> Evict
    Condition -- "Rikelig med ledig VRAM og lav last" --> Promote
    Condition -- "Normale rammebetingelser" --> Stable
    Evict -.->|Oppdaterer status| CpuLayers
    Promote -.->|Oppdaterer status| GpuLayers
```

---

### 4. Modellutvalg, Hugging Face Hub-søk og FitLevel-beslutningstre

Hver modell evalueres matematisk mot den oppdagede maskinvaren for å avgjøre om den kan kjøres 100 % på GPU, som en stabil hybrid, eller om den krever for mye minne.

```mermaid
flowchart TD
    Start["Henting av modeller"] --> CatalogSources

    subgraph CatalogSources["Kilder for modeller"]
        Curated["Kuratert bibliotek (30+ modeller fra 0.1B til 70B)"]
        HFHubTop["Hugging Face API: Topp 120 GGUF-modeller"]
        HFHubSearch["Hugging Face API: Live-søk (f.eks. 'deepseek', 'coder', 'norwegian')"]
    end

    CatalogSources --> Merge["Flett og dedupliser basert på modell-ID"]
    Merge --> Parse["Analyser parameternavn (f.eks. 135m, 1.5b, 7b, 9b, 14b, 32b, 70b)"]
    Parse --> CalcMemory["Estimer minnebehov: req_gb = params * 0.72"]
    
    CalcMemory --> HardwareCheck["Sammenlign med lokal maskinvare (DXGI + Win32 RAM)"]
    
    HardwareCheck --> Decision{"Hvor passer modellen?"}

    Decision -- "safe_vram >= req_gb + 0.3 GB" --> Green["Rask (Full GPU VRAM)<br/>Passer 100% i dedikert GPU-minne (Grønn)"]
    Decision -- "combined_safe >= req_gb + 0.5 GB" --> Yellow["Partiell (Delvis GPU + RAM)<br/>Kjøres sømløst som hybrid lagfordeling (Gul)"]
    Decision -- "Overskrider samlet minne" --> Red["For stor for maskinvaren<br/>Vil medføre overbelastning (Rød)"]

    Green --> UI_Display["Vis med fargekode, parameterstørrelse og nedlastingstall i GUI"]
    Yellow --> UI_Display
    Red --> UI_Display
```

---

### 5. Multimodal OCR og sammensatt prompt-pipeline

Bilder fra utklippstavlen eller skjermklipp forbehandles, skaleres opp, rettes opp og analyseres med OCR før den utpakkede teksten settes sammen med samtalehistorikk og sendes til inferensmotoren.

```mermaid
flowchart LR
    subgraph Input["Bildeinput"]
        Paste["Ctrl+V fra utklippstavle"]
        Snip["Win+Shift+S skjermklipp"]
        Btn["'Lim inn bilde'-knapp"]
    end

    subgraph Preprocessing["Forbehandling"]
        Upscale["2x Bikubisk oppskalering"]
        Contrast["Gråtone og kontrastforbedring"]
        Deskew["Oppretting av skjev tekst"]
    end

    subgraph TextExtraction["Tekstgjenkjenning og rekonstruksjon"]
        OCR_Engine["RapidOCR / Windows Media OCR"]
        Layout["Layout-analyse: Bevar linjeskift, tabeller og avsnitt"]
        NumericTrap["Gjenoppretting av seriftall (f.eks. 'ioo' -> '100')"]
    end

    subgraph Composition["Prompt-sammensetting"]
        History["Samtalehistorikk formatert med [bruker] og [AI]"]
        UserText["Valgfri manuell ledetekst fra brukeren"]
        SysPrompt["System Prompt instruksjoner"]
        FinalPrompt["Komplett strukturert prompt"]
    end

    subgraph InferenceStream["Inferens og selvvurdering"]
        Prefill["Chunked Prefill"]
        Streaming["Token-strømming med animert timeglass"]
        Eval["Auto-vurder og fortsett uten re-prefill"]
    end

    Input --> Preprocessing
    Preprocessing --> TextExtraction
    TextExtraction --> Composition
    Composition --> InferenceStream
```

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
- **Direkte GPU-akselerasjon via CUDA Driver API (`nvcuda.dll`), Pinned Async DMA og 19 PTX-kjerner**:
  - 32-lane warp-kooperative, coalesced PTX-kjerner for `Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `MXFP4`, `F16`, `BF16`, `F32` samt fusjonerte `swiglu_f32`, `geglu_f32` og `geglu_split_f32` (for Gemma 4 dense og MoE).
  - Dedikert ikke-blokkerende CUDA-stream med page-locked pinned host-buffere (`cuMemHostAlloc` + `cuMemcpy*Async`) og skalert GPU-grid (opptil 1024 blokker) for maksimal utskriftshastighet (`tok/s`).
  - Smart VRAM-allokering (opptil 80 % VRAM med ~1,1 GB sikkerhetsmargin) slik at bl.a. **Gemma 4 E2B** og **Gemma 4 E4B** kjører 100 % på 8 GB GPU, og **Gemma 4 26B-A4B MoE** prioriterer alle 30 attention- og delte MLP-lag i VRAM.
- **Ekte AVX2 + FMA CPU-kjerner**: Full SIMD-vektorisering for `Q4_K`, `Q6_K`, `Q5_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `MXFP4`, `RMSNorm` og vektoraddisjon.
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
  - **Avansert OCR og bildevedlegg i prompt**:
    - Mulighet for å lime inn flere bilder direkte inn i promptfeltet (via utklippstavle med `Ctrl+V`, skjermklipp via `Win+Shift+S`, eller eksplisitt knapp).
    - Hvert vedlagte bilde vises som et miniatyrbilde (thumbnail) med knapp for fjerning.
    - 2x bikubisk oppskalering, linjeskift- og layout-rekonstruksjon, samt automatisk gjenoppretting av numeriske seriffeller (f.eks. `100` vs `ioo`).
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
  ocr.rs              OCR-integrasjon og utklippstavlehåndtering
  hardware.rs         Maskinvaredeteksjon via Windows DXGI/NVML og dynamisk ressursstyring (ResourceGovernor)
  hf_client.rs        Klient mot Hugging Face Hub API med Gemma 4-katalog, filstørrelser og token-støtte
  recommender.rs      Beregning av minnebehov (inkl. E2B/E4B PLE og MoE) og maskinvarekompatibilitet
  downloader.rs       Atomisk, gjenopptakbar nedlasting (.part/Range) og per-modell tokenizer-oppløser
tools/
  ocr_engine.py       RapidOCR layout- og linjeskiftrekonstruksjon
```
