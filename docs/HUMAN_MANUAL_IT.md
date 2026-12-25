# Manuale Completo per Umani — Pipeline di Rimasterizzazione 3D-Guided per Sprite Pokémon Bianco & Nero (`MasterUnima` / `eidos`)

> **A chi è rivolto questo manuale**  
> Questo documento affianca le guide operative per gli agenti ([AGENTS.md](../AGENTS.md) e [AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md)), ma è scritto **interamente per lettori umani** (edizione inglese: [HUMAN_MANUAL.md](HUMAN_MANUAL.md)).  
> È organizzato a livelli progressivi:
> - **Livello 1 (Principiante totale)**: concetti base di grafica 2D/3D spiegati con analogie visive, zero prerequisiti.
> - **Livello 2 (Tecnico / Sviluppatore)**: architettura della pipeline, perché ogni step è stato progettato così e quali alternative abbiamo scartato.
> - **Livello 3 (Esperto / Matematica & Grafica)**: formule esatte implementate nel codice, matrici, skinning, ottimizzazione, formati binari e invarianti numerici.
>
> **Stato di Produzione**: Validato sul **100% di Unima (Gen 5)** — **156/156 specie base** (`#494 Victini` → `#649 Genesect`) + **3/3 varianti femminili di genere** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`) = **159 config Gen 5** (+ `charizard.json` di riferimento = **160 config**, **320 pacchetti binari `.esr`**).

---

## Indice

1. [Il Problema: Perché illuminare una Pixel Art 2D è difficile](#1-il-problema-perché-illuminare-una-pixel-art-2d-è-difficile)
2. [Glossario Completo di Tutte le Sigle e Termini](#2-glossario-completo-di-tutte-le-sigle-e-termini)
3. [Architettura Generale della Pipeline (Mappa End-to-End)](#3-architettura-generale-della-pipeline-mappa-end-to-end)
4. [Stage 1 — Estrazione Sprite 2D dal Gioco (`NARC` / `MCSS`)](#4-stage-1--estrazione-sprite-2d-dal-gioco-narc--mcss)
5. [Stage 2 — Dal Modello 3D (`.glb` Draco / `.DAE`) alla Guida Quasi-Ortografica (`Step A`, `Step A0` & `Step B Hybrid`)](#5-stage-2--dal-modello-3d-glb-draco--dae-alla-guida-quasi-ortografica-step-a-step-a0--step-b-hybrid)
6. [Stage 3A — De-Shading Dichiarativo (`"lit:<idx>"`) e Stima della Luce Originale](#6-stage-3a--de-shading-dichiarativo-litidx-e-stima-della-luce-originale)
7. [Stage 3B — Segmentazione Seamless, `Step A+` Multi-View, Normal Sculpting & `Step C` AO Gate](#7-stage-3b--segmentazione-seamless-step-a-multi-view-normal-sculpting--step-c-ao-gate)
8. [Stage 4 — Preservazione Micro-Dettagli V4 (Contrasto Locale, Lineart 1–2 px, `eye_rim`)](#8-stage-4--preservazione-micro-dettagli-v4-contrasto-locale-lineart-12-px-eye_rim)
9. [Stage 5 — Cel-Shading Ibrido V4 (`w_match`), Cleanup Adattivo e Simulatore HTML5](#9-stage-5--cel-shading-ibrido-v4-w_match-cleanup-adattivo-e-simulatore-html5)
10. [Stage 6 — Integrazione Runtime in Eidos (Pacchetti `.esr`, GPU Multi-Backend e Controlli In-Game)](#10-stage-6--integrazione-runtime-in-eidos-pacchetti-esr-gpu-multi-backend-e-controlli-in-game)
11. [Come Abbiamo Reso il Sistema Resistente e Affidabile (Cronistoria dei Bug su Tutte le 156 Specie Gen 5)](#11-come-abbiamo-reso-il-sistema-resistente-e-affidabile-cronistoria-dei-bug-su-tutte-le-156-specie-gen-5)
12. [Gate Deterministici: Perché Non Ci Fidiamo Mai "A Occhio"](#12-gate-deterministici-perché-non-ci-fidiamo-mai-a-occhio)
13. [Mappa dei File Principali del Progetto](#13-mappa-dei-file-principali-del-progetto)

---

## 1. Il Problema: Perché illuminare una Pixel Art 2D è difficile

### Spiegazione per principianti
Uno sprite di *Pokémon Bianco e Nero* (Nintendo DS, 2010) è un'immagine piatta fatta di pochi pixel (circa `50×50` fino a `96×96`). I suoi colori sono **fissi e disegnati a mano**: l'artista ha già dipinto le zone chiare (dove batte la luce) e le zone scure (dove c'è ombra) direttamente nella palette.

In un porting moderno PC/mobile come **Eidos** (basato sulla decompilazione **Aletheia**), se vuoi far sì che un Pokémon reagisca alla **luce dinamica della scena** — per esempio la luce calda del tramonto che arriva da destra, o una notte lunare bluastra da sinistra — non puoi semplicemente scurire o schiarire l'immagine intera: sembrerebbe una figurina di cartone illuminata con una torcia.

Per illuminare uno sprite 2D in modo credibile come se avesse vero volume 3D, al motore grafico servono **tre mappe dati nascoste**, perfettamente allineate pixel per pixel allo sprite:
1. **Albedo (Colore Piatto / De-Shaded)**: lo sprite *senza* le ombre dipinte dall'artista originale, conservando solo il colore puro del materiale (pelle, pelo, corazza, foglie, occhi).
2. **Normal Map (Mappa delle Normali)**: per ogni singolo pixel, una piccola "freccia 3D" (vettore unitario $\vec{N} = (N_x, N_y, N_z)$) che dice allo shader *verso dove guarda* quella minuscola superficie (verso sinistra, destra, in alto, verso chi guarda, ecc.).
3. **AO Map (`Ambient Occlusion` — Occlusione Ambientale)**: per ogni pixel, un valore scalare tra `0` (piega o cavità profonda dove la luce ambientale non entra) e `1` (superficie completamente esposta all'aria aperta).

### Perché non basta gonfiare il 2D (e perché non basta il 3D da solo)
- **Solo 2D ("effetto cuscino")**: se provi a indovinare le normali 3D guardando solo il contorno 2D, un algoritmo può solo "gonfiare" la sagoma come un palloncino. Non sa che la testa di Samurott sta *davanti* al collo, né che la corazza a conchiglia è smussata e rigida mentre il muso è rotondo.
- **Solo 3D (modelli Nintendo 3DS)**: i modelli 3D dei giochi Pokémon per 3DS sono una fonte straordinaria di conoscenza anatomica, **MA**:
  1. spesso sono esportati in **T-pose o pose neutre** (es. Serperior è dritto come un tubo verticale invece che arrotolato a "S" come nello sprite BW);
  2. gli sprite 2D usano la **"prospettiva artistica" (cheat perspective)**: l'artista gira leggermente la testa o i baffi verso la telecamera per renderli leggibili, cosa fisicamente impossibile con una singola camera 3D;
  3. la pixel art ha proporzioni stilizzate e spessori di linea diversi dalla geometria 3D.

**L'idea centrale di MasterUnima** è fondere il meglio di entrambi i mondi: **usare il modello 3D del 3DS come "consulente anatomico" messo in posa automaticamente**, correggere in modo automatico le differenze di posa e prospettiva, e **ancorare comunque ogni singola normale e ombra alla verità assoluta dei pixel 2D originali** — protetti da reti di sicurezza matematiche se il 3D diverge.

![Galleria Unima (Gen 5): risultati end-to-end su 8 Pokémon iconici](images/12_gen5_showcase_gallery.png)
*Risultato end-to-end su 8 specie iconiche di Unima (Victini, Zoroark, Chandelure, Haxorus, Hydreigon, Volcarona, Reshiram, Genesect): dallo sprite Vanilla BW piatto alla Normal Map V4 fino al relighting dinamico Day, Sunset e Night.*

---

## 2. Glossario Completo di Tutte le Sigle e Termini

Ogni sigla usata nel progetto ha un motivo ingegneristico preciso:

### Formati Nintendo DS / Eidos
- **`NARC`** (*Nintendo Archive*): il formato contenitore senza compressione usato nei giochi Nintendo DS. In Pokémon BW, `a/0/0/4` è il NARC che contiene tutti gli sprite da battaglia animati (20 file per ciascun `monsno` del Pokédex Nazionale).
- **`MCSS`** (*Multi-Cell Sprite System*): il sistema scheletrico 2D con cui Pokémon Bianco e Nero anima gli sprite. A differenza dei vecchi giochi (che avevano 2 disegni fissi), in BW ogni Pokémon è tagliato in **pezzi/arti separati** (testa, busto, braccia, coda, ecc.) impacchettati in un'unica **texture Atlas (`256×128` pixel)** e riassemblati a runtime da uno scheletro 2D. *Ecco perché la nostra pipeline rimappa 1:1 Normal Map, AO e Albedo sull'Atlas `256×128`: il gioco anima normalmente ogni arto mentre la luce ruota insieme a esso!*
- **`NCLR`** (*Nintendo Color Resource*): file palette BGR555 a 16 colori (`indice 0` = trasparente, `indici 1..15` = colori visibili). Lo slot `+18` è la palette normale, `+19` è la shiny (le varianti cromatiche riutilizzano esattamente le stesse mappe normali/AO!).
- **`NCGR`** (*Nintendo Character Graphic Resource*): griglia di pixel indicizzati 4bpp (`0..15` che puntano alla `NCLR`).
- **`Atlas`**: l'immagine `256×128` che contiene tutti i pezzi "smontati" del Pokémon (come i pezzi di un modellino di plastica ancora sullo sprue).
- **`Assembled`**: lo sprite da battaglia riassemblato nella sua posa idle di Frame 0 (Front e Back).
- **`.esr` (`ESR1`)** (*Eidos Sprite Remaster*): pacchetto binario compatto pronto per la GPU generato da `export_eidos_assets.py`, contenente un header da 52 byte (magic `ESR1`, `monsno`, `is_back`, dimensioni, hash FNV-1a a 64 bit sulla maschera alfa opaca, `L_cal`, `flame_uv`) e 4 texture RGBA8 grezze caricabili direttamente su OpenGL/GLES3 o SDL3 GPU.

### Grafica 3D & Scheletro
- **`GLB` / `glTF 2.0` + `Draco`**: formato 3D binario compatto usato come sorgente primaria automatica da `Pokemon-3D-api/assets` (modelli Gen 1–5 scaricati on-demand con fallback automatico di genere `-M.glb` / `-F.glb` e decompressi con `DracoPy`).
- **`DAE`** (*Digital Asset Exchange*, formato **Collada**): formato XML legacy supportato come fallback per dump manuali 3DS (*Models Resource*).
- **`<triangles>` vs `<polylist>`**: due modi in cui Collada descrive le facce di una mesh. `<triangles>` elenca solo triangoli a 3 vertici; `<polylist>` elenca poligoni generici con `<vcount>` (es. `3 3 4 ...`), che convertiamo automaticamente in triangoli tramite triangolazione a ventaglio (*fan triangulation*).
- **`LBS`** (*Linear Blend Skinning*): algoritmo standard di deformazione scheletrica in cui ogni vertice segue una media pesata delle trasformazioni delle ossa a cui è legato. Nello standard glTF 2.0 (§3.7.3.1), la posa di riposo skinnata si calcola come $M_j = W_j \cdot \text{IBM}_j$ (ignorando la trasformazione del nodo mesh per evitare doppie rotazioni).
- **`BSM`** (*Bind Shape Matrix*): matrice $4\times 4$ dentro `<skin>` di Collada che porta la geometria grezza nello spazio di bind. Ignorarla capovolge modelli come Tepig di 180°.
- **`M_world`**: matrice $4\times 4$ accumulata camminando la gerarchia `<visual_scene>` di Collada (es. contiene `RotX(+90°)` nei modelli esportati da Blender).
- **`Jolteon` (modalità quasi-ortografica `fov=4°` / `--lens 500`)**: il nostro renderer 3D headless scritto in Rust puro (~1.1 MB, zero Blender!) che renderizza clay shadow, normali 3D e profondità in pochi millisecondi. L'uso di un teleobiettivo estremo (`fov=4°`, `lens=500mm`) elimina la distorsione prospettica grandangolare (effetto "muso gonfio"), allineando la proiezione 3D a quella quasi-ortografica della pixel art 2D.
- **`Hullyeah`**: utility Rust opzionale per ispezione e condizionamento mesh (`--audit-mesh`).

### Geometria, Luce e Metriche Matematiche
- **`Normal Map` ($\vec{N} = (N_x, N_y, N_z)$)**: campo di vettori unitari ($\|\vec{N}\| = 1$) in spazio vista (*view-space*): $N_x \in [-1, 1]$ punta a destra/sinistra, $N_y \in [-1, 1]$ in alto/basso, $N_z \in (0, 1]$ verso lo spettatore. Codificata in RGB tramite $C = \text{round}(127.5 \cdot (\vec{N} + 1))$. Poiché $N_z > 0$ ovunque, le normal map appaiono prevalentemente **azzurro-lilla** (`B > 128`).
- **`AO`** (*Ambient Occlusion*): valore scalare $\in [0.35, 1.0]$ che misura quanto un pixel è riparato dentro una piega o sotto un altro arto.
- **`EDT`** (*Euclidean Distance Transform*): distanza esatta in pixel di ogni punto interno dal bordo più vicino. Il suo gradiente negativo $-\nabla\text{EDT}$ punta verso l'esterno ed è la base matematica per scolpire volumi 2D lisci.
- **`IoU`** (*Intersection over Union* / indice di Jaccard): misura la sovrapposizione tra due sagome $A$ e $B$:
  $$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} \in [0, 1]$$
- **`Chamfer Distance` (`Ch`)**: distanza media bidirezionale tra i contorni di due sagome. A differenza dell'IoU (che crolla a `0` se una coda sottile si sposta di 2 pixel), la Chamfer Distance fornisce un gradiente regolare che guida il risolutore verso il bersaglio.
- **`Pearson r`**: coefficiente di correlazione lineare $\in [-1, +1]$ tra due segnali (es. ombra 3D vs ombra dipinta dall'artista 2D).
- **`FNV-1a 64-bit`**: hash deterministico ultra-rapido calcolato sulla maschera alfa opaca `256×128` dell'Atlas, che permette a Eidos di associare in tempo $O(1)$ ogni texture MCSS al suo pacchetto `.esr` senza dover indovinare nomi file.
- **`L_orig` e `L_cal`**:
  - `L_orig`: direzione della luce 2D originale stimata tramite regressione ai minimi quadrati.
  - `L_cal`: direzione della luce calibrata finale su cui si accordano le normali scolpite V3 (`Final Matched` renderizza con `L_cal`).
- **`w_match`**: peso di ancoraggio a `L_cal` nel cel-shader ibrido (`0.45` in Day/Sunset/Night, `0.35` in Fixed): conserva il 45% della leggibilità originale della pixel art e lascia il 55% alla luce dinamica della scena.
- **`Step A` / `Step A0` / `Step A+` / `Step B Hybrid` / `Step C`**: i cinque moduli zero-token che governano rispettivamente **ricerca camera vincolata**, **recupero orientamento 90° globale**, **multi-view selettivo per prospettiva artistica**, **messa in posa scheletrica a 6 stadi**, e **scudo anti-infezione AO**.

---

## 3. Architettura Generale della Pipeline (Mappa End-to-End)

```mermaid
flowchart TD
    NARC["NARC a/0/0/4 (BW)\nMaschio +0/+2,+9/+11 | Femmina +1/+3,+10/+12"] --> S1["Stage 1: Estrazione MCSS 2D\n(OAM bounds-checked + atlas 256x128 + NCLR)"]
    M3D["Modello 3D (.glb Draco -M/-F auto / .DAE)"] --> S2A["Step A + A0: Bounded Camera Sweep\n& Recupero 24 Orientamenti 90° (Jolteon fov=4°)"]
    S1 --> S2A
    S2A -->|"POSE_MISMATCH = NO"| S2R["Banco 3D Quasi-Ortografico\n(C_main, C_front ±12°, C_side ±12°)"]
    S2A -->|"POSE_MISMATCH = YES"| S2B["Step B Hybrid (LBS 6 Stadi, Front + Back)\nCore/Testa/Coda Globali + Creste/Braccia Mascherate"]
    S2B --> S2R
    S1 --> S3A["Stage 3A: De-Shading Dichiarativo\n('lit:idx' + 'palette' -> Albedo + Shadow + Mat)"]
    S3A --> S3B["Stage 3B: Sculpt V3\nMerge Seamless + Step A+ Multi-View + Step C AO Gate"]
    S2R --> S3B
    S3B --> S4["Stage 4: Micro-Dettagli V4\n(Contrasto Locale, Lineart 1-2px, eye_rim)"]
    S4 --> S5["Stage 5: Cel-Render V4 Ibrido\n(Matched / Day / Sunset / Night + Demo HTML5)"]
    S5 --> GATES["Gate Deterministici\n(IoU>=0.85, Nz>=0.30, splits=0, seams=0, atlas=100%, node --check)"]
    GATES --> S6["Stage 6: Export Binario .esr per Eidos\n(320 pacchetti -> OpenGL/GLES3 & SDL3 GPU Vulkan/D3D12/Metal)"]
```

### Perché "Zero-Token" e "Config-Driven"?
Nei primi prototipi ogni nuovo Pokémon richiedeva script Python dedicati e lunghi tentativi manuali dell'IA per indovinare angoli di camera e rotazioni delle ossa. Abbiamo trasformato l'intero sistema in **tre CLI atomici** ([inspect_species.py](../inspect_species.py), [run_pipeline.py](../run_pipeline.py), [export_eidos_assets.py](../export_eidos_assets.py)) pilotati da un singolo file JSON dichiarativo di ~35 righe (`configs/<specie>.json`):
- **Tutta la matematica pesante** (camera sweep, recupero 90°, posa LBS a 6 stadi, selezione multi-view, fusione giunti, gating AO, verifica gate) gira in **Python/NumPy/Rust a costo zero token**.
- L'umano o l'agente ispeziona solo 1 strip compatta `pose_check.png`, compila la mappatura dei 15 colori della palette e verifica `debug_audit_strip.png`.

---

## 4. Stage 1 — Estrazione Sprite 2D dal Gioco (`NARC` / `MCSS`)

**Codice**: [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py)

### Cosa fa
1. Legge dal NARC `a/0/0/4` le risorse del Pokédex Nazionale (`--monsno`) rispettando il flag di genere (`--female` / `"female": true`):
   - **Maschio / default**: front statico `+0`, front atlas `+2`, back statico `+9`, back atlas `+11`.
   - **Variante femminile di genere** (`#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)`): front statico `+1`, front atlas `+3`, back statico `+10`, back atlas `+12`.
2. **Zero-Pad con Controllo dei Limiti per OAM Fuori Scala (`assemble_frame0`)**: alcuni grandi sprite di Gen 5 (in particolare `#635 Hydreigon`) contengono rettangoli OAM MCSS le cui coordinate `(ty + h)` o `(tx + w)` superano i bordi dell'atlas NCGR `256×128`. `assemble_frame0` maschera gli accessi con `in_atlas` e riempie con zeri i pixel fuori bordo anziché andare in crash con `IndexError`.
3. Esporta:
   - `front_atlas.png` / `back_atlas.png` (`256×128`): la texture originale smontata.
   - `front_assembled.png` / `back_assembled.png`: il Pokémon riassemblato nella posa Frame 0.
   - `<view>_atlas_coords.npy`: per ogni pixel `(y, x)` dello sprite assemblato, la coordinata esatta `(ay, ax)` nell'Atlas `256×128`.
   - `<view>_part_id.npy`: l'ID `z_order` del pezzo MCSS (`0, 1, 2, ...`).
4. **Gate `static_IoU >= 0.85` per Frame-0 Animati**: confronta lo sprite riassemblato dal sistema MCSS con lo sprite statico `96×96` di riferimento nel NARC. Poiché alcuni Pokémon animati di Gen 5 iniziano il Frame 0 già leggermente in movimento rispetto all'anteprima statica, `run_pipeline.py` applica la soglia `static_IoU >= 0.85` (personalizzabile via `"min_static_iou"`) e stampa un `[WARN]` ogni volta che `0.85 <= static_IoU < 0.96`.

### Perché `atlas_coords.npy` è essenziale
Alla fine della pipeline, Normal Map, AO e Albedo de-shaded vengono ricopiati 1:1 indietro nell'Atlas `256×128` tramite `atlas_coords.npy`, garantendo **copertura `atlas = 100%`** e compatibilità immediata con il motore di animazione MCSS live di Eidos.

![Stage 1: Estrazione MCSS esatta su Samurott #503](images/01_stage1_mcss_extraction.png)
*Estrazione MCSS allo Stage 1 su Samurott (`#503`): texture atlas NCGR `256×128` grezza (sinistra) → layer `part_id` MCSS in ordine di disegno (centro) → sprite da battaglia riassemblato esattamente al Frame 0 (destra).*

![Confronto varianti di genere: Unfezant e Jellicent (M/F)](images/11_gender_variants_comparison.png)
*Estrazione nativa delle varianti femminili (`--female` / slot NARC `+1/+3` front, `+10/+12` back) con modelli 3D `-M.glb`/`-F.glb` su `#521 Unfezant (M/F)` e `#593 Jellicent (M/F)` tra Vanilla, Normal V4, Day, Sunset e Night.*

---

## 5. Stage 2 — Dal Modello 3D (`.glb` Draco / `.DAE`) alla Guida Quasi-Ortografica (`Step A`, `Step A0` & `Step B Hybrid`)

**Codice**: [src/model3d/load_glb.py](../src/model3d/load_glb.py), [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py), [src/model3d/auto_pose.py](../src/model3d/auto_pose.py)

### 5.1 Caricamento Unificato `.glb` (Primario, con Fallback Automatico `-M.glb` / `-F.glb`) & `.DAE` (Fallback)
1. **`.glb` Draco Auto-Download (`download_pokemon_3d_glb`)**: scarica automaticamente i modelli ottimizzati da `Pokemon-3D-api/assets/main/models/opt/regular/`.
   - **Fallback automatico di genere**: prova `<monsno>.glb` → `<monsno>-M.glb` per le specie default/maschio, e `<monsno>-F.glb` → `<monsno>.glb` quando `--female` / `"female": true` è attivo.
   - Decomprime Draco (`DracoPy`, inclusi `JOINTS_0` e `WEIGHTS_0`) e applica il vero Linear Blend Skinning per-vertice in rest-pose secondo **glTF 2.0 §3.7.3.1**:
     $$M_j = W_j \cdot \text{IBM}_j, \qquad \vec{v}_{\text{world}} = \sum_{j} w_{ij}\,(M_j \cdot [\vec{v}_i, 1]^T)_{0:3}$$
   - Espone nativamente l'intero scheletro allo **Step B Hybrid** tramite `load_glb_rig_data`.
2. **Collada `.DAE` Universale (`M_world @ BSM` + `<polylist>`)**: gestisce sia `<triangles>` sia `<polylist>` (fan triangulation) e applica:
   $$M_{\text{geo}} = M_{\text{node}} \cdot M_{\text{BSM}}, \qquad \vec{n}_{\text{world}} = \text{normalize}\!\left((M_{\text{geo}, 3\times 3}^{-1})^T \cdot \vec{n}_{\text{raw}}\right)$$
   I prop d'attacco/effetto assenti in posa idle (`_LVine`, `_RVine`, `LSword`/`RSword`, `AuraSkin`) vengono esclusi tramite `include_geos`.

### 5.2 Proiezione Quasi-Ortografica (`fov = 4°` / `--lens 500`)
Le camere prospettiche standard (`fov ≈ 35°–50°`) deformano le parti vicine all'obiettivo (es. il muso di Lillipup si gonfia rispetto al corpo). Tutti i render Jolteon usano quindi una **camera teleobiettivo quasi-ortografica (`fov = 4°`, `--lens 500`)** a distanza scalata, eliminando la distorsione prospettica e allineando 1:1 le proporzioni 3D a quelle della pixel art 2D.

### 5.3 `Step A` (Bounded Camera Sweep) & `Step A0` (Recupero Globale 24 Orientamenti 90°)
- **Arco Canonico 3/4 di Gen 5**: gli sprite frontali di BW guardano sempre di 3/4 verso sinistra (`az ∈ [+12°, +48°]`), i back di 3/4 verso destra/lontano (`az ∈ [-160°, -122°]`), con lieve elevazione (`el ∈ {+4°, +12°, +20°}`). Vincolare la griglia impedisce derive di profilo estremo o di schiena e completa in `~0.5 s`.
- **Funzione di Perdita**:
  $$\text{loss} = \text{chamfer} - 5.0 \cdot \text{iou}_{\text{aspect}} + 3.5 \cdot \left|\log\!\left(\frac{\text{aspect}_{3D}}{\text{aspect}_{2D}}\right)\right|$$
- **Step A0 (`recover_global_orientation`)**: si attiva **solo** quando lo Step A canonico segnala `POSE_MISMATCH = YES` (`0 ms` di overhead sui modelli già dritti). Valuta tutti i **24 orientamenti ortogonali multipli di 90°** congiuntamente su Front + Back e accetta `R_root` solo se l'IoU media congiunta migliora di `>= +0.10` E la loss congiunta migliora di `>= 0.50` (evitando falsi ribaltamenti su modelli già dritti con coda lunga come Liepard).
- **Trigger `POSE_MISMATCH`**: attiva lo Step B **se e solo se** `|log(aspect_3d / aspect_2d)| > 0.45` OPPURE `fg_cov < 0.08` OPPURE `iou < 0.42` (dopo Step A0). Se il modello è già in posa, **lo Step B viene saltato in `0 ms`**.

![Stage 2 Step A: Allineamento 3D Clay su Samurott #503](images/02_stage2_pose_check_stepA.png)
*Verifica visiva dello Step A (`pose_check.png` su Samurott `#503`): `2D Front | 3D Front | 2D Back | 3D Back`. I render 3D quasi-ortografici (`fov=4°`) si agganciano con precisione alle silhouette 2D (`POSE_MISMATCH = NO`), saltando lo Step B in `0 ms`.*

### 5.4 `Step B Hybrid` — Risolutore Cinematico Progressivo a 6 Stadi (Front + Passaggio Back Dedicato)
Nato dagli esperimenti iterativi su Serperior (dove l'ottimizzazione globale libera capovolgeva la testa e quella interamente mascherata attorcigliava la coda oltre `120°`), lo **Step B Hybrid** combina **ottimizzazione globale** per la spina dorsale con **isolamento mascherato** *solo* per i piccoli arti/creste.

Usando LBS scale-invariant nello spazio mondo Z-up ($R_{\text{cur}}^{-1} R_w R_{\text{cur}}$ così che rig `.glb` con scale non unitarie come `2.54×` non esplodano mai), esegue sempre tutti i 6 stadi fino in fondo:
1. **Stage 1 — Core Globale (`Waist` + `Spine`)**: ottimizza inclinazione del busto e curva a "S" sotto `IoU + Chamfer` globali con la guardia universale **`head_is_upright`**.
2. **Stage 2 — Pitch Testa Globale (`Head`)**: compensa automaticamente `-(Waist + Spine)` rifiutando qualsiasi orientamento capovolto della testa.
3. **Stage 3 — Piccole Appendici Mascherate (`Crests` + `Arms` ONLY)**: isola i vertici tramite pesi scheletrici e minimizza la distanza fuori dalla silhouette (`edt_full[active]`), ripiegando automaticamente le braccia da T-pose dietro la schiena.
4. **Stage 4 — Base Coda Globale (`Tail1..mid`)**: avvolge la base della coda in Z e pitch X.
5. **Stage 5 — Punta Coda Globale (`Tail_mid..end`, cap `±90°`)**: incurva la punta limitando la rotazione a `±90°` per impedire torsioni e normali invertite.
6. **Stage 6 — Camera Sweep Finale + Passaggio Back Step B Dedicato**: riesegue Step A sul modello posato; se `back IoU < 0.42`, lancia un passaggio Step B dedicato alla vista back (`solved_ops_back` → `<specie>_clean_back.obj`, mantenuto solo se `IoU` migliora di `> +0.03`). Lo stato deterministico viene salvato in `out/model3d/<specie>/pose_camera_state.json`.

![Stage 2 Step B Hybrid: Auto-Posing a 6 stadi su Serperior #497](images/03_stage2_stepB_autoposing_serperior.png)
*Auto-posing zero-token Step B Hybrid su Serperior (`#497`): silhouette target 2D → serpente 3D dritto non posato → posa Front arrotolata automaticamente → passaggio Back dedicato alla diversa curva dello sprite posteriore di BW.*

---

## 6. Stage 3A — De-Shading Dichiarativo (`"lit:<idx>"`) e Stima della Luce Originale

**Codice**: [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py)

### Perché il De-Shading governa la fedeltà cromatica
In una palette BW a 16 colori, una stessa superficie fisica (es. la corazza rossa di Emboar) usa 2–3 indici: **Lit**, **Mid/Shadow** e **Deep Shadow**. Il de-shader separa ogni pixel in tre canali:
1. **`albedo_deshaded.png`**: sostituisce i gradini d'ombra di una rampa con il puro colore **Lit** non in ombra della NCLR.
2. **`shadow_map.npy` $\in [-1, +1]$**: registra quanto il pixel fosse illuminato (`+0.45..+0.50`) o in ombra (`-0.35..-0.75`).
3. **`material_map.npy`**: assegna una delle 6 classi semantiche di materiale:
   - `1` = `MAT_ORGANIC` (pelle, pelo, squame, foglie — 3 bande cel)
   - `2` = `MAT_HARD_ARMOR` (corazze, conchiglie — 4 bande con catchlight)
   - `3` = `MAT_CLAW` (artigli, zanne, corna — 4 bande con catchlight)
   - `4` = `MAT_EYE` (occhi — preservati nitidi, mai sfocati)
   - `5` = `MAT_EMISSIVE` (fiamme/energia autoluminosa + rimbalzo cel-stepped)
   - `6` = `MAT_OUTLINE` (contorni neri o colorati scuri — preservati intatti)

### Regole critiche sul campo: `"lit:<idx>"` & Anti-Schiacciamento Palette
- **De-Shade $\neq$ Desaturazione**: poiché il cel-shader calcola `c_lit = albedo * l_col` (`l_col ≈ 1.0` in Matched/Day), **l'albedo È la banda Lit**. Mediare lit e shadow abbassa la luminanza del 10–22%. Usare `"base_rgb": "lit:<lit_idx>"` legge l'RGB lit esatto direttamente dalla NCLR (`lum_ratio = 1.00`).
- **Mai fondere colori distinti o lineart colorate interne**:
  - Usa `"base_rgb": "lit:<lit_idx>"` **solo** per veri gradini d'ombra della *stessa* rampa di superficie.
  - Contorni colorati interni / bordi palpebra / solchi anatomici DEVONO usare `"mat": 6, "shadow": -0.70, "base_rgb": "palette"`.
  - Colori anatomici locali distinti (interno orecchie, macchie, occhi, emissivi) DEVONO usare `"base_rgb": "palette"`.

### Stima della Direzione della Luce Originale (`L_orig`)
Regrediamo `shadow_map` sulle normali strutturali $\vec{N}_{\text{struct}} = \text{normalize}(0.65 \vec{N}_{3D} + 0.35 \vec{N}_{\text{dome}})$ ai minimi quadrati:
$$\min_{\vec{a}, b} \sum_{p} \left( \vec{N}_{\text{struct}}(p) \cdot \vec{a} + b - s_{2D}(p) \right)^2 \implies \vec{L}_{\text{orig}} = \frac{\vec{a}}{\|\vec{a}\|}$$

![Stage 3A/4 Debug Audit Strip su Samurott #503](images/04_stage3_deshade_audit_samurott.png)
*Striscia di audit Stage 3A/4 (`debug_audit_strip.png` su Samurott `#503`, Front e Back): `Vanilla` → albedo piatto `De-Shaded` (colori NCLR `"lit:<idx>"` esatti) → mappa `Shadow` con segno → ripristino `Micro-Details` V4.*

---

## 7. Stage 3B — Segmentazione Seamless, `Step A+` Multi-View, Normal Sculpting & `Step C` AO Gate

**Codice**: [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py)

### 7.1 Integrità dei Materiali e Fusione Seamless dei Giunti MCSS
MCSS taglia un corpo continuo (es. collo e testa) in `part_id` separati. Scolpirli isolatamente creerebbe cuciture artificiali su pelle dello stesso colore.
- **Regola #1 (`unify_same_color_materials`)**: unifica `MAT_HARD_ARMOR (2)` confinante con `MAT_ORGANIC (1)` sullo stesso RGB piatto (`|ΔRGB| ≤ 2` su `≥ 2 px`, senza outline) → **Gate: `same_color_diff_material_seams == 0`**.
- **Regola #2 (`segment_seamless_subparts_v3` + Chiusura a Punto Fisso)**: fonde `part_id` adiacenti con identico `(mat_id, flat_rgb)` lungo bordi continui `≥ 3 px` senza outline, preservando la separazione lungo outline e gap `1–2 px`. Il ciclo a punto fisso (*Step 4b*) chiude eventuali nuovi bordi `≥ 3 px` dopo l'assorbimento dei micro-frammenti → **Gate: `seamless_false_splits == 0`**.

### 7.2 `Step A+` — Selective Multi-View Bank (`±12°`, Margine `+0.06`)
Per gestire la "prospettiva artistica" 2D (es. baffi di Samurott più frontali del busto di 3/4), Jolteon renderizza un banco di 3 camere (`C_main`, `C_front = az ∓ 12°`, `C_side = az ± 12°`). Per ogni `subpart_id` 2D $k$:
$$\text{score}(k, c) = 0.65 \cdot \text{cov}_{3D}(k, c) + 0.35 \cdot \max\!\left(0,\; \text{corr}\!\left(\text{sh}_{3D}(k, c),\; s_{2D}(k)\right)\right)$$
Una sub-parte passa a una camera cugina **solo** se guadagna `> +0.06` (o `> +0.04` se `cov_main < 0.60`), evitando tagli sui corpi coerenti mentre i dettagli fuori prospettiva agganciano l'angolazione ottimale.

### 7.3 Normal Sculpting Anatomico e Continuità Tubolare
Ogni sub-parte combina gradienti EDT 2D e guida 3D:
- **`CURVED_TUBE` (arti, code, colli)**:
  $$\vec{N}_{\text{init}} = \text{normalize}\!\left(0.48\,\vec{N}_{\text{EDT,fine}} + 0.34\,\vec{N}_{\text{EDT,macro}} + 0.18\,\vec{N}_{3D}\right)$$
- **`MAT_HARD_ARMOR`**: piastre smussate convesse; **`WING`**: piani piegati; **`OVOID_VOLUME`**: cupola morbida.
- **Volumi Continui Bicolore**: sia `CURVED_TUBE` sia `OVOID_VOLUME` calcolano $\vec{N}_{\text{EDT,macro}}$ su maschere **`organic_island`** delimitate da outline più un **ponte 1 px su outline decorativi nello stesso `part_id`**, trasformando strisce bicolore in un unico cilindro/cono 3D continuo anziché due tubi schiacciati.
- Le normali vengono poi condizionate a `shadow_map` verso $\vec{L}_{\text{cal}}$ (`corrector_weight = 0.56`) rigorosamente *dentro* ogni sub-parte (zero blur attraverso i contorni), garantendo $N_z \ge 0.30$ e $\|\vec{N}\| = 1$.

### 7.4 `Step C` — Anti-Infection Confidence Gate & AO Pulita su Occhi/Fiamme
Per impedire che viste 3D imperfette sporchino mai gli sprite 2D con macchie scure irreali, Step C misura $r_{3D,\text{sh}} = \text{corr}(\text{sh}_{3D}, s_{2D})$ e applica una confidenza continua:
$$\text{conf}_{3D} = \text{clip}\!\left(\frac{r_{3D,\text{sh}}}{0.20},\; 0,\; 1\right), \qquad \text{sh}_{3D,\text{gated}} = 0.65\,(1 - \text{conf}_{3D}) + \text{sh}_{3D} \cdot \text{conf}_{3D}$$
- **Protezione Occhi ed Emissivi**: `MAT_EYE (4)` e `MAT_EMISSIVE (5)` sono esclusi dalla maschera proiettore `fg_mask` così che occhi o fiamme su layer MCSS superiori non proiettino mai aloni scuri sul viso o sul corpo.
- **AO Totale**:
  $$\text{occ}_{\text{total}} = \text{clip}\!\left(0.52\,\text{occ}_z + 0.36\,\text{occ}_{bw} + 0.24\,\text{occ}_{3D},\; 0,\; 0.65\right), \qquad \text{AO} = \text{clip}(1 - \text{occ}_{\text{total}},\; 0.35,\; 1.0)$$

![Anatomia passo-passo di Normal Map e AO su Samurott #503](images/06_stage3_normal_ao_anatomy.png)
*Costruzione dettagliata di Normal Map e AO (Samurott `#503`): 1. Vanilla → 2. Albedo De-Shaded → 3. Material ID (`organic`, `armor`, `claw`, `eye`, `outline`) → 4. Sub-Part fuse senza cuciture → 5. Normal Map V4 scolpita (volumi continui senza blur tra parti) → 6. Ambient Occlusion Step C → 7. Albedo con Micro-Dettagli → 8. Normal Atlas `256×128` rimappato per Eidos.*

---

## 8. Stage 4 — Preservazione Micro-Dettagli V4 (Contrasto Locale, Lineart 1–2 px, `eye_rim`)

**Codice**: [src/lighting/preserve_micro_details.py](../src/lighting/preserve_micro_details.py)

La pixel art si regge su dettagli strutturali di 1–2 px (linee delle orecchie, sopracciglia, solchi dell'armatura, spirali dorate di Emboar) che un de-shading piatto cancellerebbe. Lo Stage 4 li preserva senza allucinazioni con tre meccanismi:
1. **Step 1 — Contrasto Locale Relativo (`sh_nbr - sh_px >= 0.30`, `|ΔRGB| <= 12`)**: funziona identicamente su sprite a 2 toni e a 3 toni (midtone `-0.35`), incidendo vere valli di 1 px in `AO_v4` e micro-bevel opposti in `Normal_v4` con guardie anti-dither (`8-conn >= 2px` su corazza/occhi, `4-conn >= 2px` su organico).
2. **Step 1b — Lineart Strutturale Profonda 1–2 px (`shadow <= -0.60`, `thin_frac >= 0.85`)**: preserva la vera lineart interna scura da 1–2 px con l'**85% del pigmento originale**, scartando le ombre ampie (`thin_frac < 0.85`).
3. **Stage 4 `eye_rim`**: mantiene nitido il contorno di 1 px degli occhi esclusivamente in Stage 4 (mai in Stage 3a, dove frammenterebbe le normali del viso).

![Stage 4 Preservazione Micro-Dettagli e Lineart su Emboar #500](images/05_stage3_deshade_audit_emboar.png)
*Striscia di audit Stage 3/4 su Emboar (`#500`): le fiamme autoluminose (`mat=5`) restano brillanti mentre lo Step 1b preserva intatte le spirali dorate di 1–2 px e i bordi delle fiamme con l'85% del pigmento originale.*

---

## 9. Stage 5 — Cel-Shading Ibrido V4 (`w_match`), Cleanup Adattivo e Simulatore HTML5

**Codice**: [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py), [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py)

### 9.1 Segnale di Luce Ibrido e Quantizzazione Cel Adattiva
$$s_{\text{hybrid}} = w_{\text{match}}\,(\vec{N} \cdot \vec{L}_{\text{cal}}) + (1 - w_{\text{match}})\,(\vec{N} \cdot \vec{L}_{\text{dyn}}), \qquad \text{shade} = s_{\text{hybrid}} \cdot (0.48 + 0.52 \cdot \text{AO}_{v4})$$
$$L_{z,\text{eff}} = \text{clip}\!\left(w_{\text{match}} L_{\text{cal},z} + (1 - w_{\text{match}}) L_{\text{dyn},z},\; 0.25,\; 0.98\right), \qquad t_{\text{mid}} = 0.02 + 0.76\,L_{z,\text{eff}}$$
- **Organico (`mat=1`)**: 3 bande discrete (`Deep < t_mid - 0.25`, `Shadow < t_mid`, `Lit >= t_mid`).
- **Corazza / Artigli (`mat=2, 3`)**: 4 bande discrete (aggiunge `Catchlight >= t_mid + 0.22` opaco-gessoso).
- **Hue-Shift Anime e `boost_chroma`**: le ombre aumentano la saturazione (`1.12×` Shadow, `1.16×` Deep Shadow) e virano sul freddo (`(0.72, 0.70, 0.78)` in Matched/Day) mentre la banda Lit resta neutra e pulita (`(1.00, 1.00, 0.99)` / `(1.00, 0.99, 0.96)`).

### 9.2 Cleanup Adattivo su Macro-Superfici (Sempre Attivo)
Identico tra Python e JavaScript (nessun toggle manuale):
1. **Pass 1 (Orphan De-speckle)**: rimuove singoli pixel isolati solo su parti macroscopiche (`part_size >= 16 px`) con `AO >= 0.72`.
2. **Pass 2 (Boundary Anti-Jag)**: allinea un pixel di bordo alla maggioranza dei 4 vicini (`>= 3/4`) solo su parti grandi (`part_size >= 48 px`), quando `|shade - nearest_threshold| <= 0.06` E `AO >= 0.78`.

### 9.3 Foglio Studio 2×4 e Simulatore HTML5 Standalone a 360°
- **Foglio Studio 2×4** (esportabile on-demand con `--sheets` o in 1 click via `#exportSheetBtn` nell'HTML5):
  - Riga 1: `1. Vanilla BW` | `2. 2D Sub-Parts` | `3. Normal Map` | `4. AO Map`
  - Riga 2: `5. Final Matched` | `6. Final Day (w=0.45)` | `7. Final Sunset (w=0.45)` | `8. Final Night (w=0.45)`
- **Simulatore HTML5 (`demo/interactive_relight_demo.html`)**: orbita luce a 360° in tempo reale con preset (`Fixed`, `Day`, `Sunset`, `Night`, `Matched`), backlight rim automatico per $L_z < 0$, e blocco del trascinamento quando *"Show 3D Light Indicator"* è deselezionato.

![Stage 5 Foglio Studio 2×4: Samurott #503 Front](images/07_stage5_studio_sheet_samurott_front.png)
*Foglio Studio 2×4 — Samurott (`#503` Front): l'armatura a conchiglia (`mat=2`) riceve catchlight nitidi a 4 bande mentre pelliccia e pelle (`mat=1`) mantengono un cel-shading anime pulito a 3 bande su `Matched`, `Day`, `Sunset` e `Night`.*

![Stage 5 Foglio Studio 2×4: Samurott #503 Back](images/08_stage5_studio_sheet_samurott_back.png)
*Foglio Studio 2×4 — Samurott (`#503` Back): corazza dorsale smussata, solchi di 1–2 px preservati e illuminazione direzionale coerente con la vista Front.*

![Stage 5 Foglio Studio 2×4: Emboar #500 Front](images/09_stage5_studio_sheet_emboar_front.png)
*Foglio Studio 2×4 — Emboar (`#500` Front): il collare di fuoco emissivo (`mat=5`) rimane autoluminoso al 100% e proietta un rimbalzo caldo a bande cel su armatura e pelle anche in modalità `Night`.*

![Stage 5 Foglio Studio 2×4: Serperior #497 Front](images/10_stage5_studio_sheet_serperior_front.png)
*Foglio Studio 2×4 — Serperior (`#497` Front): la guida 3D arrotolata dallo Step B combinata con la continuità delle isole organiche scolpisce busto bicolore e coda come un unico volume tubolare continuo.*

---

## 10. Stage 6 — Integrazione Runtime in Eidos (Pacchetti `.esr`, GPU Multi-Backend e Controlli In-Game)

**Codice**: [export_eidos_assets.py](../export_eidos_assets.py)

Una volta superati tutti i gate deterministici, `export_eidos_assets.py` compila ogni Pokémon pronto in **pacchetti binari `.esr` (`ESR1`) pronti per la GPU** (`320` pacchetti su `160` config: `156` Gen 5 base + `3` varianti femminili + `1` Charizard di riferimento):
```bash
python3 export_eidos_assets.py --out ../eidos_data/remaster
```

### 10.1 Struttura del Pacchetto Binario `.esr` (`<monsno>[_f]_<front|back>.esr`)
- **Naming varianti femminili**: le specie con `"female": true` (`unfezant_f`, `frillish_f`, `jellicent_f`) ricevono automaticamente il suffisso `_f` (`521_f_front.esr`, `592_f_back.esr`, `593_f_front.esr`, ecc.).
- **Header Little-Endian da 52 byte (`<4sIIHHHHQ3f2f`)**:
  - `magic` (`4s`): `b"ESR1"`
  - `monsno` (`uint32`), `is_back` (`uint32`: `0=front`, `1=back`)
  - `atlas_w` (`256`), `atlas_h` (`128`), `asm_w`, `asm_h` (`uint16` × 4)
  - `atlas_alpha_hash` (`uint64`): hash deterministico **FNV-1a 64-bit** sulla bitmask alfa opaca `256×128`, per lookup $O(1)$ nella cache texture di Eidos.
  - `l_cal` (`3×float32`): vettore calibrato `L_cal`.
  - `flame_uv` (`2×float32`): centroide emissivo in `[0..1]`, oppure `(-1, -1)` se non emissivo.
- **4 Payload RGBA8 Grezzi Pronti per GPU**:
  1. `atlas_albedo` (`256 × 128 × 4`): albedo de-shaded + micro-dettagli V4 rimappato sull'atlas MCSS.
  2. `atlas_nrm_ao` (`256 × 128 × 4`): `R=Nx`, `G=Ny`, `B=AO`, `A=mat_code` (`0` organico/outline, `96` corazza, `128` artigli, `160` occhi, `240` emissivi).
  3. `asm_albedo` (`asm_w × asm_h × 4`): albedo assemblato frame-0 (per path statici / `eidos_spots`).
  4. `asm_nrm_ao` (`asm_w × asm_h × 4`): normal/AO/materiale assemblato frame-0.

### 10.2 Runtime Multi-Backend di Eidos e Controlli In-Game
- **Backend GPU Multipiattaforma**: Eidos esegue nativamente le stesse equazioni di cel-shading ibrido dello Stage 5 sia su **OpenGL / GLES3** sia su **SDL3 GPU** (**Vulkan**, **Direct3D 12**, **Metal**).
- **Distribuzione Android**: su dispositivi Android, Eidos carica automaticamente i pacchetti `.esr` da `$EIDOS_PUBLIC_DIR/remaster`.
- **Esclusione Ombre a Terra Monocromatiche & Flash**: le ombre a terra in battaglia e i flash monocromatici di danno/stato sono esclusi automaticamente dal relighting con normal map, preservando intatti gli effetti nativi di BW.
- **Impostazioni In-Game**:
  - **`Extras -> Sprite relighting`**: interruttore principale (`On` / `Off`) per confrontare in diretta sprite rimasterizzati e vanilla in battaglia.
  - **`Sprite lighting`**: `Auto` (segue l'orario del gioco) oppure override manuale (`Day` / `Sunset` / `Night`).

---

## 11. Come Abbiamo Reso il Sistema Resistente e Affidabile (Cronistoria dei Bug su Tutte le 156 Specie Gen 5)

Una pipeline sembra sempre "perfetta" su 2 Pokémon di test — la vera affidabilità nasce scalando su tutte le **156 specie base Gen 5 + 3 varianti femminili (318 viste Gen 5)**. Ogni caso limite reale incontrato è diventato una difesa architetturale permanente:

| # | Problema emerso sul campo | Specie colpite | Causa radice | Fix permanente implementato |
| :-: | :--- | :--- | :--- | :--- |
| **1** | Mesh caricata con `0 tris` | Tepig, Pignite | Il parser Collada leggeva solo `<triangles>`, ma gli export Blender/Ohana3DS usano `<polylist>` + `<vcount>` | Aggiunto `_extract_primitive_triangles` con fan-triangulation universale in `analyze_3d_models.py` e `inspect_species.py` |
| **2** | Crash `IndexError` in Step B | Victini | `solve_hybrid_pose` indicizzava vertici di 1 geometria con indici globali di 8 geometrie | Refactor di `FastSkinnedRig` e `parse_dae_with_world_ops` in `auto_pose.py` per N geometrie multi-skin |
| **3** | `seamless_false_splits=3` + falso prop `"Servine"` | Servine | 1) L'assorbimento micro-frammenti creava nuovi bordi `≥ 3px` dopo il merge; 2) il filtro `"vine"` scartava `"Servine"` | 1) Ciclo *Fixed-Point Merge Closure* (Step 4b) in `sculpt_v3.py`; 2) token prop specifici (`_lvine`, `_rvine`, `vine_`) + protezione nome specie |
| **4** | Modelli 3D sdraiati di 90° o capovolti di 180° | Victini, Emboar, Oshawott, Dewott (90°); Tepig (180°) | `parse_dae` ignorava `M_node` (`RotX(+90°)`) e `bind_shape_matrix` (`diag(1,-1,-1,1)`) | Aggiunto `_collect_geo_world_transforms` (`M_node @ BSM`) + migrazione primaria a `.glb` Draco (`glTF 2.0 §3.7.3.1` LBS) |
| **5** | Aura d'attacco che copriva le orecchie | Victini | `pm0494_00_AuraSkin_7_0` non riconosciuta come prop | Aggiunto `"auraskin"` ai token prop di `inspect_species.py` (`front IoU: 0.448 → 0.562`, `back IoU: 0.419 → 0.715`) |
| **6** | Palette finale "spenta" / desaturata | Emboar, Servine (tutti i config dichiarativi) | `base_rgb` mediava lit/shadow (`0.84–0.94×`) mentre il cel-shader usa `albedo` come banda Lit `1.00×` | Introdotto `"base_rgb": "lit:<idx>"` in `deshade_and_normal.py` + rampe calibrate `(1.00, 1.00, 0.99)` |
| **7** | Distorsione prospettica sul muso ("grandangolo") | Lillipup (e viste frontali ravvicinate) | Camera prospettica standard in Jolteon deformava le parti vicine all'obiettivo | Passaggio a camera **quasi-ortografica (`fov=4°`, `--lens 500`)** in `analyze_3d_models.py` e `render_3d_shadows_v2.py` |
| **8** | Coda di Serperior come "due tubi sovrapposti" + back IoU bassa | Serperior | 1) Outline decorativo interno di 1 px spezzava l'isola organica; 2) `.glb` privo di Step B nativo e pass back | 1) `organic_island` su `CURVED_TUBE`/`OVOID_VOLUME` + ponte 1 px same-`part_id`; 2) Step B nativo su `.glb` + **Back Step B pass** (`back IoU → 0.512`) |
| **9** | Perdita micro-dettagli 1–2 px (riccioli, linee orecchie, armatura) | Emboar, Pignite, Samurott, Lillipup | Soglia globale `shadow >= 0.0` ignorava midtone `-0.35` e confondeva lineart 1–2 px con ombre ampie | Introdotto contrasto locale relativo (`sh_nbr - sh_px >= 0.30`), Step 1b **Lineart Profonda 1–2 px** (85% pigmento) e `eye_rim` esclusivo in Stage 4 |
| **10** | Alone d'ombra attorno all'occhio di Snivy frontale | Snivy | `MAT_EYE` aveva `z_order` MCSS superiore al viso e proiettava `occ_z` sulla palpebra | Esclusi `MAT_EYE` e `MAT_EMISSIVE` da `fg_mask` in `compute_seamless_contact_ao_v3` (`sculpt_v3.py`) |
| **11** | *Gentle Cleanup V4* incoerente tra specie | Oshawott back vs Lillipup/Emboar | Il filtro manuale trattava piccole strisce come grandi superfici | Sostituito il toggle con **Adaptive Macro-Surface Cleanup** sempre attivo (`>= 16px / ao >= 0.72` e `>= 48px / ±0.06 / ao >= 0.78`) identico in Python e JS |
| **12** | `IndexError` su OAM MCSS fuori scala | `#635 Hydreigon` | Coordinate OAM `(ty+h)` / `(tx+w)` oltre i bordi dell'atlas `256×128` | Aggiunta maschera `in_atlas` bounds-checked + zero-pad in `assemble_frame0` (`src/extractor/extract_bw_sprites.py`) |
| **13** | Varianti di genere mancanti & 404 su download `.glb` | `#521 Unfezant (F)`, `#592 Frillish (F)`, `#593 Jellicent (F)` (+ file `-M.glb`) | Le varianti femminili stanno negli slot NARC `+1/+3` (front) e `+10/+12` (back), e `Pokemon-3D-api` separa `<id>-M.glb` / `<id>-F.glb` | Aggiunto supporto `--female` / `"female": true`, suffisso `_f` in `export_eidos_assets.py`, e fallback automatico `-M.glb` / `-F.glb` in `download_pokemon_3d_glb` |
| **14** | Falsi fallimenti di gate su sprite animati al Frame 0 | Specie animate Gen 5 | La posa idle di Frame 0 differisce leggermente dall'anteprima statica `96×96` (`0.85 <= static_IoU < 0.96`) | Aggiornato il gate in `run_pipeline.py` a `static_IoU >= 0.85` (con override `min_static_iou` e `[WARN]` sotto `0.96`) |
| **15** | Orientamenti `.glb` non dritti e inclinazione nodi Sketchfab/MMD | Vari modelli `.glb` Gen 5 | Assi radice non canonici o approssimazione rest-pose a singolo giunto | Introdotto LBS glTF per-vertice (`load_glb.py`) + **Step A0 recupero 24 orientamenti 90°** (`recover_global_orientation`) con margine rigoroso `+0.10 IoU` e `0.50 loss` |

---

## 12. Gate Deterministici: Perché Non Ci Fidiamo Mai "A Occhio"

Ogni esecuzione di `python3 run_pipeline.py --species <nome>` **termina con exit code ≠ 0** se anche un solo invariante matematico viene violato:

1. **`static_IoU >= 0.85`** (personalizzabile via `min_static_iou`; stampa `[WARN]` se `< 0.96`): conferma che il Frame 0 MCSS corrisponda allo sprite del gioco.
2. **`Nz >= 0.30` e `‖N‖ == 1.0`** (`atol = 1e-4`): vieta normali invertite o degenerate che causerebbero pixel neri/glitch nello shader.
3. **`AO ∈ [0.35, 1.00]`**: vieta occlusioni fuori intervallo o `NaN`.
4. **`seamless_false_splits == 0`**: zero cuciture artificiali tra pezzi MCSS dello stesso colore.
5. **`same_color_diff_material_seams == 0`**: zero confini incoerenti tra materiale organico e armatura sullo stesso colore.
6. **`atlas == 100%`**: ogni pixel opaco nell'Atlas MCSS `256×128` ha la propria normale scritta per `eidos`.
7. **`node --check` su `interactive_relight_demo.html`**: garantisce JavaScript incorporato valido al 100%.

---

## 13. Mappa dei File Principali del Progetto

| File | Ruolo |
| :--- | :--- |
| [README.md](../README.md) | Panoramica del repository, copertura e quick start |
| [AGENTS.md](../AGENTS.md) | Guida rapida (4 passi) per agenti IA |
| [docs/AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md) | Specifica tecnica compatta per agenti IA |
| [docs/HUMAN_MANUAL.md](HUMAN_MANUAL.md) | Manuale completo per umani (edizione inglese) |
| [docs/HUMAN_MANUAL_IT.md](HUMAN_MANUAL_IT.md) | **Questo manuale completo per umani (edizione italiana)** |
| [inspect_species.py](../inspect_species.py) | CLI atomico di ispezione (NARC + `--female` + `.glb` auto-download / `.DAE` + Step A/A0 + `pose_check.png`) |
| [run_pipeline.py](../run_pipeline.py) | CLI atomico end-to-end per singola specie + verifica gate |
| [export_eidos_assets.py](../export_eidos_assets.py) | Impacchetta tutti i config pronti in pacchetti binari `.esr` (`ESR1`) per `eidos` |
| [configs/](../configs/) | Configurazioni dichiarative JSON (160 file: 156 Gen 5 base + 3 varianti femminili + 1 riferimento) |
| [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py) | Decoder NARC/LZ10/LZ11/MCSS, slot varianti di genere e `assemble_frame0` bounds-checked |
| [src/model3d/load_glb.py](../src/model3d/load_glb.py) | Auto-download `.glb` Draco (fallback `-M.glb`/`-F.glb`), LBS per-vertice glTF 2.0 §3.7.3.1 e rig loader Step B |
| [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py) | Loader 3D unificato (`.glb`/`.DAE`) + bridge Jolteon quasi-ortografico (`fov=4°`) |
| [src/model3d/auto_pose.py](../src/model3d/auto_pose.py) | Step A Bounded Sweep + Step A0 Recupero 24 Orientamenti + Step B Hybrid LBS 6 stadi (Front + Back) |
| [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py) | De-shading dichiarativo (`"lit:<idx>"` / `"palette"`) + stima `L_orig` |
| [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py) | Merge Seamless (Step 4b) + Step A+ Multi-View + Normal Sculpting (`organic_island` + ponte 1 px) + Step C AO Gate |
| [src/lighting/preserve_micro_details.py](../src/lighting/preserve_micro_details.py) | Contrasto locale V4, lineart profonda 1–2 px (85% pigmento) e `eye_rim` Stage 4 |
| [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py) | Renderer Cel-Shading V4 Ibrido + Cleanup Adattivo + fogli studio 2×4 |
| [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py) | Generatore del simulatore HTML5 standalone a 360° |
