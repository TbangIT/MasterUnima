# Manuale Completo per Umani — Pipeline 3D-Guided per Sprite Pokémon Bianco & Nero (`MasterUnima`)

> **A chi è rivolto questo manuale**  
> Questo documento affianca le guide per agenti ([AGENTS.md](../AGENTS.md) e [AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md)) ed è scritto per **lettori umani** (edizione inglese: [HUMAN_MANUAL.md](HUMAN_MANUAL.md)), partendo da zero prerequisiti fino al livello intermedio/avanzato.  
> Ogni passaggio mantiene tre livelli di lettura:
> - **Livello 1 — Principiante**: analogie concrete, zero formule non spiegate.
> - **Livello 2 — Tecnico**: catena dei processi, motivazioni e differenze tra i metodi.
> - **Livello 3 — Esperto**: equazioni reali nel codice, range numerici e invarianti.

---

## Indice

1. [Il Problema: Illuminare una Pixel Art 2D](#1-il-problema-illuminare-una-pixel-art-2d)
2. [Glossario Essenziale](#2-glossario-essenziale)
3. [Architettura End-to-End, Confronto V4 vs V5 e Comandi](#3-architettura-end-to-end-confronto-v4-vs-v5-e-comandi)
4. [Stage 1 — Estrazione Sprite 2D e Animazioni (`NARC`, `MCSS`, `NCEC`)](#4-stage-1--estrazione-sprite-2d-e-animazioni-narc-mcss-ncec)
5. [Stage 2 — Ispezione (`--init-config`) e Guida 3D (`Step A`, `A0`, `B Hybrid`)](#5-stage-2--ispezione---init-config-e-guida-3d-step-a-a0-b-hybrid)
6. [Stage 3A — De-Shading con Protezione Bordi e Allineamento 3D→2D Protetto](#6-stage-3a--de-shading-con-protezione-bordi-e-allineamento-3d2d-protetto)
7. [Stage 3B — Merge Seamless, `HARD_ARMOR` 3D, `Step A+`, AO e `Step C`](#7-stage-3b--merge-seamless-hard_armor-3d-step-a-ao-e-step-c)
8. [Stage 4, 4b e 4c — Micro-Dettagli, Atlante Animato (`mepachi` + Multi-MC AO) e Zone Emissive](#8-stage-4-4b-e-4c--micro-dettagli-atlante-animato-mepachi--multi-mc-ao-e-zone-emissive)
9. [Stage 5 — Shading Ibrido, Preset Consigliati, Rim Materico e Bloom](#9-stage-5--shading-ibrido-preset-consigliati-rim-materico-e-bloom)
10. [Stage 6 — Esportazione `.esr` per `eidos`](#10-stage-6--esportazione-esr-per-eidos)
11. [Problemi Comuni Risolti e Comportamento a Risoluzione DS `1×`](#11-problemi-comuni-risolti-e-comportamento-a-risoluzione-ds-1)
12. [Guida ai Valori, Range e Telemetria](#12-guida-ai-valori-range-e-telemetria)
13. [Mappa dei File del Progetto](#13-mappa-dei-file-del-progetto)

---

## 1. Il Problema: Illuminare una Pixel Art 2D

### Livello 1 — Analogia per principianti
Uno sprite di *Pokémon Bianco e Nero* (Nintendo DS, `50×50`–`112×112` pixel) è un disegno piatto con ombre già dipinte nella palette. Se provi a illuminarlo muovendo una luce virtuale, l'intero disegno si schiarisce o si scurisce insieme come una figurina di cartone.

Per farlo reagire alla luce come un oggetto con volume servono **4 mappe dati nascoste**, allineate pixel per pixel:

| Mappa | Analogia semplice | Aspetto visivo |
| :--- | :--- | :--- |
| **Albedo (`De-Shaded`)** | Lo sprite senza le ombre dipinte a mano, con il colore puro del materiale. | Colori piatti e puliti, con bordi e dettagli strutturali protetti. |
| **Normal Map** | Una "bussola 3D" per ogni pixel che indica verso dove è orientata la superficie. | Immagine azzurro-lilla (`B > 128` = verso lo schermo). |
| **AO (`Ambient Occlusion`)** | Quanto ogni pixel è riparato in una piega o sotto un altro arto. | Scala di grigi (bianco = aperto, grigio scuro = fessura). |
| **Emissive Mask** | Quali pixel emettono luce propria (fiamme, rune, energia elettrica). | Solo zone luminose su sfondo nero. |

Una **mappa materiali** (`mat 1..6`) completa il quadro distinguendo pelle morbida, armatura rigida, artigli, occhi, emissivi e contorni.

### Livello 2 — Perché un approccio ibrido 3D+2D
- **Solo 2D**: tende all'"effetto cuscino" (gonfia la sagoma senza conoscere parti sovrapposte).
- **Solo 3D**: può divergere per pose neutre (T-pose), appendici sottili (creste, code lunghe) o prospettive artistiche tipiche della pixel art.

MasterUnima usa il modello 3D come guida anatomica, lasciando ai pixel 2D originali l'ultima parola attraverso guardie matematiche automatiche.

![Galleria MasterUnima V5 con i preset consigliati aggiornati](images/12_gen5_showcase_gallery.png)
*Galleria storica V5 su **12 specie Gen 5** (le 8 iconiche `Victini`, `Zoroark`, `Chandelure`, `Haxorus`, `Hydreigon`, `Volcarona`, `Reshiram`, `Genesect` + i 4 piloti `Emboar`, `Liepard`, `Golurk`, `Zekrom`), con riempimento uniforme `86%`, sfondo tinta unita scura + pavimento prospettico, `w_match = 0.25`, `Bloom = 0.40×` e `Dir Light = 0.10` (baseline pre-unificazione; il default attuale dello shader unificato [`cel_shader_v5.py`](../src/render/cel_shader_v5.py) è **`Dir Light = 0.14`**).*

---

## 2. Glossario Essenziale

### Formati Nintendo DS e Animazione
- **`NARC`**: archivio del gioco; `a/0/0/4` contiene gli sprite da battaglia (20 file per `monsno`: maschio `+0/+2, +9/+11`; femmina `+1/+3, +10/+12`; palette normale `+18`, shiny `+19`).
- **`NCLR` / `NCGR`**: `NCLR` è la palette 16 colori (`0` = trasparente); `NCGR` è la griglia `256×128` con gli indici di palette.
- **`Atlas` vs `Assembled`**: l'**Atlas** (`256×128`) contiene tutti i pezzi smontati; **Assembled** è lo sprite montato in posa Frame 0.
- **`MCSS`** (*Multi-Cell Sprite System*): il sistema scheletrico 2D di BW basato su 4 strutture:
  - **`NCEC`**: rettangoli di ritaglio nell'Atlas (corpo + rettangolo occhio).
  - **`NANR`**: sequenza temporale (cella, posizione, rotazione, scala) di un arto.
  - **`NMCR`**: gruppo multi-cella in ordine fronte→retro.
  - **`NMAR`**: ciclo di animazione che concatena più `NMCR`.
- **`mepachi`**: coppia di rettangoli nell'Atlas per il battito di palpebre (occhio aperto sopra, chiuso sotto).

### Geometria, Luce e Metriche
- **`GLB` / `Draco` / `DAE`**: formati 3D; `.glb` viene scaricato automaticamente con fallback `-M.glb` / `-F.glb`, `.DAE` (Collada) è supportato per archivi locali.
- **`LBS` (`Linear Blend Skinning`)**: deformazione dei vertici mediante ossa pesate (`M_j = W_j · IBM_j`).
- **`Jolteon`**: renderer 3D headless CPU (zero Blender) usato in modalità quasi-ortografica (`fov=4°` / `--lens 500`).
- **`EDT`**: distanza euclidea dal bordo più vicino, usata per modellare superfici convesse.
- **`IoU` (`Intersection over Union`)**: sovrapposizione tra due maschere (`intersezione / unione ∈ [0, 1]`).
- **`Chamfer Distance` (`Ch`)**: distanza media in pixel tra due contorni.
- **`Pearson r`**: correlazione lineare `∈ [-1, +1]` tra due segnali (es. ombra 3D vs ombra 2D).
- **`L_orig` / `L_cal`**: luce stimata sullo sprite (`L_orig`) e direzione calibrata di riferimento (`L_cal`).
- **`w_match`**: peso della componente `L_cal` nel cel-shading ibrido (`0` = luce libera, `1` = bloccata su `L_cal`).
- **`Case A / Case B`**: protezione dei bordi 1 px colorati (*sel-out*) durante il de-shading.
- **`Core-Mass Alignment` + `Shadow-Correlation Guard`**: riallineamento 3D→2D basato sulla massa centrale, protetto da doppia guardia (`+0.025 IoU` e `Δr_shadow >= -0.02`) con fallback esatto `zoom()`.
- **`Internal-Crease Cavity AO`**: occlusione nelle fessure interne tra pezzi vicini, esclusa dal contorno esterno.
- **`Multi-MC Contact AO`**: ombra di contatto `z_order` applicata anche alle celle non presenti in Frame 0 usando tutti i gruppi `NMCR`.
- **`Facing-Weighted Emissive Bounce`**: rimbalzo di luce emissiva sui pixel vicini pesato da `dot(N, dir_to_emissive)`.
- **`Grazing Rim` (`Dir Light`)**: sottile luce radente sul bordo interno (2 px) e sulle creste inclinate, differenziata per materiale (`mat 2/3`: `1.25 + 0.35·dark_t`, `mat 1`: `0.55`), default **`0.14`**.
- **`Paletti Percettivi` (*Luminance Guardrails*)**: limiti proporzionali di scurimento e schiarimento calibrati sulla luminanza del pixel (`deep_min`, `shad_min`, `l_min`, clamp finale `[y_min, y_max]`) per mantenere definizione su armature scure in `Night` senza schiarire la pelliccia nera opaca in `Day`.
- **`Ombre Hue-Safe` (*Hue-Safe Shadow Tinting*)**: miscela verso un'ombra neutro-ambrata sui toni gialli/oro caldi (`warm_y`) così da impedire viraggi verde-oliva sotto ombre fredde `Sunset`/`Night`.
- **`Coerenza Normale Bilaterale` (`smooth_normals_coherence`)**: smoothing 3×3 edge-preserving (`dot >= 0.90`) eseguito strettamente dentro la stessa coppia `(subpart_id, mat_id)`.
- **`inlaid_eye` Crater Fill**: riempimento degli occhi incassati nelle maschere EDT (`pmask_edt`, `organic_volume`, `armor_volume`, e dome delle celle) per evitare crateri/ombre anomale attorno alle orbite.
- **`HD zoom× Quad Rasterization` (`renderHdFrame`)**: rasterizzazione diretta dei quad ruotati MCSS alla risoluzione HD nativa (`W*zoom × H*zoom`, `imageSmoothingEnabled = false`), eliminando i pixel da 1 px che scompaiono in rotazione a `1×`.
- **`ESR2`**: formato binario aggiornato per `eidos` (header da **64 byte** con `flags` bitmask + payload opzionali `atlas_emissive` / `asm_emissive` RGBA8 e verifica `--verify`).

---

## 3. Architettura End-to-End, Confronto V4 vs V5 e Comandi

### Catena dei processi reale

La pipeline distingue un **Onboarding manuale una tantum (Step 0)** dalla catena automatica eseguita da `run_pipeline.py`:

![Mappa End-to-End MasterUnima V5 e bivi decisionali reali](images/00_pipeline_flowchart_it.png)
*Mappa completa sincronizzata a `run_pipeline.py`, `auto_pose.py` e `deshade_and_normal.py`: ingressi diretti `NARC → Stage 1` e `Modello 3D → Stage 2`, bivi condizionali `YES/NO` (`POSE_MISMATCH`, `Core-Mass` con guardia d'ombra / fallback `zoom()`, `emissive_zones`), dipendenza reale `Stage 2 → Stage 3A` e flussi `Stage 4 → 4b → 4c → Gate → 5a/5b/6`.*

### Perché esistono più step 3D (scelte ortogonali, non "toppe")

Una domanda frequente è se `Step A0`, `Step B`, `Core-Mass Alignment`, `Step A+` e `Step C` siano rimedi a cascata per risultati mediocri degli step precedenti. **Non lo sono**: ciascuno risolve un problema geometrico o artistico **indipendente e ortogonale**, e si **auto-salta** (`0 ms` o fallback esatto `zoom()`) quando non serve:

| Step | Problema ortogonale risolto | Quando si attiva / si salta |
| :--- | :--- | :--- |
| **`Step A0`** | Assi del file 3D esportati ruotati di 90°/180° | Solo se `POSE_MISMATCH = YES`; **saltato (`0 ms`)** se già dritto |
| **`Step B Hybrid`** | Modello 3D neutro / T-pose rispetto alla posa di battaglia | Solo se ancora disallineato dopo `A0`; **saltato (`0 ms`)** se già in posa |
| **`Step A`** | Scelta dell'angolazione globale migliore (`fov=4°`) | Sempre eseguito se `camera_mode = "auto"` |
| **`Core-Mass Alignment`** | Appendici sottili (es. creste, code lunghe) che falsano il *tight bbox* 3D | Solo se supera `+0.025 IoU` **e** `Δr_shadow >= -0.02`; altrimenti **fallback esatto `zoom()`** |
| **`Step A+ Multi-View (±12°)`** | "Prospettiva truccata" tipica della pixel art 2D (impossibile con una sola camera 3D) | Solo sulle singole sub-parti dove il guadagno supera `+0.06` (`+0.04` se `cov < 0.60`) |
| **`Step C Confidence Gate`** | Differenza artistica reale tra il modello 3DS e lo sprite DS del 2010 | Pesa dinamicamente `occ_3d` verso neutro (`conf = clip(r_3d_sh / 0.20, 0, 1)`) per non sporcare l'AO 2D |

### Cosa cambia tra V4 e V5 (sostituzioni e aggiunte)

La pipeline mantiene la stessa struttura a stadi della V4; la V5 **sostituisce** alcuni algoritmi locali e **aggiunge** due passaggi dedicati all'Atlas animato e agli emissivi:

| Componente | Approccio V4 (precedente) | Approccio V5 (attuale) | Tipo di modifica |
| :--- | :--- | :--- | :--- |
| **Estrazione MCSS** | Solo Frame 0 (`NCER`) | Frame 0 + animazioni complete (`NCEC/NANR/NMCR/NMAR`) | Aggiunta |
| **Onboarding CLI** | Tabella palette base | `--init-config`, rampe HSV, `EYE?` da delta `NCEC`, `EMISSIVE?`/`CREASE?` | Sostituzione |
| **De-Shading bordi** | Solo mappatura palette | Protezione bordi 1 px `Case A/B` conservativa | Aggiunta |
| **Allineamento 3D→2D** | Tight bounding box | *Core-mass* percentili + guardia `Δr_shadow >= -0.02` + fallback `zoom()` | Sostituzione |
| **Rilievo `HARD_ARMOR`** | Prevalenza bevel 2D | Fusione `0.42 3D + 0.33 armor_vol + 0.25 bevel` (`ov_frac >= 0.35`) | Sostituzione |
| **AO** | `occ_z + occ_bw + occ_3d` (solo F0) | Pesi aggiornati + cavità interne `occ_crease` + Multi-MC AO sulle celle animate | Sostituzione + aggiunta |
| **Atlas `256×128`** | Solo scatter F0 (`normal_atlas_v4.png`) | Stage 4b (`v5_atlas/`): celle `NCEC` + copia 1:1 occhi `mepachi` | Sostituzione |
| **Emissivi & Bloom** | Rimbalzo uniforme su `mat=5` | Stage 4c (`emissive_zones.py`) + bloom a doppio lobo orientato alle normali (`0.40×`) | Sostituzione + aggiunta |
| **Preset `Day/Sunset/Night`** | `w_match = 0.45` | **`w_match = 0.25`** (`fixed = 0.35`, `matched = 1.00`) | Aggiornamento |
| **Rim radente (`Dir Light`)** | Non presente | Rim 2 px differenziato per materiale (`mat 2/3`: `1.25 + 0.35·dark_t`, `mat 1`: `0.55`), default **`0.14`** | Aggiunta |
| **Shader V5 unificato** | Formule separate Python vs JS | Unico riferimento **`src/render/cel_shader_v5.py`** (`0/255` parità Python↔JS, `smoothstep(soft=0.022)`, ombre *hue-safe*, paletti percettivi, bloom protetto, zero loop CPU-only) | Sostituzione |
| **Rotazione quad (viewer)** | Campionamento `1×` (flicker su 1 px) | **`renderHdFrame()`** alla risoluzione nativa HD `zoom×` (zero pixel persi) | Sostituzione |
| **Export binario `.esr`** | `ESR1` (52 B, 4 payload) | **`ESR2`** (64 B + `flags` + payload emissivi RGBA8 opzionali + `--verify`) | Aggiornamento |
| **Output audit & legacy** | Strip 2×4, `cel_render_v2.py` | Strip **2×6**, telemetria 1-blocco, `--with-demo` opzionale, rimosso `cel_render_v2.py` | Semplificazione |

### Comandi essenziali

```bash
cd MasterUnima

# 1. Ispeziona una nuova specie e crea la bozza JSON (non sovrascrive senza --force)
python3 inspect_species.py --species <nome> --monsno <dex> --init-config

# 2. Esegui la pipeline completa (salta fogli 2x4 e monolite HTML 41 MB di default)
python3 run_pipeline.py --species <nome>
# Opzioni utili: --stage lighting | --sheets | --with-demo

# 3. Ricostruisci la simulazione leggera animata (60 FPS)
python3 src/render/build_pilot_animated_demo.py

# 4. Esporta pacchetti .esr (ESR2) per eidos e verifica round-trip
python3 export_eidos_assets.py --out ../eidos_data/remaster --verify
```

*(Variabili d'ambiente supportate da `src/paths.py`: `EIDOS_NARC`, `JOLTEON_BIN`, `HULLYEAH_BIN`.)*

---

## 4. Stage 1 — Estrazione Sprite 2D e Animazioni (`NARC`, `MCSS`, `NCEC`)

**Codice**: [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py)

1. Legge da `a/0/0/4` le risorse del Pokédex (`--monsno`), supportando anche `--female` (`+1/+3`, `+10/+12`).
2. `assemble_frame0` usa controlli sui limiti `in_atlas` con zero-pad per OAM oltre `256×128` (es. `#635 Hydreigon`).
3. Esporta `<view>_atlas.png`, `<view>_assembled.png`, `<view>_atlas_coords.npy`, `<view>_part_id.npy` e **`<view>_mcss_anim.json`** (`NCEC`, `NANR`, `NMCR`, `NMAR` fedeli ad `aletheia/src/game/arm9/mcss.c`).
4. Gate: `static_IoU >= 0.85` (override con `min_static_iou`, `[WARN]` sotto `0.96`).

![Stage 1: Estrazione MCSS esatta su Samurott #503](images/01_stage1_mcss_extraction.png)
*Atlas NCGR `256×128` grezzo → layer `part_id` → sprite montato al Frame 0.*

![Confronto varianti di genere: Unfezant e Jellicent (M/F)](images/11_gender_variants_comparison.png)
*Snapshot storico delle varianti femminili (`--female`, slot NARC `+1/+3`, `+10/+12`, modelli `-M.glb` / `-F.glb`) su `Unfezant #521` e `Jellicent #593`: `w_match = 0.25`, `eye_d = 0.0`, `atlas = 100%`, baseline `Dir Light = 0.10` (default attuale: **`0.14`**).*

---

## 5. Stage 2 — Ispezione (`--init-config`) e Guida 3D (`Step A`, `A0`, `B Hybrid`)

**Codice**: [inspect_species.py](../inspect_species.py) *(Step 0)*, [src/model3d/load_glb.py](../src/model3d/load_glb.py), [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py), [src/model3d/auto_pose.py](../src/model3d/auto_pose.py) *(Stage 2)*

Questa fase raccoglie due passaggi **distinti nel tempo**:

### Step 0 — Onboarding una tantum (`inspect_species.py --init-config`)
Si esegue **una sola volta per specie**, prima di `run_pipeline.py`, per leggere palette, celle `NCEC` e proporre la bozza `configs/<specie>.json` (mai sovrascritta senza `--force`):
- `EYE?`: indici colore che cambiano tra rettangolo occhio aperto e chiuso in `NCEC`.
- `RAMP#k`: raggruppamento HSV (hue `≤ 28°`, sat `≤ 0.35`) con mapping automatico `"lit:<idx>"`.
- `OUTLINE?` (`bg_touch ≥ 35%` o `luma < 45`), `CREASE?` (`45 ≤ luma < 75`), `EMISSIVE?` (`luma ≥ 155` e `sat ≥ 0.55`).

### Stage 2 — Guida 3D automatica (`run_stage_3d` dentro `run_pipeline.py`)
Usa esclusivamente la silhouette 2D estratta nello **Stage 1** per preparare la guida 3D (senza dipendere dal de-shading):
- **Camera quasi-ortografica (`fov=4°`, `--lens 500`)**: elimina la distorsione grandangolare sui render 3D.
- **`Step A`, `POSE_MISMATCH` & `Step A0`**: ricerca vincolata `front az ∈ [+12°, +48°]`, `back az ∈ [-160°, -122°]`, `el ∈ {4°, 12°, 20°}`. Il flag **`POSE_MISMATCH = YES`** scatta se e solo se **`|log(aspect_3d / aspect_2d)| > 0.45`** OPPURE **`fg_cov < 0.08`** OPPURE **`iou < 0.42`**. Solo in tal caso parte **Step A0**, che testa i 24 orientamenti di 90° e accetta la rotazione solo se `ΔIoU >= +0.10` **e** `Δloss >= 0.50` (`0 ms` di overhead sui modelli già dritti).
- **`Step B Hybrid`**: parte se dopo `A0` permane `POSE_MISMATCH = YES` (o se `pose_mode = "auto_hybrid"`). Risolutore cinematico LBS a 6 stadi (`Waist/Spine` con guardia `head_is_upright`, `Head`, `Crests/Arms` mascherati, `Tail base`, `Tail tip` max `±90°`, sweep finale + pass Back dedicato se `back IoU < 0.42`, mantenuto solo se `ΔIoU > +0.03`). Saltato in `0 ms` se il modello è già in posa.

*(Ogni step risolve un problema ortogonale descritto nella [Sezione 3](#perché-esistono-più-step-3d-scelte-ortogonali-non-toppe) e si auto-salta quando non necessario.)*

![Stage 2 Step A: Allineamento 3D Clay su Samurott #503](images/02_stage2_pose_check_stepA.png)
*`pose_check.png` (Step A): `2D Front | 3D Front | 2D Back | 3D Back`.*

![Stage 2 Step B Hybrid: Auto-Posing a 6 stadi su Serperior #497](images/03_stage2_stepB_autoposing_serperior.png)
*Step B Hybrid su Serperior (`#497`): modello 3D neutro → posa arrotolata automatica Front e Back.*

---

## 6. Stage 3A — De-Shading con Protezione Bordi e Allineamento 3D→2D Protetto

**Codice**: [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py), [src/lighting/sculpt_v2.py](../src/lighting/sculpt_v2.py)

### De-shading e classi materiale
- `"base_rgb": "lit:<idx>"` si usa solo tra gradini di luce e ombra della **stessa** superficie.
- Colori distinti, occhi, emissivi e lineart interne scure mantengono `"base_rgb": "palette"`.
- Classi `mat`: `1` organico, `2` armatura dura, `3` artigli/denti, `4` occhi, `5` emissivi, `6` contorni.

### Protezione bordi (`apply_border_preserving_deshade`)
- **Case A** (bordo *sel-out* 1 px sul lato illuminato): `0.72 × pal_rgb + 0.28 × lit_base_rgb`, protetto come `MAT_OUTLINE` (`shadow = -0.35`) con continuazione curva di 1 passaggio.
- **Case B** (bordo colorato 1 px sul lato in ombra, `luma >= 36.0`): `0.55 × pal_rgb + 0.45 × neutral_sibling`.

### Allineamento 3D→2D *Core-Mass* e posizione delle due guardie
`compute_3d_to_2d_transform` valuta la baseline (*tight bbox* endpoint-aligned di `scipy.ndimage.zoom`) e candidati basati su percentili `(5,95)`, `(8,92)`, `(12,88)` (con rapporto d'aspetto in `[0.72, 1.38]`) più un raffinamento locale.

Le guardie si attivano in **due punti diversi** della catena, perché in Stage 3A le ombre 3D (`sh3d`) non sono ancora state renderizzate:
1. **Dentro Stage 3A (`deshade_and_normal.py`)**: usa `ref_normal.npy` / `ref_mask.npy` prodotti dallo **Stage 2** e applica `align_3d_to_2d` con la sola guardia di silhouette **`IoU >= base_iou + 0.025`**, unicamente per stimare la luce originale `L_orig` e produrre `shadow_map.npy`.
2. **Nel ponte Stage 3A → Stage 3B (`_build_multiview_bank_3d` in `run_pipeline.py` + `sculpt_v3.py`)**: dopo che Jolteon renderizza le ombre clay 3D `sh3d` e le confronta con `shadow_map.npy`, si attiva la **doppia guardia completa** — `IoU >= base_iou + 0.025` **e** correlazione d'ombra `cand_r >= base_r - 0.02` (`Δr_shadow >= -0.02`).

In mancanza dei requisiti, la funzione ritorna `is_override = False` ed esegue il percorso esatto `scipy.ndimage.zoom()` con deriva `0.0000` (proteggendo sagome curve e sottili come `liepard_back`).

![Strip di audit 2×6 aggiornata su Samurott #503](images/04_stage3_deshade_audit_samurott.png)
*Nuova strip diagnostica 2×6 (`Vanilla | De-Shaded | Shadow | Normal V5 | AO V5 | Det+Emissive`) su Samurott (`#503`).*

---

## 7. Stage 3B — Merge Seamless, `HARD_ARMOR` 3D, `Step A+`, AO e `Step C`

**Codice**: [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py) *(alimentato da `_build_multiview_bank_3d` in [run_pipeline.py](../run_pipeline.py))*

- **Ponte 3A → 3B (`_build_multiview_bank_3d`)**: riceve la mesh 3D posata dallo Stage 2 e `shadow_map.npy` dallo Stage 3A, renderizza `sh3d` con Jolteon sulle 3 camere (`main`, `±12°`), applica `align_3d_to_2d` / `align_3d_shadow_to_2d` con la **doppia guardia (`+0.025 IoU` e `Δr_shadow >= -0.02`)** e fallback esatto `zoom()`, e conclude con **`Step A+` Multi-View (`±12°`, margine `+0.06`, oppure `+0.04` se `cov < 0.60`)**: risolve la "prospettiva truccata" della pixel art scegliendo per sub-parte tra camera centrale e due cugine (`0.65·cov + 0.35·max(0, corr)`).
- **`unify_same_color_materials`** (`same_color_diff_material_seams == 0`) e **`segment_seamless_subparts_v3`** con chiusura a punto fisso (`seamless_false_splits == 0`) *(eseguiti sia nel ponte per lo scoring `Step A+`, sia in `sculpt_v3.py`)*.
- **Macro EDT senza tappo artificiale sui grandi volumi**: raggi estesi (`rad_macro` fino a **`28.0` px**, `irad_macro` / `irad_m` fino a **`28.0` px**, `OVOID_VOLUME` macro più profondo) e blend 3D macro portato a **`0.22`** per dare rotondità continua a torsi/arti larghi.
- **`inlaid_eye` Crater Fill**: gli occhi incassati (`MAT_EYE & ~bg_near`) vengono colmati in `pmask_edt`, `organic_volume` e `armor_volume` così la trasformata EDT non scava crateri attorno alle orbite oculari (risolvendo le ombre anomale accanto agli occhi, es. Victini).
- **`HARD_ARMOR` 3D fusion**: unisce gli outline interni 1 px (`armor_volume`, $\vec{N}_{\text{vol}}$) e quando `ov_frac >= 0.35` fonde le tre componenti:

$$
\vec{N}_{\text{armor}} = \text{normalize}\left(0.42 \vec{N}_{3D} + 0.33 \vec{N}_{\text{vol}} + 0.25 \vec{N}_{\text{bevel}}\right)
$$

- **Coerenza normale bilaterale (`smooth_normals_coherence`)**: 1 passaggio 3×3 edge-preserving (`dot_thresh = 0.90`, ~25.8°) strettamente confinato dentro ogni `(subpart_id, mat_id)` per eliminare scalinature senza smussare gli spigoli vivi.

- **AO inter-parte e cavità interne**:
  - `occ_z` (contatto `z_order` tra sub-parti distinte, escludendo `MAT_EYE` e `MAT_EMISSIVE`): `0.38·d1 + 0.20·d2 + 0.32·sh1 + 0.22·sh2 + 0.12·sh3 + 0.24·d1_direct` (clip `0.92`).
  - `occ_crease` (solo su outline interni, esclusi i 2 px di bordo esterno): `0.20` su `MAT_HARD_ARMOR`, `0.10` su `MAT_ORGANIC`/`MAT_CLAW`, attenuata del `65%` in piena luce.
  - **`Step C`**: `conf_3d = clip(r_3d_sh / 0.20, 0, 1)`, `sh3d_gated = 0.65·(1 - conf_3d) + sh3d·conf_3d`.
  - Fusione finale: `occ_total = clip(0.64·occ_z + 0.42·occ_bw + 0.30·occ_3d + occ_crease, 0, 0.65)`, `AO ∈ [0.35, 1.0]`.

![Anatomia V5 passo-passo su Samurott #503](images/06_stage3_normal_ao_anatomy.png)
*Costruzione aggiornata su Samurott Front: 1. Vanilla → 2. De-Shaded V5 → 3. Material ID → 4. Sub-Parts → 5. Normal V5 → 6. AO V5 → 7. Micro-Details → 8. Normal Atlas V5 `256×128`.*

---

## 8. Stage 4, 4b e 4c — Micro-Dettagli, Atlante Animato (`mepachi` + Multi-MC AO) e Zone Emissive

Il flusso dati procede per **sovrapposizione non distruttiva** dal Frame 0 all'intero Atlas animato:
`Stage 4 (Frame 0 assemblato in v4_detail/)` → `Stage 4b (scatter 1:1 di F0 + completamento delle sole celle non-F0 in v5_atlas/)` → `Stage 4c (maschera emissiva su v5_atlas/ senza toccare le normali)`.

### Stage 4 — Micro-dettagli su Frame 0 (`src/lighting/preserve_micro_details.py`)
Opera esclusivamente sullo **sprite Frame 0 assemblato** (`v4_detail/`): contrasto locale relativo (`sh_nbr - sh_px >= 0.30`, `|ΔRGB| <= 12`), lineart strutturale profonda 1–2 px (`shadow <= -0.60`, `thin_frac >= 0.85`, 85% pigmento) e `eye_rim` dedicato.

![Strip di audit 2×6 aggiornata su Emboar #500](images/05_stage3_deshade_audit_emboar.png)
*Strip diagnostica 2×6 su Emboar (`#500`): l'ultima colonna evidenzia in ambra la maschera emissiva isolata su criniera e barba (senza coinvolgere i riccioli dorati della cintura).*

### Stage 4b — Atlante completo `NCEC` V5 (`src/lighting/atlas_cells.py`)
Scrive `out/lighting/<specie>/v5_atlas/`:
1. **Scatter 1:1 di F0**: copia fedelmente nell'Atlas `256×128` i pixel già rifiniti in `v4_detail/` senza ricalcolarli.
2. **`unify_same_color_materials` su tutti i passaggi (Pass 1, 2 e 3)**: azzera le cuciture di materiale sull'intero Atlas `256×128` (`atlas_seams = 0`).
3. **Pass 1 (`mepachi` occhi)**: isola `eye_delta`, promuove sclera/iride a `MAT_EYE` e **copia 1:1 identicamente** normali e AO sui pixel invariati tra aperto e chiuso (`max_eye_identical_nrm_diff == 0.0`, `max_eye_identical_ao_diff == 0.0`).
4. **Pass 2–3 (celle body non-F0 e isole)**: in Pass 2a l'estrapolazione da F0 (`src_f0`) usa **solo** pixel strutturali interni (escludendo `MAT_OUTLINE`, `MAT_EYE`, `MAT_EMISSIVE`). `_compute_cell_dome_and_ao` fa bridging sia degli outline interni 1 px sia degli **`inlaid_eye`**, applica curvatura distinta per materiale (`MAT_HARD_ARMOR`: `grad=1.65`, `nz = 0.56 + 0.24·u`; `MAT_ORGANIC`: `grad=1.45`, `nz = 0.64 + 0.24·u`), applica `occ_bw` + `occ_crease`, esegue **`smooth_normals_coherence(dot_thresh=0.90)`** e i micro-dettagli Stage 4.
5. **Pass 4 (`_apply_multi_mc_contact_ao`)**: assembla ogni gruppo `NMCR` (più celle alternate in `NANR`) e calcola la AO di contatto `z_order` applicandola **solo** alle celle non-F0 (senza toccare F0, occhi chiusi, `MAT_EYE` o `MAT_EMISSIVE`), escludendo da `d1_direct` i giunti continui con stesso materiale e albedo piatto quasi identico (`max|ΔRGB| <= 2`).

### Stage 4c — Zone Emissive (`src/lighting/emissive_zones.py`)
Lavora **sopra** `v5_atlas/` tramite `emissive_zones` in `configs/<specie>.json`:
- `mode: "cells"` quando lo stesso colore compare anche in parti non luminose (es. Emboar).
- `mode: "palette"` quando gli indici sono unici (es. Golurk, Zekrom).
- Supporta `palette_indices` (`alpha=255`) e opzionali `soft_palette_indices` (`alpha=90`).
- Ripristina i colori originali e `AO = 1.0`, imponendo `emissive_normal_diff == 0.0`.

![Confronto animazione full-atlas V5: occhi mepachi 1:1 e continuità AO multi-MC su Liepard #510](images/15_v5_animation_eyes_multimc.png)
*Stage 4b su `Liepard #510 Front` (`Day w_match = 0.25`, riempimento `86%`, snapshot baseline `Dir Light = 0.10`): copia 1:1 tra occhio aperto e chiuso **`mepachi`** (**`eye_d = 0.0`**) e continuità tra i gruppi `MC 2 (t=41)`, `MC 0 (t=42)` e `MC 1 (t=162)` con **Multi-MC Contact AO** (`LEGS Nz_p10: 0.879 → 0.867`, `LEGS luma: 108.0 → 108.0`).*

![Confronto A/B Emissivi e Bloom orientato alle normali (OFF vs ON 0.40×)](images/13_v5_emissive_bloom_ab.png)
*Stage 4c + bloom su `Night` (`w_match = 0.25`, sfondo scuro uniforme, snapshot baseline `Dir Light = 0.10`): confronto tra `Vanilla BW`, `Emissive Mask`, **`V5 Bloom OFF`** e **`V5 Bloom ON (0.40×)`**. Selettività direzionale `toward / away`: `Emboar 5.72×` (`mode: "cells"`, `1932b/758s`), `Golurk 5.43×` (`mode: "palette"`, `239b/0s`), `Zekrom 2.53×` (`palette+soft`, `388b/411s`). Normal map invariata (`emissive_normal_diff = 0.0`).*

---

## 9. Stage 5 — Shading Ibrido, Preset Consigliati, Rim Materico e Bloom

**Codice**: [src/render/cel_shader_v5.py](../src/render/cel_shader_v5.py) *(riferimento unico Python↔JS)*, [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py), [src/render/build_pilot_animated_demo.py](../src/render/build_pilot_animated_demo.py), [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py)

### Equazione ibrida, bande `smoothstep` e preset unificati (`PRESETS_V5`)
$$s_{\text{hybrid}} = w_{\text{match}} (\vec{N}\cdot\vec{L}_{\text{cal}}) + (1 - w_{\text{match}}) (\vec{N}\cdot\vec{L}_{\text{dyn}}), \qquad \text{shade} = s_{\text{hybrid}} \cdot ((1 - w_{\text{ao}}) + w_{\text{ao}} \cdot \text{AO})$$

Con `ez_pos = clamp(e.z, 0.15, 0.98)`: `t_mid = 0.20 + 0.56·ez_pos`, `t_deep = max(0.04, t_mid - 0.26)`, `t_catch = min(0.93, t_mid + 0.20)` e transizioni nitide `smoothstep(soft = 0.022)`. Lo shader è **rigorosamente per-pixel** (più maschera alfa `near_sil` da 2 px), senza loop CPU-only sui vicini: questo garantisce parità **0/255** tra Python e JS e porting diretto 1:1 a GLSL/HLSL in `eidos`.

| Preset | `Azimuth` / `Elevation` | `w_match` | `bloom_mult` | `light` / `shadow` / `deep` | Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Fixed`** | `0°` / `+55°` | `0.35` | `0.35` | `(1.02,1.02,1.00)` / `(0.74,0.72,0.80)` / `(0.56,0.54,0.66)` | Luce quasi zenitale fissa (`bright=1.10`, `aoWeight=0.56`). |
| **`Day`** | `+48°` / `+35°` | **`0.25`** | `0.25` | `(1.00,0.99,0.96)` / `(0.72,0.70,0.78)` / `(0.54,0.52,0.64)` | Luce diurna reattiva e pulita. |
| **`Sunset`** | `+50°` / `+14°` | **`0.25`** | `0.70` | `(0.98,0.82,0.66)` / `(0.48,0.42,0.64)` / `(0.34,0.29,0.50)` | Ombre fredde violacee + rim caldo (`0.22`). |
| **`Night`** | `-38°` / `+44°` | **`0.25`** | `1.00` | `(0.76,0.82,0.94)` / `(0.40,0.44,0.64)` / `(0.28,0.31,0.48)` | Toni lunari freddi + rim azzurro (`0.20`). |
| **`Matched`** | `0°` / `+30°` | `1.00` | `0.25` | `(1.00,1.00,0.99)` / `(0.72,0.70,0.78)` / `(0.54,0.52,0.64)` | Riferimento fedele alla luce calibrata `L_cal`. |

### Garanzie percettive dello shader unificato (`cel_shader_v5.py`)
- **Ombre Hue-Safe (`warm_y`)**: `warm_y = smoothstep(0.08, 0.35, R-B) · smoothstep(0.28, 0.65, G)` miscela al `60%` le ombre fredde verso una tinta neutro-ambrata, impedendo ai gialli/oro caldi (Emboar, Liepard, Samurott, Victini) di virare al verde-oliva in `Sunset`/`Night`.
- **Paletti percettivi proporzionali (zero patina grigia)**:
  - Pavimenti proporzionali d'ombra: `deep_min = 0.36 + 0.30·dark_t`, `shad_min = 0.50 + 0.28·dark_t`.
  - Sollevamento proporzionale della banda luce su superfici scure (`l_min = 0.80 + 0.16·dark_t`) e *headroom* sulle alte luci (`1 - 0.06·hi_w`).
  - **Catchlight selettivo per materiale**: i riflessi luminosi accentuati si applicano a `MAT_HARD_ARMOR` / `MAT_CLAW`, lasciando ricca e profonda la pelliccia nera opaca (Emboar).
  - **Guardrail finale di luminanza**: clamp preservando la tinta in `[y_min, y_max]` con `y_min = luma·(0.32 + 0.30·dark_t)` e `y_max = min(1.0, luma·(1.36 - 0.18·hi_w) + (0.14 se hard else 0.05))`.
  - **Contorni `mat = 6`**: completamente esclusi da paletti, rim e bloom.

### Due output distinti nello Stage 5
- **Stage 5a — Fogli studio statici 2×4 (`cel_render_v4_hybrid.py`, `--sheets` / `--stage render`)**: assembla il Frame 0 direttamente da **`v5_atlas/`** (inclusi `emissive_rgba`, `bloom_radius`, `bloom_strength`) e lo renderizza attraverso **`cel_shader_v5.py`** nei preset `Matched` (`w_match = 1.00`) e `Day / Sunset / Night` (`w_match = 0.25`) con bloom a doppio lobo protetto. *(L'opzione `--with-demo` usa invece `build_interactive_demo.py` per rigenerare il monolite statico opzionale da 41 MB.)*
- **Stage 5b — Simulatore animato V5 (`build_pilot_animated_demo.py` → `demo/pilot_animated.html` + `demo/pilot_data.js`)**: **scopre automaticamente** tutte le specie con `v5_atlas/` complete ordinate per `monsno`, usa lo specchio ES/JS 1:1 di `cel_shader_v5.py` (**`0/255` parity**), **renderizza i quad ruotati in HD nativo (`renderHdFrame()`, `W*zoom × H*zoom`, `imageSmoothingEnabled = false`)** eliminando il flicker dei pixel da 1 px in rotazione, e aggiunge un *floor glow* sfumato sotto il Pokémon.

### Effetti consigliati in `pilot_animated.html` e `cel_shader_v5.py`
- **`Dir Light Intensity`: `0.14`** *(range `0.00..1.50`)* — rim sul bordo interno di 2 px e sulle creste inclinate, differenziato tra materiali duri (`mat 2/3`: **`1.25 + 0.35·dark_t`**) e organici (`mat 1`: **`0.55`**).
- **`Bloom Intensity`: `0.40×`** *(range `0.00×..2.00×`)* — doppio lobo separabile protetto: **zero spill** su `MAT_OUTLINE (6)` e `MAT_EYE (4)`, spill sul corpo `0.65·facing`, core `0.20`, alone `max_b^0.85 · gain · 0.85` e attenuazione dello screen-halo a `0.35×` sui pixel corpo opachi non emissivi (`0.0` su outline/occhi).

![Foglio studio 2×4 aggiornato: Samurott Front](images/07_stage5_studio_sheet_samurott_front.png)
![Foglio studio 2×4 aggiornato: Samurott Back](images/08_stage5_studio_sheet_samurott_back.png)
![Foglio studio 2×4 aggiornato: Emboar Front](images/09_stage5_studio_sheet_emboar_front.png)
![Foglio studio 2×4 aggiornato: Serperior Front](images/10_stage5_studio_sheet_serperior_front.png)
*Fogli studio 2×4: `Samurott Front/Back` e `Emboar Front` sono rigenerati con il nuovo shader unificato **`cel_shader_v5.py`** direttamente da `v5_atlas/` (`w_match = 0.25`, `Dir Light = 0.14`, paletti percettivi, ombre hue-safe e bloom protetto `0.40×`). `Serperior Front` mostra la baseline V5 precedente.*

![Confronto A/B luce radente Dir Light differenziata per materiale (OFF vs ON 0.10)](images/14_v5_dirlight_rim_ab.png)
*Snapshot storico A/B su `Day` (`w_match = 0.25`, `Bloom = 0.00×`, baseline `Dir Light = 0.10` / `1.12×` vs `0.72×`): nello shader unificato attuale il default è **`Dir Light = 0.14`** con moltiplicatori `1.25 + 0.35·dark_t` (`mat 2/3`) e `0.55` (`mat 1`).*

---

## 10. Stage 6 — Esportazione `.esr` per `eidos`

**Codice**: [export_eidos_assets.py](../export_eidos_assets.py)

`export_eidos_assets.py` preferisce automaticamente `v5_atlas/` quando disponibile e genera `<monsno>[_f]_<front|back>.esr` nel nuovo formato **`ESR2`**:
- **Header little-endian da 64 byte (`<4sIIHHHHQ3f2fffII`)**: `magic="ESR2"`, `monsno`, `flags` (`bit 0 = is_back`, `bit 1 = is_female`, `bit 2 = has_emissive`), dimensioni atlas/assemblato, hash **FNV-1a 64-bit** sulla bitmask alfa `256×128`, `L_cal`, `flame_uv`, `bloom_radius`, `bloom_strength`, `emissive_bright_px`, `emissive_soft_px`.
- **4 payload RGBA8 base**: `atlas_albedo`, `atlas_nrm_ao` (`R=Nx, G=Ny, B=AO, A=mat_id_code`), `asm_albedo`, `asm_nrm_ao`.
- **2 payload RGBA8 emissivi condizionali** *(solo quando `flags & 4`)*: `atlas_emissive`, `asm_emissive`.
- **Flag `--verify`**: verifica *round-trip* di header, dimensione esatta del file, hash FNV-1a, limiti normal/AO e conteggio pixel emissivi (`bright`/`soft`). *(Nota: il loader runtime di `eidos` dovrà essere aggiornato da `ESR1` a `ESR2` per leggere i payload emissivi.)*

---

## 11. Problemi Comuni Risolti e Comportamento a Risoluzione DS `1×`

| Sintomo / Caso limite | Causa | Soluzione attiva |
| :--- | :--- | :--- |
| `<polylist>` con `0 tris`, modelli ruotati 90°/180°, `AuraSkin`, OAM fuori `256×128`, `NCEC` con `16/17` celle | Formati eterogenei Collada/GLB, sprite enormi e collisione tra `count=0x10/0x11` e header LZ10/LZ11 (`zoroark`, `haxorus`, `hydreigon`) | Triangolazione fan, `M_node @ BSM`, filtro prop, zero-pad `in_atlas`, controllo `count * 48 + 16 == len(raw)` prima di `decompress_lz`, Step A0 24 orientamenti |
| Bordi colorati 1 px mangiati dal de-shading | Flattening uniforme sul profilo | `apply_border_preserving_deshade` (`Case A/B`) |
| Cuciture sugli occhi durante il blink | Mancata coerenza tra frame aperto e chiuso | `atlas_cells.py` copia 1:1 sui pixel identici (`eye_d = 0.0`) |
| Creste/code lunghe che sballano il bounding box 3D | Scaling sul tight-bbox esterno | *Core-mass* percentili + guardia `Δr_shadow >= -0.02` + fallback esatto `zoom()` |
| Differenza di ombre/normali tra keyframe `MC 2 → MC 0` | Celle non-F0 elaborate isolate senza contesto `z_order` | Cupola calibrata su F0 + Pass 4 `_apply_multi_mc_contact_ao` |
| **Ombra anomala accanto agli occhi (es. Victini)** | Occhi incassati (`MAT_EYE`) trattati come vuoti nella EDT, creando crateri sulle orbite | **`inlaid_eye` crater-fill** in `sculpt_v3.py` e `_compute_cell_dome_and_ao` (`atlas_cells.py`) |
| **Gialli/oro che virano al verde-oliva in `Sunset`/`Night`** | Moltiplicazione diretta con ombre fredde blu/viola | **Ombre Hue-Safe (`warm_y`)** in `cel_shader_v5.py` (blend 60% verso neutro-ambrato sui toni caldi) |
| **Armature scure schiacciate di notte / pelliccia nera sbiadita di giorno (Zekrom / Emboar)** | Lift additivo piatto o assenza di floor proporzionali per luminanza | **Paletti percettivi proporzionali** (`deep_min`, `shad_min`, `l_min`, clamp `[y_min, y_max]`) + catchlight selettivo per materiale |
| **Alone bloom che appanna volti, sopracciglia o bordi fiamma** | Spill emissivo e screen-halo non mascherati per materiale | **Bloom protetto**: zero spill/halo su `MAT_OUTLINE (6)` e `MAT_EYE (4)`, `0.65×` spill corpo e `0.35×` halo su corpo opaco non emissivo |
| **Pixel larghi 1 px che "compaiono/scompaiono" su teste ruotate (es. fronte di Liepard)** | Campionamento `GL_NEAREST` su griglia **`1×` (`256×192` DS)** durante la rotazione dei quad | A `1×` DS il flicker è identico tra Vanilla e V5 (tutti i pixel sono al 100% nell'Atlas). In **`pilot_animated.html`** il problema è ora **risolto** con **`renderHdFrame()`** alla risoluzione nativa HD `zoom×`, come in `eidos` a scala HD. |

---

## 12. Guida ai Valori, Range e Telemetria

| Metrica | Range teorico | Range sano | Direzione migliore | Cosa misura |
| :--- | :---: | :---: | :---: | :--- |
| **`static_IoU`** | `0.00 – 1.00` | `0.96 – 1.00` (`>= 0.85` min) | **↑ Più alto** | Fedeltà Frame 0 MCSS rispetto allo sprite statico del gioco |
| **`IoU_3d`** | `0.00 – 1.00` | `0.50 – 0.80` (pose curve: `>= 0.30`) | **↑ Più alto** | Sovrapposizione tra maschera 3D e silhouette 2D |
| **`StepC conf`** | `0.00 – 1.00` | `0.70 – 1.00` | **↑ Più alto** | Affidabilità dell'ombra 3D (se bassa, lo scudo la riduce da solo) |
| **`r_3d_sh`** | `-1.00 – +1.00` | `>= +0.20` | **↑ Più alto** | Correlazione tra ombra 3D e ombra 2D disegnata |
| **`r_raw / r_smooth`** | `-1.00 – +1.00` | `0.65 – 0.94` | **↑ Più alto** | Aderenza della Normal Map alle ombre originali rispetto a `L_cal` |
| **`Nz_min`** | `0.00 – 1.00` | `0.35 – 0.80` (gate `>= 0.30`) | **↔ Equilibrio** | Inclinazione massima consentita (mai `< 0.30`) |
| **`Nz_p10`** | `0.00 – 1.00` | `0.76 – 0.90` | **↔ Equilibrio** | Curvatura del 10% di pixel più inclinati |
| **`AO mean`** | `0.35 – 1.00` | `0.76 – 0.91` | **↔ Equilibrio** | Luminosità media AO (`> 0.93` = piatta, `< 0.70` = troppo scura) |
| **`AO p10`** | `0.35 – 1.00` | `0.50 – 0.75` | **↔ Equilibrio** | Profondità delle pieghe principali |
| **`AO std`** | `0.00 – 0.30` | `0.10 – 0.19` | **↔ Equilibrio** | Contrasto tra zone aperte e fessure |
| **`border A / B`** | `0 – N px` | Dipende dallo sprite | **Informativo** | Pixel di bordo salvati (`A` in luce, `B` in ombra) |
| **`em b / s`** | `0 – N px` | `0` se non emissivo | **Informativo** | Pixel emissivi pieni (`b`) e morbidi (`s`) nell'Atlas |
| **`eye_d`** | `>= 0.0` | **`0.0`** | **↓ Deve essere `0.0`** | Differenza normal/AO sui pixel occhio invariati tra aperto e chiuso |
| **`emissive_nrm_diff`** | `>= 0.0` | **`0.0`** | **↓ Deve essere `0.0`** | Alterazione indesiderata della Normal Map sulle zone emissive |
| **`splits / seams`** | `0 – N` | **`0`** | **↓ Deve essere `0`** | Cuciture MCSS o di materiale (F0) non permesse |
| **`atlas_seams`** | `0 – N` | **`0`** | **↓ Deve essere `0`** | Cuciture di materiale verificate sull'intero Atlas `256×128` |
| **`Python↔JS parity`** | `0 – 255` | **`0/255`** (`<= 1/255`) | **↓ Deve essere `0`** | Scarto massimo per canale tra `cel_shader_v5.py` e JS `shadeBuffer` su tutti i 5 preset |
| **`atlas cov`** | `0% – 100%` | **`100.0%`** | **↑ Deve essere `100%`** | Copertura di normali/AO su tutti i texel opachi dell'Atlas |
| **`w_match`** (`Day/Sunset/Night`) | `0.00 – 1.00` | **`0.25`** (`0.35` Fixed, `1.00` Matched) | **↔ Equilibrio** | Bilanciamento tra luce originale `L_cal` e luce dinamica |
| **`Dir Light Intensity`** | `0.00 – 1.50` | **`0.14`** | **↔ Equilibrio** | Luce radente sui bordi interni/creste (leggibile senza bruciare) |
| **`Bloom Intensity`** | `0.00× – 2.00×` | **`0.40×`** | **↔ Equilibrio** | Intensità bloom colorato e riflesso a pavimento |
| **`toward/away bounce`** | `>= 1.00×` | `>= 2.5×` | **↑ Più alto** | Rapporto spill emissivo verso la sorgente vs lato opposto |

Esempio reale di output `verify_gates`:
```text
[GATE PASS zekrom/front] static=1.0000 IoU_3d=0.533 conf=1.00 r_raw=0.724 | AO=0.824(p10=0.604,std=0.154) | border=A63/B0 em=388b/411s eye_d=0.0 splits=0 atlas=100%
```

---

## 13. Mappa dei File del Progetto

| File | Ruolo |
| :--- | :--- |
| [AGENTS.md](../AGENTS.md) | Guida rapida per agenti IA |
| [docs/AGENT_PLAYBOOK.md](AGENT_PLAYBOOK.md) | Specifica tecnica completa per agenti IA |
| [docs/HUMAN_MANUAL.md](HUMAN_MANUAL.md) | Manuale completo per umani (EN) |
| [docs/HUMAN_MANUAL_IT.md](HUMAN_MANUAL_IT.md) | **Questo manuale completo per umani (IT)** |
| [inspect_species.py](../inspect_species.py) | Ispezione specie, download `.glb`, `EYE?` NCEC, rampe HSV, `EMISSIVE?` e `--init-config` |
| [run_pipeline.py](../run_pipeline.py) | Pipeline singola specie, guardia ombra, telemetria 1-blocco e strip `2×6` |
| [export_eidos_assets.py](../export_eidos_assets.py) | Export binario `.esr` (**`ESR2`**, 64 B + emissivi opzionali + `--verify`), preferisce `v5_atlas/` |
| [src/extractor/extract_bw_sprites.py](../src/extractor/extract_bw_sprites.py) | Decoder NARC/MCSS + animazioni `NCEC/NANR/NMCR/NMAR` |
| [src/model3d/load_glb.py](../src/model3d/load_glb.py) | Download `.glb` Draco e LBS rest-pose glTF 2.0 |
| [src/model3d/analyze_3d_models.py](../src/model3d/analyze_3d_models.py) | Bridge Jolteon quasi-ortografico (`fov=4°`) |
| [src/model3d/auto_pose.py](../src/model3d/auto_pose.py) | Step A, Step A0 e Step B Hybrid LBS 6 stadi |
| [src/lighting/deshade_and_normal.py](../src/lighting/deshade_and_normal.py) | De-shading dichiarativo, `Case A/B` e `compute_3d_to_2d_transform` |
| [src/lighting/sculpt_v2.py](../src/lighting/sculpt_v2.py) | Helper condivisi e `align_3d_shadow_to_2d` sincronizzato |
| [src/lighting/sculpt_v3.py](../src/lighting/sculpt_v3.py) | Merge seamless, macro EDT `24–28 px`, `inlaid_eye` fill, `smooth_normals_coherence`, `HARD_ARMOR` 3D, AO contatto/cavità, Step C |
| [src/lighting/preserve_micro_details.py](../src/lighting/preserve_micro_details.py) | Contrasto locale, lineart 1–2 px e `eye_rim` |
| [src/lighting/atlas_cells.py](../src/lighting/atlas_cells.py) | Stage 4b: Atlante V5, `unify_same_color_materials`, occhi `mepachi` 1:1, dome per materiale + `coherence` e Multi-MC AO seamless |
| [src/lighting/emissive_zones.py](../src/lighting/emissive_zones.py) | Stage 4c: isolamento dichiarativo `emissive_zones` |
| [src/render/cel_shader_v5.py](../src/render/cel_shader_v5.py) | **Shader V5 unificato** (`0/255` Python↔JS): paletti percettivi, ombre hue-safe, `Dir Light=0.14`, bloom protetto |
| [src/render/cel_render_v4_hybrid.py](../src/render/cel_render_v4_hybrid.py) | Wrapper `cel_shader_v5.py` e fogli studio 2×4 da `v5_atlas/` |
| [src/render/build_pilot_animated_demo.py](../src/render/build_pilot_animated_demo.py) | Viewer animato V5 (auto-discovery, `renderHdFrame()` HD `zoom×`, `Dir Light=0.14`, `Bloom=0.40×`, `0/255` parity) |
| [src/render/build_interactive_demo.py](../src/render/build_interactive_demo.py) | Generatore viewer statico completo (`w_match=0.25`) |
