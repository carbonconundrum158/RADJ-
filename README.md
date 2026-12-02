# RADJ — Robot Arm Disc Jockey

A 3D-printed six-axis robot arm that fetches a requested vinyl LP from a 38-slot crate, places it on a turntable and returns it afterwards. Slots are located geometrically with ArUco markers; a fine-tuned CNN **verifies** each slot before grasping, so the robot fails safe instead of guessing. Later versions add natural-language record search (v2) and an offline Billy Bass voice assistant (v3).

> **Status (Dec 2026):** sleeve v16 and docking jaw blades v3 are designed and verified in simulation; the slot-check CNN is in progress (also a class project); arm parts are arriving. **v1 target: late February 2027.**

## Contents

1. [Scope](#1-scope)
2. [System](#2-system)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Planned experiments](#5-planned-experiments)
6. [Setup and deployment](#6-setup-and-deployment)
7. [Roadmap](#7-roadmap)
8. [References and credits](#8-references-and-credits)

---

## 1 Scope

| Version | Adds | Accepted when |
|---|---|---|
| **v1 — Arm + CNN check** | Fetch by slot from a web page; ArUco locates the crate; the CNN confirms the slot; docking keys align the gripper; the record is placed and returned; a database tracks slot contents | 20 consecutive fetch-and-return cycles |
| **v2 — Information retrieval** | Requests in words: BM25 → dense → hybrid search; cover recognition confirms the album | A typed request fetches the right record |
| **v3 — Billy Bass voice** | Wake word → speech-to-text → v2 search → Billy announces, RADJ fetches; fully offline | A spoken request plays the right record |
| **v4+** | Loader/flipper station, automatic flip, end-of-side detection, needle drop, more storage | — |

**Out of scope for v1:** flipping, needle drop and end-of-side detection (done by a person), voice, and storage beyond one crate.

**v1 — fetch by slot, verified before every grasp**

```mermaid
flowchart LR
    A["Web page<br/>slot number"] --> B["Locate crate<br/>4 ArUco tiles"] --> C{{"Slot check<br/>CNN ≥ 0.95"}}
    C -- yes --> D["Dock and grab<br/>keys + jaws"] --> E["Place<br/>taught pose"] --> F["Play and flip<br/>by a person"] --> G["Return<br/>update database"]
    C -- "low confidence" --> S["Stop<br/>retake once first"]
```

**v2 — ask in words; search finds the slot**

```mermaid
flowchart LR
    A["Typed request"] --> B{{"Catalog search<br/>BM25 → dense → hybrid"}} --> C["Best match<br/>album → slot"] --> D["v1 fetch"] --> E{{"Cover check<br/>CLIP: right album?"}} --> F["Place and play<br/>or stop if wrong"]
    K[("Record catalog<br/>SQLite, Discogs")] <--> B
```

**v3 — talk to Billy; everything runs offline**

```mermaid
flowchart LR
    A["Wake word<br/>Billy's Pi 3"] -- "audio over Ethernet" --> B["Speech to text<br/>Whisper"] --> C{{"Chat model<br/>Ollama 7–8B"}}
    C -- "music request" --> D["v2 search"] --> E["v1 fetch and play"]
    C -- "always replies" --> R["Spoken reply<br/>Piper"] -- "audio over Ethernet" --> S["Billy speaks<br/>mouth and tail"]
```

## 2 System

```mermaid
flowchart LR
    billy["<b>Billy Bass · Pi 3</b><br/>wake word, mic,<br/>speaker, motors"]
    desktop["<b>RADJ brain · desktop (GTX 1080)</b><br/>arm control · search · web page<br/>cameras · ArUco · slot CNN<br/>Whisper · Ollama 7–8B · Piper"]
    web["<b>Web page</b>"]
    cam["<b>Overhead camera</b>"]
    fly["<b>FLY Super8 Pro</b><br/>7 steppers + gripper servo"]
    thor["<b>Thor arm</b>"]

    billy <-- "Ethernet (audio)" --> desktop
    web <--> desktop
    cam --> desktop
    desktop -- "USB · G-code" --> fly
    fly --> thor
```

**v1 cycle:** request → locate crate (ArUco) → pause and verify slot (CNN) → dock and grab → place on turntable (taught pose + spindle cone) → person plays and flips → person stands record in hand-off stand → RADJ returns it and updates the database.

| Component | Choice |
|---|---|
| Arm | [Thor](http://thor.angel-lm.com), 6 axes, 7 NEMA 17 steppers (joint 2 uses two), ABS on a Bambu P1S |
| Gripper | Thor's MG995 gripper with custom 2 mm jaw blades (v3) |
| Motion controller | Mellow FLY Super8 Pro (STM32H723, RepRapFirmware, A4988); one driver spare |
| Power | Salvaged Rostock 12 V PSU; 5–6 V buck converter for the servo |
| Brain | Old desktop, i7-4770K + GTX 1080 (8 GB), headless Ubuntu Server: arm control, cameras, slot CNN, search, web page, training, local chat model, speech-to-text |
| Voice | Big Mouth Billy Bass with a Raspberry Pi 3 (second Pi 3 spare) |
| Cameras | Fixed overhead USB camera (v1); wrist camera later on a high-flex cable |
| Crate | 327 mm inside, 12.6 mm walls; 38 slots at 9.5 mm pitch; 12" LPs, stored bare |

## 3 Methods

### 3.1 Record storage and docking

- **Sleeve v16** (TPU, one per slot): hook tabs over the crate walls, M3×25 bolt + captive nut each end; 329 mm body in two halves joined by a 20 mm glued half-lap; printed upside down without supports; ~90 g each (~4 kg for 38).
- **Guides:** funnel mouth (9.1 → 7.1 mm) and a 3 mm bottom guide; six windows per wall.
- **Docking:** two 8 × 1 mm keys per jaw blade, 80 mm apart, enter keyways that taper from 54 mm at the rim to 8.8 mm where the keys seat — fixing position and yaw before the jaws grip or release.
- **Markers:** printed slot tags (9.2 × 18 mm) and four ArUco corner tiles (`DICT_4X4_50`, IDs 40–43); black, filament swap to white at 1.6 mm.

### 3.2 Slot verification

The four ArUco tiles give a homography *H* to a top-down view; each tag crop *c_k* is cut at a fixed offset. A classifier *f_θ* outputs a distribution over the 38 slots. A grasp at target *s\** is accepted only if:

- `argmax f(c_s*) = s*` with probability ≥ τ (≈ 0.95), and
- the neighbouring crops read *s\** − 1 and *s\** + 1.

Otherwise the image is retaken once, then the robot stops.

- **Model:** fine-tuned `timm/mobilenetv3_small_100` [2, 3], 38 classes, ONNX.
- **Data:** auto-labelled — ArUco rectifies each video frame and tags are labelled by position (38 crops/frame), plus synthetic renders; split by video. Every confirmed grasp is logged as new data.

### 3.3 Non-ML components (v1)

Locating (ArUco [1]), placing (taught pose + spindle cone), motion (ikpy with Thor's URDF), grip check (simple image check). Candidate learned upgrades: turntable state classifier, record/side recognition, grip check, spindle finder, learned motion.

### 3.4 Retrieval and voice (v2–v3)

- **Catalog:** records, slots and Discogs/MusicBrainz metadata in SQLite.
- **Search:** BM25 [4] → sentence embeddings [5] → hybrid; CLIP [6] cover embeddings identify the album in hand.
- **Voice:** based on [billy-b-assistant](https://github.com/Thokoop/billy-b-assistant). The Pi 3 runs the wake word (openWakeWord), mic, speaker and motors; it sends audio over wired Ethernet to the desktop, which runs faster-whisper [7], Ollama (7–8B, 4-bit) and Piper. Offline, no API costs; requires a fork replacing the OpenAI Realtime calls.

## 4 Results

**Docking simulation** — sleeve v16, jaw blades v3 and a 12" record (r = 152.4 mm) modelled as solids; collisions checked seated and at 0.5–1 mm steps over a 130 mm descent.

| Case | Result |
|---|---|
| Seated (incl. both neighbouring sleeves and records) | No overlap |
| Aligned descent | Collision-free |
| Along-slot offset ≤ 3.5 mm | Keys guided to centre by the taper in the last 4–7.5 mm |
| Along-slot offset ≥ 4 mm | Record edge contacts the sleeve's inner ends ~95 mm above the seat |
| Across-slot offset 0.5 mm | Collision-free |
| Pick, jaws opened 0.5 mm per side | Collision-free |

The descent check exposed a fault in v13 (label pad and nut bosses inside the record's swept path), fixed in v15. Flush inner ends are expected to raise along-slot tolerance to ~±8 mm.

## 5 Planned experiments

| Slot check | Purpose |
|---|---|
| Template matching | Non-ML baseline |
| From-scratch CNN | Effect of pretraining |
| Fine-tuned MobileNetV3-small | Main model |
| Off-the-shelf OCR (optional) | Training-free reference |

Metrics: accuracy, macro-F1, **false-accept rate vs reject rate** across τ, confusions, and inference time (desktop vs Pi 3). Ablations: synthetic vs synthetic + real data; augmentation on/off. v2 retrieval: MRR, recall@k and nDCG on written test queries.

## 6 Setup and deployment

```
radj/
├── cad/          # sleeves, jaws, tags (STL + generator scripts, descent simulation)
├── thor_plates/  # Thor print plates in assembly order
├── vision/       # ArUco auto-labelling, synthetic tags, training, inference
├── radj/         # FastAPI app: arm control, IK, catalog/search, web page
├── firmware/     # RepRapFirmware config
└── docs/
```

```bash
git clone https://github.com/<you>/radj.git ~/radj && cd ~/radj
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
sudo cp deploy/radj.service /etc/systemd/system/ && sudo systemctl enable --now radj
# update (only while the arm is idle):
git pull && .venv/bin/pip install -r requirements.txt && sudo systemctl restart radj
```

- Desktop: Ubuntu Server 24.04 + NVIDIA driver, `http://radj.local:8000`, SSH `radj.local`.
- udev names the board `/dev/radj-board`; cameras use `/dev/v4l/by-id/`; settings in an untracked `config.yaml`.
- Buttons and e-stop wire to the FLY board's spare inputs (no GPIO on a desktop).
- Ollama, faster-whisper and Piper run on the same desktop as separate services (v3); models train on its GPU.

## 7 Roadmap

- [ ] Slot-check CNN: dataset, baselines, fine-tune, report (Dec 2026)
- [ ] Print sleeve v16 + jaw blades v3; test docking by hand
- [ ] Print and assemble Thor; wire the FLY board; configure RepRapFirmware
- [ ] Desktop setup + FastAPI skeleton + web page
- [ ] **v1:** 20 consecutive fetch-and-return cycles (Feb 2027)
- [ ] **v2:** catalog, search, cover recognition
- [ ] **v3:** Billy Bass voice, offline
- [ ] v4+: loader/flipper, automatic flip, more storage

## 8 References and credits

1. S. Garrido-Jurado et al., "Automatic generation and detection of highly reliable fiducial markers under occlusion," *Pattern Recognition*, 47(6), 2014.
2. A. Howard et al., "Searching for MobileNetV3," *ICCV*, 2019.
3. R. Wightman, "PyTorch Image Models (timm)," GitHub, 2019.
4. S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," *Found. Trends IR*, 3(4), 2009.
5. N. Reimers and I. Gurevych, "Sentence-BERT," *EMNLP-IJCNLP*, 2019.
6. A. Radford et al., "Learning transferable visual models from natural language supervision," *ICML*, 2021.
7. A. Radford et al., "Robust speech recognition via large-scale weak supervision," *ICML*, 2023.

- **Thor** by Ángel L.M. — [thor.angel-lm.com](http://thor.angel-lm.com), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); modified Thor parts here use the same license.
- **billy-b-assistant** by Thokoop — see its license (personal/educational use).
- RADJ code: add a license (e.g. MIT) before publishing.
