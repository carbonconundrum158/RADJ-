# RADJ — Robot Arm Disc Jockey

A 3D-printed robot arm that fetches a requested vinyl LP from a 38-slot crate, sets it on the turntable, and puts it back afterwards. Positions come from geometry (ArUco markers + taught poses); machine learning is layered on in stages — a slot-check CNN, then record search, then a voice assistant.

> **Status (Dec 2026):** the slot-check CNN is in progress (also a class project). Arm parts are arriving and printing; sleeve design v16 with docking jaws v3 is ready for test prints. **v1 target: late February 2027.**

---

## Versions

| Version | Adds | Done when |
|---|---|---|
| **v1 — Arm + CNN check** | Fetch by slot from a web page. ArUco locates the crate, the CNN confirms the slot before grasping, docking keys align the gripper, the record is placed and returned. A database tracks slot contents. | Any of the 38 slots fetched and returned reliably (e.g. 20 in a row) |
| **v2 — Information retrieval** | Ask in words, not slot numbers: BM25 → dense → hybrid search over the record catalog; cover/label recognition confirms the album. | A typed request ("that Jeff Beck instrumental album") fetches the right record |
| **v3 — Billy Bass voice** | A Big Mouth Billy Bass becomes the front end: wake word → speech-to-text → v2 search → Billy announces, RADJ fetches. | A spoken request plays the right record |
| **v4+ — Ideas** | Loader/flipper station, automatic flip, end-of-side detection, needle drop, more storage (rail or tower). | — |

**Out of scope for v1:** flipping, needle drop and end-of-side detection (a person does these), voice, and storage beyond one crate.

## How v1 works

1. **Request** — pick a record on the web page; the database returns its slot.
2. **Locate** — the overhead camera finds the crate's 4 ArUco tiles; the slot is a fixed offset from them.
3. **Check** — the arm pauses above the slot; the CNN confirms the slot (and its neighbours) above ~95% confidence, or stops.
4. **Grab** — jaws slide into the sleeve, docking keys centre the gripper, the jaws close and lift.
5. **Place** — the record goes onto the turntable at a taught position, guided by a spindle cone.
6. **Play** — a person drops the needle and flips.
7. **Return** — the person stands the record in a hand-off stand; RADJ returns it to its slot and updates the database.

```mermaid
flowchart LR
    billy["<b>Billy Bass · Pi 3</b><br/>wake word, mic,<br/>speaker, motors"]
    desktop["<b>ML desktop · GTX 1080</b><br/>Whisper · Ollama 7–8B · Piper<br/>training · embeddings"]
    web["<b>Web page</b><br/>phone or browser"]
    cam["<b>Overhead camera</b><br/>ArUco + slot CNN"]
    laptop["<b>RADJ brain · laptop</b><br/>search · cameras · arm control"]
    fly["<b>FLY Super8 Pro</b><br/>7 steppers + gripper servo"]
    thor["<b>Thor arm</b>"]

    billy <-- "Ethernet (audio)" --> desktop
    desktop -- "music request → slot" --> laptop
    web --> laptop
    cam --> laptop
    laptop -- "USB · G-code" --> fly
    fly --> thor
```

Everything stays on the home network: no internet connection or API costs needed once the models are downloaded.

---

## Hardware

| Part | Details |
|---|---|
| Arm | [Thor](http://thor.angel-lm.com) open-source 6-axis arm (7 steppers; joint 2 uses two), printed in ABS on a Bambu P1S (21 plates, assembly-guide order) |
| Gripper | Thor's MG995 gripper with custom 2 mm jaw blades carrying docking keys (v3) |
| Controller | Mellow FLY Super8 Pro (H723, RepRapFirmware, A4988) — does all real-time motion; one driver spare |
| Power | Salvaged Rostock 12 V PSU; 5–6 V buck converter for the servo |
| Brain | Old laptop, headless Ubuntu Server (no Pi 5): arm control, cameras, slot CNN, search, web page |
| ML desktop | Old desktop, i7-4770K + GTX 1080 (8 GB): model training, local chat model, speech-to-text, catalog embeddings |
| Billy | Big Mouth Billy Bass with an old Pi 3 inside (v3); a second Pi 3 is a spare |
| Cameras | Fixed overhead USB camera (v1); wrist USB camera later on a high-flex cable |
| Crate | 327 mm inside, 12.6 mm walls; 38 slots at 9.5 mm pitch; 12" LPs only, stored bare |

### Record sleeves and docking

- **Sleeve v16** (TPU, one per slot): hook tabs over the crate walls, M3×25 bolt + captive nut each end; two halves glued at a 20 mm half-lap; printed upside down, no supports; ~90 g each (~4 kg for 38).
- **Funnel** (9.1 → 7.1 mm) and a 3 mm bottom guide keep the record upright and centred.
- **Docking:** two 8 × 1 mm keys on each jaw blade drop into keyways that taper from 54 mm at the rim to 8.8 mm — locking the gripper before it grips or releases.
- **Simulated aim tolerance:** ±3.5 mm along the slot, ±0.5 mm across.
- **Slot tags** (9.2 × 18 mm, stacked digits) and **4 ArUco corner tiles** (`DICT_4X4_50`, IDs 40–43): print black, swap to white at 1.6 mm.

---

## Machine learning

### Slot check (v1)

The CNN doesn't locate slots — geometry does. It **confirms** the slot right before grasping, reading the neighbours too so a one-slot error can be corrected.

- **Model:** fine-tuned Hugging Face `timm/mobilenetv3_small_100`, 38 classes, exported to ONNX.
- **Data:** labelled automatically — ArUco flattens each video frame and each tag is labelled by position (38 crops/frame), plus synthetic renders. Split by video, not frame.
- **Baselines (class report):** template matching and a from-scratch CNN; report accuracy, slot confusions, confidence threshold vs errors, and speed (laptop vs Pi 3).
- Every confirmed grab is logged as new training data.

### Everything else in v1 is non-ML

Locating (ArUco), placing (taught positions + spindle cone), arm motion (IK with Thor's URDF), grip check (simple image check). Later ML upgrades: turntable state classifier, record/side recognition, grip check, spindle finder, learned motion.

### Retrieval and voice (v2–v3)

- **Catalog:** records, slots and metadata (Discogs / MusicBrainz) in SQLite, updated on every move.
- **Search:** BM25 → dense embeddings → hybrid; evaluated with MRR, recall@k, nDCG. Cover embeddings (CLIP / DINOv2) identify the album in hand.
- **Voice (v3):** Billy Bass based on [billy-b-assistant](https://github.com/Thokoop/billy-b-assistant). Billy's Pi 3 controls the fish (wake word with openWakeWord, mic, speaker, motors) and sends the model work to the **ML desktop over wired Ethernet**: speech-to-text (faster-whisper), the chat model (Ollama, 7–8B at 4-bit, fits the GTX 1080's 8 GB) and the voice (Piper). Fully offline, no API costs; needs a fork of billy-b-assistant that replaces its OpenAI Realtime calls. Music requests go to RADJ's search on the laptop.

---

## Software

One Python **FastAPI** service on the laptop:

- **Arm:** pyserial → G-code to the FLY board; ikpy for inverse kinematics
- **Vision:** OpenCV, ArUco, ONNX Runtime
- **Catalog & search:** SQLite, `rank_bm25`, `sentence-transformers`
- **Web page:** search, slot map, live camera, status, stop button
- **On the ML desktop:** Ollama, faster-whisper and Piper as network services (v3), plus model training

### Repository layout (planned)

```
radj/
├── cad/          # sleeves, jaws, tags (STL + generator scripts)
├── thor_plates/  # Thor print plates in assembly order
├── vision/       # ArUco auto-labelling, synthetic tags, training notebook, inference
├── radj/         # FastAPI app: arm control, IK, catalog/search, web page
├── firmware/     # RepRapFirmware config
└── docs/
```

### Deploy (laptop, Ubuntu Server 24.04)

```bash
git clone https://github.com/<you>/radj.git ~/radj && cd ~/radj
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
sudo cp deploy/radj.service /etc/systemd/system/ && sudo systemctl enable --now radj
# update:
git pull && .venv/bin/pip install -r requirements.txt && sudo systemctl restart radj
```

- Reach it at `http://radj.local:8000` (SSH: `ssh you@radj.local`).
- A udev rule names the board `/dev/radj-board`; cameras use `/dev/v4l/by-id/` paths; settings live in an untracked `config.yaml`.
- Never restart mid-move — deploys only when the arm is idle.
- Buttons and e-stop wire to the FLY board's spare inputs (a laptop has no GPIO).

---

## Roadmap

- [ ] Slot-check CNN: dataset, baselines, fine-tune, report (Dec 2026)
- [ ] Test-print sleeve v16 + jaw blades v3; check docking by hand
- [ ] Print and assemble Thor; wire the FLY board; configure RepRapFirmware
- [ ] Laptop setup + FastAPI skeleton + web page
- [ ] **v1:** fetch → place → return, 20 in a row (Feb 2027)
- [ ] **v2:** catalog + search + cover recognition
- [ ] **v3:** Billy Bass voice front end
- [ ] v4+: loader/flipper, auto flip, more storage

## Credits and license

- **Thor** by Ángel L.M. — [thor.angel-lm.com](http://thor.angel-lm.com), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Modified Thor parts here are shared under the same license.
- **billy-b-assistant** by Thokoop — see its own license (personal/educational use).
- RADJ code: add a license (e.g. MIT) before publishing.
