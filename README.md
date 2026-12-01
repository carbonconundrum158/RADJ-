# RADJ — Robot Arm Disc Jockey

A 6-axis robot arm that picks a vinyl record from a numbered box, places it on a turntable and puts it back when it's done. It uses computer vision to find the right slot.

> **Status (Dec 2026):** the slot-number classifier is in progress (it is also a class project). The arm is being printed and assembled. Version 1 target: Feb 2027.

---

## How it works

1. **Request:** you choose a slot number (01–38).
2. **Find:** a wrist camera finds 4 ArUco corner markers on the box and flattens the view. It then reads the printed tag on each slot with an image classifier.
3. **Grab:** the arm lowers two thin jaws into the record's sleeve and grips the record by its edge.
4. **Place:** it puts the record on the turntable at a saved position. A spindle cone guides it onto the spindle.
5. **Play:** a human drops the needle and flips the record (version 1).
6. **Return:** the human stands the record in a hand-off stand, and the arm returns it to its slot.

```
 camera ─► ArUco markers ─► top-down view ─► tag crops ─► classifier ─► slot #
                                                                          │
 Raspberry Pi 5 ──(G-code over USB)──► FLY Super8 Pro ──► 7 steppers + gripper servo
```

## Version 1 scope

| Robot | Human |
|---|---|
| Find slot (ArUco + classifier) | Drop the needle |
| Grab, place on turntable | Flip the record |
| Return from hand-off stand | Stand the record in the hand-off stand |

The slot classifier is the only machine-learning model in version 1. Everything else uses taught positions and simple geometry.

---

## Hardware

| Part | Details |
|---|---|
| Arm | [Thor](http://thor.angel-lm.com) open-source 6-DOF arm, printed in ABS (21 plates, in assembly-guide order) |
| Controller | Mellow FLY Super8 Pro (STM32H723) running RepRapFirmware, 8 drivers (7 used) |
| Motors | 7× NEMA 17 (joint 2 uses two), MG995 gripper servo |
| Power | 12 V PSU (salvaged from a Rostock), 5–6 V buck converter for the servo |
| Brain | Raspberry Pi 5 + USB/wrist camera |
| Record box | 15.7 × 14 × 9.8 in, 38 slots at 9.5 mm spacing |
| Sleeves | TPU sleeve per slot: two thin walls with a funnel mouth; the record stands on a padded floor |
| Tags | 3D-printed slot numbers (9.2 × 18 mm, two colours using a filament change), 4 ArUco markers (`DICT_4X4_50`, IDs 40–43) |
| Gripper | Thor gripper with custom thin (~2 mm) jaws that slide into the sleeve |

Records: 12" LPs only.

---

## Slot classifier

**Task:** read a cropped tag image and output one of 38 slot numbers.

| Approach | Role |
|---|---|
| Template matching (OpenCV) | Non-ML baseline |
| Tiny CNN trained from scratch | Comparison |
| **Fine-tuned `timm/mobilenetv3_small_100`** | Main model |

Each approach is compared on accuracy, confusion between similar numbers (e.g. 13/18), speed on the Pi 5 and model size. Predictions below a confidence threshold are rejected rather than acted on.

### Dataset (labels come for free)

- **Real:** film the box. The ArUco markers are used to flatten each frame, every slot's tag is cut out and **labelled by its position**. One frame gives 38 labelled crops.
- **Synthetic:** tags are rendered in the same font with random blur, rotation, perspective, noise and lighting. Used for pre-training before real photos exist.
- **Split by video, not by frame,** so near-identical frames don't leak into the test set.

```
data/
  real/<video_id>/<01..38>/*.png
  synthetic/<01..38>/*.png
```

### Deployment

Export to ONNX (int8) → run on the Pi 5 with ONNX Runtime.

---

## Repository layout (planned)

```
radj/
├── cad/            # sleeves, tags, jaws, box parts (STL + generator scripts)
├── thor_plates/    # print plates in assembly order
├── vision/
│   ├── aruco_crop.py      # video → labelled tag crops
│   ├── synth_tags.py      # synthetic tag generator
│   ├── train.ipynb        # baselines + fine-tuning + evaluation
│   └── infer.py           # live slot reading
├── control/
│   ├── gcode.py           # serial link to RepRapFirmware
│   ├── teach.py           # record and replay arm positions
│   └── radj.py            # main pick-place-return loop
├── firmware/       # RepRapFirmware config (config.g etc.)
└── docs/
```

## Getting started

```bash
git clone https://github.com/<you>/radj.git
cd radj
pip install -r requirements.txt   # opencv-contrib-python, torch, timm, onnxruntime, pyserial, ikpy

# make a labelled dataset from a video of the box
python vision/aruco_crop.py --video box_01.mp4 --out data/real/box_01

# generate synthetic tags
python vision/synth_tags.py --out data/synthetic --per-class 500
```

---

## Roadmap

- [ ] Slot classifier: dataset, baselines, fine-tuning, int8 export, demo (Dec 2026)
- [ ] Print and assemble Thor; wire the FLY board; configure RepRapFirmware
- [ ] Teach tool + pick/place/return loop
- [ ] Sleeves, tags and record box installed
- [ ] **Version 1:** end-to-end pick → place → return (Feb 2027)
- [ ] Later: loader/flipper station, automatic flip, end-of-side detection

---

## Credits and license

- **Thor** robot arm by Ángel L.M. — [thor.angel-lm.com](http://thor.angel-lm.com), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Modified Thor parts in this repo are shared under the same license.
- RADJ code: add a license (e.g. MIT) before publishing.
