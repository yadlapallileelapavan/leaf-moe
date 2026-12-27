# Mixture-of-Experts sparsity and routing via knowledge distillation

Project 58 by Yadlapallii Leelapavan, Roll No 23ME1A42D1, Ramachandra College of Engineering.

There are two parts:

1. **LeafScope, the leaf app.** Finds nine tomato leaf diseases, or a healthy leaf, from a photo, on the phone itself. It shows where the model
   looked and which expert handled each part. This is the version for the full project title.
2. **Digits study.** The first, smaller version. The report, the slides and the scripts that build them describe this part only and are not in the online copy yet.

# LeafScope

A large teacher runs all four experts on every patch of the photo. A small student runs one expert per patch.
The student learns the teacher's answers and also which expert the teacher prefers.

## Try it

Online: https://yadlapallileelapavan.github.io/leaf-moe/

## Run it on your own computer

    pip install -r requirements.txt

Then double-click `run_leaf_app.bat`. For a phone on the same Wi-Fi, use `run_leaf_app_on_phone.bat`.
Putting it online and running it on a Raspberry Pi or Jetson Nano: `docs/DEPLOY.md`.

## Results

1,273 test photos that were not used in training. Students: mean of three runs ± spread. Teacher: one run.

| Model | Correct | New background | Multiply-adds (million) |
|---|---|---|---|
| Teacher, all four experts on | 92.0% | 88.7% | 197 |
| No experts, same work as the student | 88.4% ± 0.5 | 81.4% ± 0.3 | 31 |
| No experts, same stored size | 87.5% ± 1.2 | 79.4% ± 0.9 | 52 |
| Student, labels only | 88.9% ± 0.5 | 81.6% ± 1.1 | 31 |
| Student, copies the teacher's answers | 89.5% ± 0.9 | 83.2% ± 1.0 | 31 |
| **Student, copies answers and routing (used in the app)** | 90.1% ± 0.4 | 83.8% ± 1.4 | 31 |
| Student, 10% of labels, no teacher | 64.9% ± 1.8 | 51.6% ± 1.8 | 31 |
| Student, 10% of labels, with the teacher | 88.8% ± 0.8 | 81.8% ± 1.1 | 31 |

"New background" means everything behind the leaf was replaced with another photo.

- With all labels, the teacher helps a little: 1.2 points. It was ahead in each of the three runs, but three runs are few.
- With 10% of the labels, it helps a lot: 24 points. The teacher itself was trained with all the labels, and it also answers for the
  photos whose labels were hidden.
- The student chooses the teacher's preferred expert for 85% of patches, against 24% without routing distillation (chance is 25%).

### Where the model looked

| Map | Weight on the leaf | Fall in confidence when its top 20% is blurred |
|---|---|---|
| Attention rollout | 57% | 46 points |
| Grad-CAM | 39% | 27 points |
| Random patches | 39% (the share of the photo the leaf covers) | 13 points |

Grad-CAM finds patches that matter, but its weight does not separate leaf from background. The app therefore shows attention first.

### Speed on the development laptop (Intel Core i5-13450HX)

| Model | 1 thread | 4 threads | File |
|---|---|---|---|
| Sparse student | 1.5 ms | 1.4 ms | 1.8 MB |
| No experts, same work | 1.1 ms | 0.8 ms | 0.6 MB |
| Teacher | 4.7 ms | 2.6 ms | 4.7 MB |

These are laptop times. **Nothing has been measured on a Raspberry Pi or Jetson Nano yet.** `edge/benchmark.py` is ready for that.
The student does the same number of multiply-adds as the model without experts but is slower, because sending patches to experts takes time.

## Limits

- The photos were taken in a lab, so expect more mistakes in a field. No field photos were tested.
- The app says "not sure" below 90% confidence. On the test photos it then answered 80% of them and was right on 96% of those.
- It can still name a disease for a photo that is not a tomato leaf. In a small check with crops of two non-leaf photos, it did so for about one in five.
- 68 Late blight photos with a black background were left out, because the background would have given the answer away.
- It does not replace an agriculture officer.

## Files

| Path | Content |
|---|---|
| `leafmoe/` | Data, model, training, export |
| `experiments/get_leaves.py`, `train_leaves.py`, `explain_leaves.py` | Download, training runs, checks of the maps |
| `results/leaves.json`, `explain.json` | Measured numbers |
| `web/` | The app |
| `edge/` | Speed test and single-photo check for a board |
| `tests/test_leafmoe.py`, `tests/app_check.mjs` | Tests of the model and of the app in a real browser |

## Repeat everything

    python experiments/get_leaves.py
    python -m leafmoe.data
    python experiments/train_leaves.py teacher
    python experiments/train_leaves.py students
    python experiments/train_leaves.py report
    python experiments/explain_leaves.py
    python -m leafmoe.export
    python -m pytest -q
    node tests/app_check.mjs

Training the students takes several hours without a graphics card. It can be stopped and started again.

Photos: PlantVillage, Hughes and Salathé (2015), Mohanty et al. (2016), CC BY-SA 3.0. See `web/CREDITS.md`.

# Digits study

A large teacher, with all four experts on, trains a small student that runs only one expert for each image patch.
The student copies the teacher's answers and also which expert the teacher prefers. A web app shows every route.

### Run the digits app

Double-click `run_app.bat`, or type these commands in this folder:

    pip install -r requirements.txt
    python app/server.py

Then open http://127.0.0.1:8000. The trained models are included. Python 3.12 was used. No graphics card is needed.

### What is here

| Path | Content |
|---|---|
| `docs/Project_Report.docx`, `.pdf` | Full report |
| `docs/Project_Presentation.pptx` | 21 slides with speaker notes |
| `docs/figures/` | Architecture, use case, sequence and other diagrams, charts, screenshots |
| `moekd/` | Data, models, losses, training, evaluation |
| `experiments/run_all.py` | Runs every experiment |
| `results/` | Measured numbers used by the app, report and slides |
| `app/` | Web server and pages |
| `tests/` | Automatic tests |

### How it works, step by step

1. Split 1,797 digit images into five folds. Each fold is the unseen test set once.
2. Train the teacher on labels, with a loss that gives every expert a clear job.
3. Freeze the teacher and store its answers and router weights for the training images.
4. Train the sparse student on four losses: label, teacher's answer, teacher's routing, expert balance.
5. Keep the weights that are best on validation images, then score once on the test fold.
6. Compare with a small dense model, a same-size dense model and students without distillation.

### Main results (mean of five folds)

| Model | Test accuracy | Multiply-adds per image |
|---|---|---|
| Teacher | 98.28% | 6,015,936 |
| Dense student, same work | 97.55% | 297,280 |
| Sparse student, labels only | 98.61% | 301,376 |
| Sparse student, copies answers and routing | 97.27% (98.27% with 240 epochs) | 301,376 |
| Sparse student, 10% of labels | 91.21% | 301,376 |
| Sparse student, 10% of labels, copies answers | 97.55% | 301,376 |

Distillation helps strongly when labels are few and gives no gain when all labels are used.

### Repeat everything

    python -m pytest -q
    python experiments/run_all.py --fresh
    python docs/make_diagrams.py
    python docs/make_charts.py
    python docs/build_report.py
    powershell -ExecutionPolicy Bypass -File docs/finish_report.ps1
    python docs/build_slides.py

`build_report.py` and `build_slides.py` overwrite the Word and PowerPoint files. Keep a copy if you edited them by hand.
`finish_report.ps1` needs Microsoft Word.
