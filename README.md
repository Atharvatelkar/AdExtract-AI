# AdExtract AI

**Local newspaper advertisement extraction | Computer vision · LightGBM · Document automation**

A Windows-first, offline application for finding and cropping advertisement candidates from newspaper PDFs. Developed for a real-world operational workflow at Vidyarthi Mitra and refined through seven iterations. This repository is a sanitized V7 portfolio/source distribution.

## Why this project?

Manually cropping ads from large daily newspaper batches is time-consuming. The pipeline uses page layout, native PDF geometry and learned candidate ranking to generate PNG crops, without requiring whole-page OCR or cloud inference.

## Features

- Batch PDF processing with Fast, Balanced and Deep modes.
- Parallel CPU processing, RAM-aware workers and optional compatible GPU image transforms.
- Clean PNG crop output, with resumable processing and error isolation.
- Full-page review: accept/reject detections, correct crops and add missing ads.
- Historical crop matching from user-provided ZIP archives or folders.
- Cumulative local labels, document-level validation and guarded model promotion.
- Private model rollback and independent accuracy testing.

## Architecture

```mermaid
flowchart TD
    A[Newspaper PDFs] --> B[Page rendering and PDF geometry]
    B --> C[Layout-based region proposals]
    C --> D[LightGBM ranking and selection]
    D --> E[PNG advertisement candidates]
    E --> F[Human review and correction]
    G[Historical crops] --> F
    F --> H[Local cumulative training labels]
    H --> I[Private model training]
    I --> J[Document-separated validation]
    J --> K[Guarded model activation]
    K --> D
```

## Getting started

**Windows — Python 3.10+ 64-bit (3.12 recommended)**

1. Download or clone this repository.
2. Double-click `START_VM_AdExtract.bat`. The first launch installs dependencies in a local virtual environment.
3. Select your newspaper PDFs or a folder. Keep Deep / Auto / Auto as the initial settings.
4. Select a new output folder, then Start processing.
5. Inspect candidates under Review & export. The included sample PDF is synthetic.

**Linux**

```bash
bash start.sh
```

**Manual setup / CLI**

```bash
python -m venv .venv
# Activate the virtual environment for your OS, then:
python -m pip install -r requirements.txt
python tools/check_setup.py
python -m vm_adextract.app
python -m vm_adextract.cli /path/to/newspapers -o /path/to/output --mode Deep --device CPU
```

## Train a private model

The training source code and UI are included. To run training, first obtain the authorized compatible numeric seed file `models/ad_v5_seed.npz` from the original internal V7 release; it is deliberately omitted from this public distribution. Normal extraction uses the supplied baseline weights and does not need the seed.

1. Process diverse PDFs in Deep mode.
2. Optionally choose Import previous ad images to match historical crops.
3. Inspect every selected full page; correct misses and wrong boxes. Use Finish, save & next, or No ads — save & next.
4. Start with 100–200 reviewed pages. The technical minimum is 24 pages across 4 distinct PDFs and 20 labeled ads, with a viable split.
5. Close the application and run `TRAIN_PRIVATE_MODEL.bat` (or `python tools/train_private.py` in the environment).
6. Approve the candidate only if validation passes. Test on a different day. No fixed page count guarantees accuracy.

Local models and labels remain on the user's computer; do not commit them.

## Development history

| Version | Focus |
|---|---|
| V1 | Initial extraction prototype |
| V2 | Batch processing and interface |
| V3 | Detection quality |
| V4 | Crop boundaries and clean output |
| V5 | Learned ranking, recall and processing speed |
| V6 | Private training, review persistence and validation |
| V7 | Historical crop matching and assisted label generation |

## Historical development benchmarks

The original internal V7 release processed 20 PDFs / 306 page occurrences in 90.032 seconds using four CPU workers, producing 795 **candidates** with zero reported errors. These measurements came from an uncontrolled Linux workspace and are not a guaranteed laptop throughput. Earlier V6/V5 Deep development evidence matched 61 of 81 annotated ads at IoU ≥ 0.50 (75.3% recall, 59.2% precision); V7 retains the same base model. This is not independently validated production accuracy. The 90% precision and recall objective remains a target.

## Stack

Python, OpenCV, NumPy, PyMuPDF, Pillow, LightGBM, a local web server and vanilla HTML/CSS/JavaScript.

## Repository structure

- `vm_adextract/` — inference, batch processing, review UI and local persistence.
- `tools/` — training, setup, evaluation and reset utilities.
- `models/` — baseline weight files and configuration.
- `tests/` — original regression test source; sample-dependent expectations were written for the internal release.
- `demo/` — original synthetic sample document (no actual newspapers).

## Public distribution notes

The real newspaper sample, historical matching manifest, annotation dataset and numeric seed are not included. The synthetic fixture and sanitized source have been checked for archive integrity, Python syntax and JavaScript syntax; full runtime tests need dependencies and a fresh functional test on the target machine. Original historical performance figures describe the internal build, not a new benchmark of the sanitized copy.

Confirm authorization to redistribute bundled model weights and comply with dependency licenses before public publication. No new license is granted by this README.

## Developer

Atharva Telkar — Technology, Business Process Automation & AI/ML. Developed during an internship at Vidyarthi Mitra.
