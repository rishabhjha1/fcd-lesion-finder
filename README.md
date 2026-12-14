# FCD Lesion Finder

Detection and segmentation of focal cortical dysplasia (FCD) type II from a 3D T1 and a 3D FLAIR.
You give it the two scans; it gives back a list of suspected lesions, 3D outlines on the original
scans and an HTML report. It runs as a local web app or from the command line.

Research software, not a medical device. The models were trained and cross-validated on a single
public dataset, and every finding needs to be checked by someone who can read the images.

## How it works

Three models look at each scan:

- **Surface detector.** FastSurfer reconstructs the cortical surfaces. Cortical thickness, grey-white
  contrast, FLAIR signal at several depths, local deformation and doughnut contrast are sampled at every
  vertex, z-scored against healthy controls, and scored by a small neural network (the MELD approach,
  Adler et al. 2017). The five most suspicious clusters are kept.
- **nnU-Net (E2).** 3D segmentation from T1 and FLAIR.
- **nnU-Net with a surface prior (E3).** The same network with the surface detector's map, projected into
  the volume, as a third input. This gave the best outlines.

Their outputs are combined into findings in three tiers:

| Tier | Rule | Cross-validated result (76 patients, 84 controls) |
|---|---|---|
| 1 | an E2 cluster that the surface detector also flags | 70% of lesions found; 93% of control scans had none |
| 2 | an E3 outline (probability ≥ 0.5) | 78% found, mean Dice 0.46; 42% of control scans had at least one |
| 3 | anything else either model flags | all tiers together: 89% found, about 5 false regions per control scan |

## Requirements

- Linux (or Windows 11 with WSL2) and an NVIDIA GPU with 8 GB or more. It also runs on CPU, slowly.
- 16 GB RAM, about 25 GB of disk for the software and 1.5 GB per analysis.
- A FreeSurfer licence file, free from <https://surfer.nmr.mgh.harvard.edu/registration.html>.

Time per scan with a GPU is roughly 1.5 to 2 hours. Most of that is FastSurfer.

## Install

### With Docker

```bash
git clone https://github.com/<user>/fcd-lesion-finder.git
cd fcd-lesion-finder
docker build -f docker/Dockerfile -t fcd-lesion-finder .
```

Get the models and put your licence next to them:

```bash
mkdir -p ~/fcdf/models ~/fcdf/licence ~/fcdf/data
cp /path/to/license.txt ~/fcdf/licence/
docker run --rm -v ~/fcdf/models:/models fcd-lesion-finder models download <models link>
```

Start the app, then open <http://localhost:7860>:

```bash
docker run -d --gpus all -p 127.0.0.1:7860:7860 \
    -v ~/fcdf/models:/models:ro -v ~/fcdf/licence:/license:ro -v ~/fcdf/data:/data \
    fcd-lesion-finder
```

`docker/docker-compose.yml` does the same with `docker compose up -d`.

### Without Docker

```bash
sudo apt install -y tcsh bc curl git libgomp1 dcm2niix
git clone https://github.com/<user>/fcd-lesion-finder.git
bash fcd-lesion-finder/scripts/install.sh          # installs into ~/fcdfinder
cp /path/to/license.txt ~/fcdfinder/license.txt
source ~/fcdfinder/env.sh
fcdfinder models download <models link>
fcdfinder check
fcdfinder app
```

The models link is on the Releases page. The download is checked against the checksums in the bundle.

## Use

In the browser: add the T1 and the FLAIR (NIfTI, .mgz, or a .zip of one DICOM series), press
**Analyse**, and follow progress on the Results tab. Several scans queue up and run one after another.

From the command line:

```bash
fcdfinder run --t1 sub01_T1w.nii.gz --flair sub01_FLAIR.nii.gz --label sub01
fcdfinder resume <job id>        # after an interruption; finished steps are skipped
```

To see what the output looks like before installing anything heavy:

```bash
pip install -e ".[dev]"
fcdfinder --jobs ./jobs demo                 # writes a report from synthetic data
fcdfinder --jobs ./jobs app --demo           # the app with synthetic results
```

## Output

Each analysis gets a folder under the jobs directory:

```
results/
  report.html          findings, images, how to read them, processing check
  findings.csv/json    one row per finding: tier, side, region, volume, which models flagged it
  native_FLAIR/        the FLAIR plus every mask on the same grid
  native_T1/           the same on the T1
  conformed/           the 1 mm space the models work in
  figures/             the report images as PNG
  results.zip          everything above
```

The masks are `lesion_outline` (E3), `findings_labels` (findings numbered as in the report),
`high_confidence` (tier 1), `screening_candidates` (everything flagged) and the two probability maps.
They open in ITK-SNAP, 3D Slicer, FSLeyes or MRIcroGL. Report images use radiological orientation and
are labelled R/L.

`docs/user-guide.md` is a short guide for clinical users.

## Settings

| Variable | Default | |
|---|---|---|
| `FCDF_MODELS` | `/models` | model bundle |
| `FCDF_JOBS` | `/data/jobs` | where analyses are stored |
| `FS_LICENSE` | `/license/license.txt` | FreeSurfer licence |
| `FREESURFER_HOME`, `FASTSURFER_HOME` | `/opt/...` | tool locations (set by `env.sh` outside Docker) |
| `FCDF_DEVICE` | `auto` | `cuda` or `cpu` for nnU-Net and FastSurfer |
| `FCDF_FASTSURFER_DEVICE` | same as above | if FastSurfer's environment has CPU-only PyTorch, set `cpu` |
| `FCDF_THREADS` | `8` | CPU threads for FastSurfer |
| `FCDF_KEEP` | `1` | `0` removes intermediate files after each analysis |
| `FCDF_AUTH` | | `user:password`, needed if the app is reachable from the network |

## Data and privacy

Nothing is sent anywhere. The app listens on 127.0.0.1 unless told otherwise, it has no share link, and
Gradio's analytics are off. Uploaded scans are stored as `T1.nii.gz` and `FLAIR.nii.gz`; original file
names and DICOM headers are not kept. Scans are not defaced, so treat the jobs folder as patient data.

## Limitations

- Trained on one site. Scans from other scanners shift the surface features, which are compared with the
  training controls, so expect more surface-only (tier 3) findings until site controls are added.
- Not validated in young children or infants.
- Expects 3D scans at about 1 mm. Thicker slices are flagged in the report.
- Probabilities are model scores, not calibrated chances of disease.
- No finding does not mean no lesion: even the most sensitive rule missed 11% of lesions.

## Models

The published bundle contains two 5-fold nnU-Net ensembles, the vertex classifier and per-vertex control
statistics. It has no images. To build a bundle from your own trained models:

```bash
fcdfinder models make --out models --e2 <nnU-Net folder> --e3 <nnU-Net folder> \
    --classifier classifier.pt --controls-dir <SUBJECTS_DIR> --controls controls.txt
```

## Citation

If you use this, please cite the paper (Jha, *Surface-informed volumetric segmentation of focal cortical
dysplasia type II*, 2026) and the work it builds on: the Bonn FCD II dataset (Schuch et al., 2023,
OpenNeuro ds004199), MELD (Adler et al., 2017), nnU-Net (Isensee et al., 2021) and FastSurfer
(Henschel et al., 2020).

## Licence

GPL-3.0, as the MELD code the surface features are based on.
