# FCD Lesion Finder: user guide

**Research use only. Not a medical device.** Every finding must be checked against the images.

## What you need

- A **3D T1** and a **3D FLAIR** from the same session, ideally ~1 mm voxels.
- Each as NIfTI (`.nii` or `.nii.gz`), `.mgz`, or a `.zip` of the DICOM files of **one** series.
- The app open in a web browser (usually <http://localhost:7860>; ask whoever installed it).

## Run an analysis

1. **New analysis** tab: add the T1 and the FLAIR. Give a study code as the label, **never a name**.
2. Press **Analyse**. The scans are checked straight away; a wrong file (a 2D scan, a localiser, a DWI)
   is refused with a reason.
3. The **Results** tab shows progress. One scan takes about **1.5-2 hours** on a computer with a GPU
   (3-5 hours without). You can close the browser; it keeps going. Several scans queue and run one at a time.
4. When it finishes you see the findings table, the images, and two downloads:
   - **report.html**: open it in any browser. It is self-contained and can be filed with the case.
   - **results.zip**: the masks, to open in ITK-SNAP, 3D Slicer, FSLeyes or MRIcroGL.

## Read the report

Three models look at the scan:
- a **surface detector** that compares cortical thickness, grey-white blurring and FLAIR signal at every
  point of the cortex with 84 healthy controls, and ranks its 5 most unusual regions;
- **nnU-Net**, which outlines lesions from T1 and FLAIR;
- the **main model**: nnU-Net given the surface detector's map as an extra input. It drew the closest
  outlines in the study.

Each finding gets a tier:

| Tier | Colour | Meaning | How it did in the study |
|---|---|---|---|
| 1 | red | nnU-Net and the surface detector agree | found 70% of lesions; 93% of healthy scans had no such finding |
| 2 | orange | outlined by the main model only | found 78% of lesions with the best outlines; 42% of healthy scans had at least one |
| 3 | yellow | flagged by one model only | the three tiers together found 89% of lesions, with ~5 false regions per healthy scan |

So: **tier 1 is the most trustworthy, tier 3 is "places to look"**, not a diagnosis.

Images are shown the radiological way: **the patient's right is on the left**, and every panel is
labelled R/L (or A/P on sagittal views). The *Processing check* at the end shows the brain segmentation;
if its borders do not follow the anatomy, processing failed and the findings are unreliable.

**No findings does not rule out FCD.** In the study the most sensitive rule still missed 11% of lesions.

## Open the masks on the original scan

From `results.zip`, the folder `native_FLAIR/` holds your FLAIR and the masks on the same grid:

- `lesion_outline.nii.gz`: the main model's outline
- `findings_labels.nii.gz`: every finding, numbered as in the report
- `high_confidence.nii.gz`: tier-1 regions only
- `screening_candidates.nii.gz`: everything any model flagged
- `probability_E3.nii.gz`, `probability_E2.nii.gz`: the models' scores (0-1)

In ITK-SNAP: *File > Open Main Image* (`FLAIR.nii.gz`), then *Segmentation > Open Segmentation*
(`findings_labels.nii.gz`). `native_T1/` is the same on the T1.

## Things to know

- The models were trained on one public epilepsy dataset from Bonn. On other scanners,
  in young children, or with thick-slice FLAIR, results will be less reliable; the report warns about
  unusual voxel sizes.
- Nothing leaves the computer the app runs on. Analyses stay until you delete them (**Results** tab,
  *Delete this analysis*).
- If an analysis fails, the Results tab shows the last lines of its log. Send the analysis ID (not the scan)
  to whoever installed the app.
