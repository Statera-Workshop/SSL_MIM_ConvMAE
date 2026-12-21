# SSL_MIM_ConvMAE

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36 (pre-training unlabelled; linear probe on the 36 classes) |
| Verdict | **pass** - converged, probe above random-init |
| Metric | linear-probe top-1 (36 classes) = **0.868** (reference: chance / trivial baseline = 0.6959) |
| Training loss, first 10 % → last 10 % | 0.71318 → 0.23938 |
| Compute | 0.037 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

ConvMAE (Gao et al. 2022): conv stages at 32 / 16 px with masked convolution + transformer stage on 8x8 tokens (visible only, 75 % masked), MAE decoder (dim 128, 2 blocks) on normalised pixels. Workshop: no multi-scale fusion into the decoder; pre-training 4000 steps x 128 crops; probe on 26716 / 6699 crops; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ssl_img.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ssl_img.py --model convmae
python - <<'EOF'
import json; print(json.load(open("runs/ssl_convmae/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
