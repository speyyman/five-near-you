# Five Near You

Vets and pet shops sponsor rescue pets in their own state, five at a time. Built for the PetFinder.my AI Fur Good hackathon.
The demo uses fictional pets and simulated payments. No money moves.

Live demo: https://five-near-you.pages.dev

- `web/`: the static demo. The photo model runs in the visitor's browser.
- `notebook/five_near_you.ipynb`: training, validation, simulation and costs, end to end on Kaggle.
- `src/`: the scripts used while developing the model.
- `docs/writeup.md`: how it works, results and limits.

Code is MIT. See `NOTICE.md` for third-party parts. Competition data is not included.

## Setup

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu126
    uv pip install --python .venv/bin/python timm pandas scipy scikit-learn lightgbm pillow kaggle onnx onnxruntime onnxscript
    .venv/bin/kaggle competitions download petfinder-ai-fur-good -p data/archive
    .venv/bin/python src/prepare.py
    .venv/bin/python src/validate.py flags
    .venv/bin/python src/embed.py vit_small_patch14_dinov2.lvd142m dinov2s
    .venv/bin/python src/validate.py dinov2s

`bash tests/smoke.sh` checks the pipeline on made-up data.

## Demo

    .venv/bin/python src/export.py            # writes web/model/attention_int8.onnx.gz (18 MB)
    node --test tests/groups.test.mjs
    python3 -m http.server 8765 --bind 127.0.0.1    # then open http://localhost:8765/web/

`web/` is static. The scorer runs in the visitor's browser with ONNX Runtime Web 1.20.1 (MIT), kept in `web/ort/`.
`src/sponsors.py` is a simulation; its assumptions are at the top of the file.
`tests/browser.html` compares browser and Python scores on competition photos, so it only works locally.
