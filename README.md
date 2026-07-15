# RINO: RGB In, RGB Out

Official PyTorch implementation of "Let RGB Be the Language of Vision".

**Authors:** Timing Yang, Jinrui Yang, Xinlong Li, Yuhan Wang, Haoran Li, Yanqing Liu, Guoyizhe Wei, Jixuan Ying, Chen Wei, Rama Chellappa, Yuyin Zhou, Cihang Xie, Alan Yuille, Feng Wang\*

Johns Hopkins University · UC Santa Cruz · Carnegie Mellon University · Rice University

<sub>\*Project lead</sub>

<p align="center">
  <img src="assets/teaser.png" width="100%"
       alt="RINO unifies vision under a single RGB interface: one frozen image editor, driven by a task-specific prompt, handles estimation (depth, normals, segmentation, detection, pose, referring) and the corresponding conditioned generation.">
</p>
<p align="center"><em>RINO renders every input and output as RGB, so one frozen image editor handles
both estimation and conditioned generation — no task-specific module.</em></p>

Zero-shot vision benchmarks for open-source image-edit models under a single
RGB-to-RGB interface. Every task is expressed as image editing: understanding
tasks render the structured output (mask, depth, normals, pose, …) as an RGB
image, and conditioned-generation tasks consume an RGB condition. No
task-specific head, encoder, decoder, or adapter is added — the editor is used
as a frozen black box.

Each task follows the same layout — `<task>/evaluate/` for code, `<task>/output/`
for runtime results — and is scored by **copied official metric code** so the
numbers are comparable to the literature. See each task's README for full
details.

## Backends

Three open-source image editors, all used as a black-box RGB-to-RGB editor
(released weights, no fine-tuning), wired up in [`core/`](core/):

- Qwen-Image-Edit — `Qwen/Qwen-Image-Edit-2511`
- FireRed-Image-Edit — `FireRedTeam/FireRed-Image-Edit-1.0`
- LongCat-Image-Edit — `meituan-longcat/LongCat-Image-Edit`

Every task accepts `BACKEND=qwen|firered|longcat` with a matching `MODEL=<hf-id>`.

## Usage

Install once:

```bash
git clone https://github.com/yangtiming/RINO && cd RINO
pip install -r requirements.txt
```

Every task is self-contained under its own directory and follows the same
shape — `<task>/evaluate/` holds the code, results land in `<task>/output/` at
runtime. The common recipe is:

```bash
export DATA_ROOT=/path/to/dataset      # the dataset that task uses
cd <task>
bash evaluate/launch.sh                # shards across N GPUs; BACKEND / MODEL / N_GPUS / STEPS overridable
```

Model weights are pulled from Hugging Face on first run — pick an editor with
`BACKEND=qwen|firered|longcat` and a matching `MODEL=<hf-id>`. See each task's
README (`<task>/README.md`) for its dataset and exact run command.
