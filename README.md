# Quality- and Boundary-Aware Cross-Modal Refinement for Long-Audio Moment Retrieval

This repository contains the code, configuration files, and final outputs for
our DCASE 2026 Task 6 system, **Quality- and Boundary-Aware Cross-Modal
Refinement for Long-Audio Moment Retrieval**.

The system is based on the official QD-DETR baseline for DCASE 2026 Task 6, with
boundary hard negative proposal learning, quality-aware ranking, and short
proposal post-processing.

## Repository Structure

```text
.
├── src/                    # model, training, evaluation, and submission code
├── data/                   # released JSONL metadata files
├── private/                # placeholder for private submission metadata
├── config.yml              # final CASTELLA fine-tuning/evaluation config
├── config_evaluation.yml   # official evaluation/private submission template
├── config_pretraining.yml  # optional Clotho-Moment pre-training config
├── requirements.txt
└── results/                # final checkpoints, predictions, and metrics
```

The final result files are stored in `results/`. The final checkpoint is
`results/best_checkpoint.pth`.

## Git LFS Checkpoints

The checkpoint files are larger than GitHub's regular 100 MB file limit, so
they are tracked with Git LFS:

```text
results/best_checkpoint.pth
results/latest_checkpoint.pth
```

After cloning the repository, install Git LFS and download the checkpoint files:

```bash
git lfs install
git lfs pull
ls -lh results/*.pth
```

## Final Results

Final CASTELLA development-testing metrics from
`results/submission_metrics.json`:

| Metric | Score |
| --- | ---: |
| MR-full-R1@0.5 | 37.49 |
| MR-full-R1@0.7 | 25.09 |
| MR-full-mAP | 18.61 |
| MR-full-mAP@0.5 | 31.97 |
| MR-full-mAP@0.75 | 17.86 |

Best validation metrics from `results/best_castella_val_preds_metrics.json`:

| Metric | Score |
| --- | ---: |
| MR-full-R1@0.5 | 40.62 |
| MR-full-R1@0.7 | 31.82 |
| MR-full-mAP | 23.49 |
| MR-full-mAP@0.5 | 38.00 |
| MR-full-mAP@0.75 | 23.39 |

## Output Files

The repository uses two different submission-style outputs:

```text
results/submission.jsonl
results/submission_metrics.json
```

These files are for the CASTELLA development-testing split. They are used to
reproduce the reported metrics above. The predicted windows include confidence
scores in the form `[start, end, score]`.

```text
results_evaluation/private_submission.jsonl
```

This file is generated from the official evaluation/private metadata with
`src/create_submission.py`. It is the file to submit for private evaluation.
Because the official evaluation set has no public ground-truth labels, no local
metrics are produced for this file. Its predicted windows are written as
`[start, end]`.

## Step 1: Install Dependencies

The code was developed with Python 3.9 and PyTorch 2.1.0.

For CUDA 11.8:

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

For another CUDA version or CPU environment, install the matching PyTorch build
first, then run:

```bash
pip install -r requirements.txt
```

## Step 2: Prepare Data and Features

The JSONL metadata files are already included under `data/`.

Download the CLAP feature files from the official dataset releases:

- CASTELLA dataset: <https://zenodo.org/records/17412176>
- Clotho-Moment dataset: <https://zenodo.org/records/17129257>
- CASTELLA CLAP features: <https://huggingface.co/datasets/lighthouse-emnlp2024/CASTELLA_CLAP_features>
- Clotho-Moment CLAP features: <https://huggingface.co/datasets/lighthouse-emnlp2024/Clotho-Moment_CLAP_features>

After downloading the features, edit `config.yml` and `config_pretraining.yml`.
Replace the placeholder paths with your local feature directories. For the
final CASTELLA configuration, the main feature paths are:

```yaml
a_feat_dir: /your/path/to/CASTELLA_CLAP_features/clap
t_feat_dir: /your/path/to/CASTELLA_CLAP_features/clap_text
```

For pre-training, use the corresponding Clotho-Moment feature paths in
`config_pretraining.yml`.

For official evaluation/private submission generation, edit
`config_evaluation.yml`:

```yaml
submission_path: /your/path/to/evaluation/dcase2026_evaluation.jsonl
a_sub_feat_dir: /your/path/to/evaluation/features/clap
t_sub_feat_dir: /your/path/to/evaluation/features/clap_text
```

## Option A: Directly Check the Final Results

If you only want to inspect the submitted outputs, no training or inference is
required.

Important files:

```text
results/submission.jsonl
results/submission_metrics.json
results/best_castella_val_preds.jsonl
results/best_castella_val_preds_metrics.json
```

The final checkpoint files are:

```text
results/best_checkpoint.pth
results/latest_checkpoint.pth
```

## Option B: Re-run Evaluation with the Provided Checkpoint

Use this path if you want to regenerate the CASTELLA development-testing result
and metrics from the included checkpoint.

```bash
python src/evaluate.py \
  --config config.yml \
  --model_path results/best_checkpoint.pth
```

The generated files are written to `results/`:

```text
results/submission.jsonl
results/submission_metrics.json
```

## Option C: Generate the Official Evaluation Submission

Use `config_evaluation.yml` for official evaluation/private submission data.
Before running, set `submission_path`, `a_sub_feat_dir`, and `t_sub_feat_dir` to
your local evaluation metadata and feature directories.

```bash
python src/create_submission.py \
  --config config_evaluation.yml \
  --model_path results/best_checkpoint.pth
```

The generated file is written to:

```text
results_evaluation/private_submission.jsonl
```

On the local server environment used for this project, the same command can be
run with the `baseline-h` environment:

```bash
conda activate baseline-h
CUDA_VISIBLE_DEVICES=1 python -u src/create_submission.py \
  --config config_evaluation.yml \
  --model_path results/best_checkpoint.pth
```

## Option D: Reproduce Training from Scratch

For full reproduction, first pre-train on Clotho-Moment:

```bash
python src/train.py --config config_pretraining.yml
```

This creates a pre-training checkpoint under:

```text
results_pretraining/best_checkpoint.pth
```

Then fine-tune on CASTELLA:

```bash
python src/train.py \
  --config config.yml \
  --resume results_pretraining/best_checkpoint.pth
```

If you want to train only the CASTELLA stage without pre-training:

```bash
python src/train.py --config config.yml
```

To resume an interrupted final training run exactly:

```bash
python src/train.py \
  --config config.yml \
  --ckpt_resume results/latest_checkpoint.pth
```

## Final Configuration Notes

The final CASTELLA configuration is `config.yml`.
The official evaluation/private submission template is `config_evaluation.yml`.

Important settings:

```yaml
boundary_hard_neg_enable: true
boundary_hard_neg_coef: 0.05
boundary_hard_neg_margin: 0.03
quality_loss_coef: 0.5
quality_score_power: 0.5
postprocess_add_short_proposals: true
postprocess_short_proposal_lengths: [1, 2, 3]
postprocess_short_proposal_topk: 2
postprocess_nms_iou: 0.85
results_dir: results
```

## Acknowledgements

This project builds on:

- Official DCASE 2026 Task 6 baseline: <https://github.com/awkrail/dcase2026_task6_baseline>
- QD-DETR: <https://github.com/wjun0830/QD-DETR>
- Lighthouse: <https://github.com/line/lighthouse>

## Citation

```bibtex
@inproceedings{munakata2025audiomoment,
  author = {Munakata, Hokuto and Nishimura, Taichi and Nakada, Shota and Komatsu, Tatsuya},
  title = {Language-based Audio Moment Retrieval},
  booktitle = {Proc. ICASSP},
  year = {2025},
  pages = {1-5},
  _pdf = {https://arxiv.org/pdf/2409.15672}
}
```

```bibtex
@inproceedings{qddetr,
  author = {WonJun Moon and Sangeek Hyun and SangUk Park and Dongchan Park and Jae-Pil Heo},
  title = {Query-Dependent Video Representation for Moment Retrieval and Highlight Detection},
  booktitle = {Proc. CVPR},
  year = {2023}
}
```
