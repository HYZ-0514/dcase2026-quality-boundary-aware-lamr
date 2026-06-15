# DCASE 2026 Task 6 Final System

This repository contains the full code, configuration, and final result files
for our DCASE 2026 Task 6 audio moment retrieval system.

The project is based on the official DCASE 2026 Task 6 QD-DETR baseline, with
additional boundary hard negative proposal learning, quality-aware ranking, and
short proposal post-processing.

## Repository Structure

```text
.
├── src/                                      # training, evaluation, model, and submission code
├── data/                                     # released JSONL metadata files
├── private/                                  # placeholder for private submission metadata
├── config.yml                               # baseline CASTELLA config
├── config_pretraining.yml                   # Clotho-Moment pre-training config
├── config_castella_boundary_hardneg_short.yml
├── requirements.txt
└── results_boundary_hardneg_shortprop_v8/    # final experiment outputs
```

The final submitted run is:

```text
results_boundary_hardneg_shortprop_v8
```

Its configuration file is:

```text
config_castella_boundary_hardneg_short.yml
```

## Final Results

Metrics from `results_boundary_hardneg_shortprop_v8/submission_metrics.json`:

| Metric | Score |
| --- | ---: |
| MR-full-R1@0.5 | 37.49 |
| MR-full-R1@0.7 | 25.09 |
| MR-full-mAP | 18.61 |
| MR-full-mAP@0.5 | 31.97 |
| MR-full-mAP@0.75 | 17.86 |

Best validation metrics from
`results_boundary_hardneg_shortprop_v8/best_castella_val_preds_metrics.json`:

| Metric | Score |
| --- | ---: |
| MR-full-R1@0.5 | 40.62 |
| MR-full-R1@0.7 | 31.82 |
| MR-full-mAP | 23.49 |
| MR-full-mAP@0.5 | 38.00 |
| MR-full-mAP@0.75 | 23.39 |

## Installation

The code was developed with Python 3.9 and PyTorch 2.1.0.

Install PyTorch according to your CUDA environment. For CUDA 11.8:

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data and Features

Download the CASTELLA and Clotho-Moment feature files following the official
DCASE 2026 Task 6 baseline instructions:

- CASTELLA dataset: <https://zenodo.org/records/17412176>
- Clotho-Moment dataset: <https://zenodo.org/records/17129257>
- CASTELLA CLAP features: <https://huggingface.co/datasets/lighthouse-emnlp2024/CASTELLA_CLAP_features>
- Clotho-Moment CLAP features: <https://huggingface.co/datasets/lighthouse-emnlp2024/Clotho-Moment_CLAP_features>

The JSONL metadata files are included under `data/`.

The feature paths in `config_castella_boundary_hardneg_short.yml` are absolute
paths from the training machine. Before running on another machine, update:

```yaml
a_feat_dir:
t_feat_dir:
a_sub_feat_dir:
t_sub_feat_dir:
```

## Training

Train the final model configuration:

```bash
python src/train.py --config config_castella_boundary_hardneg_short.yml
```

Resume from a pretrained or fine-tuned checkpoint:

```bash
python src/train.py --config config_castella_boundary_hardneg_short.yml --resume path/to/checkpoint.pth
```

Resume the exact latest training state:

```bash
python src/train.py --config config_castella_boundary_hardneg_short.yml --ckpt_resume results_boundary_hardneg_shortprop_v8/latest_checkpoint.pth
```

## Evaluation

Evaluate the best checkpoint on the validation split:

```bash
python src/evaluate.py \
  --config config_castella_boundary_hardneg_short.yml \
  --model_path results_boundary_hardneg_shortprop_v8/best_checkpoint.pth
```

Create the final submission file:

```bash
python src/create_submission.py \
  --config config_castella_boundary_hardneg_short.yml \
  --model_path results_boundary_hardneg_shortprop_v8/best_checkpoint.pth
```

The final output file is:

```text
results_boundary_hardneg_shortprop_v8/submission.jsonl
```

## Final Experiment Settings

Important additions in `config_castella_boundary_hardneg_short.yml`:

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
```

## Checkpoints and Git LFS

The `.pth` checkpoint files are larger than GitHub's regular 100 MB file limit,
so they are tracked with Git LFS.

Install Git LFS before pushing or cloning with checkpoints:

```bash
git lfs install
```

After cloning:

```bash
git lfs pull
ls -lh results_boundary_hardneg_shortprop_v8/*.pth
```

## Included Final Output Files

```text
results_boundary_hardneg_shortprop_v8/
├── best_checkpoint.pth
├── latest_checkpoint.pth
├── best_castella_val_preds.jsonl
├── best_castella_val_preds_metrics.json
├── latest_castella_val_preds.jsonl
├── latest_castella_val_preds_metrics.json
├── submission.jsonl
├── submission_metrics.json
├── train.log
└── val.log
```

## Acknowledgements

This project builds on the DCASE 2026 Task 6 baseline and QD-DETR:

- Official baseline: <https://github.com/awkrail/dcase2026_task6_baseline>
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
