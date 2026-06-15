# QD-DETR Baseline vs Modified UVCOM-Style Architecture

## 1. Original Baseline

```text
Input audio (sliding windows)                  Text query
            |                                      |
            v                                      v
      Audio encoder                           Text encoder
            |                                      |
            +--------------- Feature extractor ----+
                               |
                               v
                +--------------------------------------+
                |          DETR-based network          |
                |                                      |
                |  Cross-attention (Audio <- Text)     |
                |          -> Transformer encoder      |
                |          -> Transformer decoder      |
                +--------------------------------------+
                               |
                               v
                     Moment scores (start, end)
                               |
                               v
         Loss = span loss + label loss + saliency loss
```

## 2. Modified Architecture

```text
Input audio (sliding windows)                  Text query
            |                                      |
            v                                      v
      Audio encoder                           Text encoder
            |                                      |
            +--------------- Feature extractor ----+
                               |
                               v
        +----------------------------------------------------------+
        |             UVCOM-style DETR-based network               |
        |                                                          |
        |  1) T2V encoder: audio attends to text                   |
        |  2) V2T encoder: text attends to audio                   |
        |  3) EM-RBF text prototypes                               |
        |  4) EM-RBF audio prototypes                              |
        |  5) Local temporal conv on audio                         |
        |  6) BMRW: text prototypes refine long audio tokens       |
        |  7) Global token update from audio-text prototype sim    |
        |  8) Transformer encoder                                  |
        |  9) SlotAttention + text global semantic query init      |
        | 10) Transformer decoder                                  |
        +----------------------------------------------------------+
                               |
                 +-------------+-------------+
                 |                           |
                 v                           v
      Moment scores (start, end)     Audio-text similarity / saliency
                 |                           |
                 +-------------+-------------+
                               |
                               v
  Loss = span loss + label loss + saliency loss + similarity loss
```

## 3. Intuition

```text
Original baseline:
Text directly guides audio once, then DETR predicts moments.

Modified version:
Audio and text first interact in both directions,
then each side is summarized into semantic prototypes,
then BMRW uses text prototypes to refine long audio,
and finally DETR decodes with stronger query initialization.
```
