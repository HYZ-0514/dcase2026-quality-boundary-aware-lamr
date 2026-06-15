import math

import torch

from span_utils import span_cxw_to_xx


def _get_opt(opt, name, default):
    return getattr(opt, name, default)


def _normalize_saliency(saliency):
    saliency = saliency.float()
    valid = torch.isfinite(saliency)
    if not valid.any():
        return torch.zeros_like(saliency)

    safe_saliency = torch.where(valid, saliency, torch.zeros_like(saliency))
    min_val = safe_saliency[valid].min()
    max_val = safe_saliency[valid].max()
    if float(max_val - min_val) < 1e-6:
        return torch.zeros_like(saliency)
    return (safe_saliency - min_val) / (max_val - min_val)


def _clip_window(start, end, duration):
    start = max(0.0, min(float(start), float(duration)))
    end = max(0.0, min(float(end), float(duration)))
    if end <= start:
        end = min(float(duration), start + 1e-3)
    return start, end


def _window_to_indices(start, end, saliency_len, clip_length):
    if saliency_len <= 0:
        return 0, 0

    st_idx = int(math.floor(start / clip_length))
    ed_idx = int(math.ceil(end / clip_length))
    st_idx = max(0, min(st_idx, saliency_len - 1))
    ed_idx = max(st_idx + 1, min(ed_idx, saliency_len))
    return st_idx, ed_idx


def _saliency_features(saliency, start, end, clip_length):
    st_idx, ed_idx = _window_to_indices(start, end, len(saliency), clip_length)
    segment = saliency[st_idx:ed_idx]
    if len(segment) == 0:
        return 0.0, 0.0
    return float(segment.mean()), float(segment.max())


def _refine_window_by_saliency(start, end, saliency, clip_length, opt):
    if not _get_opt(opt, "postprocess_refine_boundary", False):
        return start, end

    min_len = float(_get_opt(opt, "postprocess_refine_min_length", clip_length))
    max_refine_len = float(_get_opt(opt, "postprocess_refine_max_window_length", 60))
    if end - start < min_len or end - start > max_refine_len:
        return start, end

    st_idx, ed_idx = _window_to_indices(start, end, len(saliency), clip_length)
    segment = saliency[st_idx:ed_idx]
    if len(segment) <= 1:
        return start, end

    threshold = torch.quantile(
        segment,
        float(_get_opt(opt, "postprocess_refine_quantile", 0.4)),
    )
    peak = int(torch.argmax(segment))
    left = peak
    right = peak
    while left > 0 and segment[left - 1] >= threshold:
        left -= 1
    while right + 1 < len(segment) and segment[right + 1] >= threshold:
        right += 1

    refined_start = (st_idx + left) * clip_length
    refined_end = (st_idx + right + 1) * clip_length
    center = (refined_start + refined_end) * 0.5
    if refined_end - refined_start < min_len:
        refined_start = center - min_len * 0.5
        refined_end = center + min_len * 0.5

    duration_hint = max(end, refined_end)
    refined_start, refined_end = _clip_window(refined_start, refined_end, duration_hint)
    refined_start = max(start, refined_start)
    refined_end = min(end, refined_end)
    if refined_end - refined_start < min_len:
        return start, end
    return refined_start, refined_end


def _temporal_iou(window_a, window_b):
    inter = max(0.0, min(window_a[1], window_b[1]) - max(window_a[0], window_b[0]))
    union = max(window_a[1], window_b[1]) - min(window_a[0], window_b[0])
    return inter / union if union > 0 else 0.0


def _add_short_proposals(candidates, saliency, duration, clip_length, opt):
    if not _get_opt(opt, "postprocess_add_short_proposals", False):
        return candidates

    if len(saliency) == 0:
        return candidates

    topk = int(_get_opt(opt, "postprocess_short_proposal_topk", 5))
    lengths = _get_opt(opt, "postprocess_short_proposal_lengths", [1, 2, 3, 5])
    base_coef = float(_get_opt(opt, "postprocess_short_proposal_base_coef", 0.75))
    best_base_score = max([c["base_score"] for c in candidates], default=0.0)

    peak_scores = []
    for idx in range(len(saliency)):
        left = saliency[idx - 1] if idx > 0 else saliency[idx]
        right = saliency[idx + 1] if idx + 1 < len(saliency) else saliency[idx]
        if saliency[idx] >= left and saliency[idx] >= right:
            peak_scores.append((float(saliency[idx]), idx))

    peak_scores = sorted(peak_scores, key=lambda x: x[0], reverse=True)[:topk]
    for _, idx in peak_scores:
        center = (idx + 0.5) * clip_length
        for length in lengths:
            length = float(length)
            start = center - length * 0.5
            end = center + length * 0.5
            start, end = _clip_window(start, end, duration)
            candidates.append(
                {
                    "start": start,
                    "end": end,
                    "base_score": best_base_score * base_coef,
                    "source": "short",
                }
            )
    return candidates


def _score_candidates(candidates, saliency, clip_length, opt):
    mean_coef = float(_get_opt(opt, "postprocess_saliency_mean_coef", 0.2))
    max_coef = float(_get_opt(opt, "postprocess_saliency_max_coef", 0.1))
    length_penalty = float(_get_opt(opt, "postprocess_length_penalty_coef", 0.02))

    for cand in candidates:
        mean_sal, max_sal = _saliency_features(
            saliency,
            cand["start"],
            cand["end"],
            clip_length,
        )
        window_len = max(cand["end"] - cand["start"], 1e-6)
        cand["score"] = (
            cand["base_score"]
            + mean_coef * mean_sal
            + max_coef * max_sal
            - length_penalty * math.log1p(window_len)
        )
    return candidates


def _select_top_candidates(candidates, opt):
    nms_iou = float(_get_opt(opt, "postprocess_nms_iou", 0.9))
    topk = int(_get_opt(opt, "postprocess_topk", 10))
    max_before_nms = int(_get_opt(opt, "postprocess_max_before_nms", 80))

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
    candidates = candidates[:max_before_nms]

    selected = []
    for cand in candidates:
        if nms_iou > 0 and any(
            _temporal_iou((cand["start"], cand["end"]), (prev["start"], prev["end"])) > nms_iou
            for prev in selected
        ):
            continue
        selected.append(cand)
        if len(selected) >= topk:
            break
    return selected


def build_ranked_predictions(meta, pred_spans, class_scores, saliency_scores, opt):
    duration = float(meta["duration"])
    clip_length = float(_get_opt(opt, "clip_length", 1))
    saliency = _normalize_saliency(saliency_scores.cpu())

    spans = span_cxw_to_xx(pred_spans.cpu()) * duration
    candidates = []
    for span, score in zip(spans, class_scores.cpu()):
        start, end = _clip_window(float(span[0]), float(span[1]), duration)
        start, end = _refine_window_by_saliency(start, end, saliency, clip_length, opt)
        candidates.append(
            {
                "start": start,
                "end": end,
                "base_score": float(score),
                "source": "model",
            }
        )

    candidates = _add_short_proposals(candidates, saliency, duration, clip_length, opt)
    candidates = _score_candidates(candidates, saliency, clip_length, opt)
    candidates = _select_top_candidates(candidates, opt)

    return [
        [float(f"{cand['start']:.4f}"), float(f"{cand['end']:.4f}"), float(f"{cand['score']:.4f}")]
        for cand in candidates
    ]
