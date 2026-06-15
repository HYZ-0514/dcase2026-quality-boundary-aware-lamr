import torch
import torch.nn.functional as F
import numpy as np
from torch import nn

from span_utils import generalized_temporal_iou, span_cxw_to_xx
from matcher import build_matcher
from qd_detr_transformer import build_transformer
from position_encoding import build_position_encoding
from misc import accuracy


def inverse_sigmoid(x, eps=1e-3):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1/x2)


class QDDETR(nn.Module):
    def __init__(
        self,
        transformer,
        position_embed,
        txt_position_embed,
        aud_dim,
        txt_dim,
        num_queries,
        input_dropout, 
        max_a_l,
        aux_loss=True,
        span_loss_type="l1", 
        use_txt_pos=False,
        n_input_proj=2,
        neg_choose_epoch=80,
    ):
        """ Initializes the model.
        Parameters:
            transformer: torch module of the transformer architecture. See transformer.py
            position_embed: torch module of the position_embedding, See position_encoding.py
            txt_position_embed: position_embedding for text
            txt_dim: int, text query input dimension
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         QD-DETR can detect in a single audio.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            max_a_l: int, maximum #clips in audio
            span_loss_type: str, one of [l1, ce]
                l1: (center-x, width) regression.
                ce: (st_idx, ed_idx) classification.
            # foreground_thd: float, intersection over prediction >= foreground_thd: labeled as foreground
            # background_thd: float, intersection over prediction <= background_thd: labeled background
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.position_embed = position_embed
        self.txt_position_embed = txt_position_embed
        hidden_dim = transformer.d_model
        self.span_loss_type = span_loss_type
        self.max_a_l = max_a_l
        span_pred_dim = 2
        self.span_embed = MLP(hidden_dim, hidden_dim, span_pred_dim, 3)
        self.class_embed = nn.Linear(hidden_dim, 2)  # 0: background, 1: foreground
        # Quality-aware scoring head.
        # Predicts a localization quality score in [0, 1] for each query candidate.
        self.quality_embed = MLP(hidden_dim, hidden_dim, 1, 3)
        self.use_txt_pos = use_txt_pos
        self.n_input_proj = n_input_proj
        self.query_embed = nn.Embedding(num_queries, 2)
        relu_args = [True] * 3
        relu_args[n_input_proj-1] = False

        self.input_txt_proj = nn.Sequential(*[
            LinearLayer(txt_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[0]),
            LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[1]),
            LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[2])
        ][:n_input_proj])
        self.input_aud_proj = nn.Sequential(*[
            LinearLayer(aud_dim + 2, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[0]), # add pos_embedding
            LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[1]),
            LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[2])
        ][:n_input_proj])
        self.aux_loss = aux_loss

        self.saliency_proj1 = nn.Linear(hidden_dim, hidden_dim)
        self.saliency_proj2 = nn.Linear(hidden_dim, hidden_dim)

        self.hidden_dim = hidden_dim
        self.global_rep_token = torch.nn.Parameter(torch.randn(hidden_dim))
        self.global_rep_pos = torch.nn.Parameter(torch.randn(hidden_dim))
        self.negative_choose_epoch = neg_choose_epoch


    def forward(self, src_txt, src_txt_mask, src_aud, src_aud_mask, epoch=None):
        """The forward expects two tensors:
               - src_txt: [batch_size, L_txt, D_txt]
               - src_txt_mask: [batch_size, L_txt], containing 0 on padded pixels,
                    will convert to 1 as padding later for transformer
               - src_aud: [batch_size, L_aud, D_aud]
               - src_aud_mask: [batch_size, L_aud], containing 0 on padded pixels,
                    will convert to 1 as padding later for transformer

            It returns a dict with the following elements:
               - "pred_spans": The normalized boxes coordinates for all queries, represented as
                               (center_x, width). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        src_aud = self.input_aud_proj(src_aud)
        src_txt = self.input_txt_proj(src_txt)
        src = torch.cat([src_aud, src_txt], dim=1)  # (bsz, L_aud+L_txt, d)
        mask = torch.cat([src_aud_mask, src_txt_mask], dim=1).bool()  # (bsz, L_aud+L_txt)
        pos_aud = self.position_embed(src_aud, src_aud_mask)  # (bsz, L_aud, d)
        pos_txt = self.txt_position_embed(src_txt) if self.use_txt_pos else torch.zeros_like(src_txt)  # (bsz, L_txt, d)
        # pos_txt = torch.zeros_like(src_txt)
        # pad zeros for txt positions
        pos = torch.cat([pos_aud, pos_txt], dim=1)
        # (#layers, bsz, #queries, d), (bsz, L_aud+L_txt, d)

        # for global token
        mask_ = torch.tensor([[True]]).to(mask.device).repeat(mask.shape[0], 1)
        mask = torch.cat([mask_, mask], dim=1)
        src_ = self.global_rep_token.reshape([1, 1, self.hidden_dim]).repeat(src.shape[0], 1, 1)
        src = torch.cat([src_, src], dim=1)
        pos_ = self.global_rep_pos.reshape([1, 1, self.hidden_dim]).repeat(pos.shape[0], 1, 1)
        pos = torch.cat([pos_, pos], dim=1)

        audio_length = src_aud.shape[1]

        hs, reference, memory, memory_global, sim = self.transformer(
            src,
            ~mask,
            self.query_embed.weight,
            pos,
            audio_length,
            epoch=epoch,
            negative_choose_epoch=self.negative_choose_epoch,
        )
        outputs_class = self.class_embed(hs)  # (#layers, batch_size, #queries, #classes)
        outputs_quality = self.quality_embed(hs).sigmoid().squeeze(-1)
        reference_before_sigmoid = inverse_sigmoid(reference)
        tmp = self.span_embed(hs)
        outputs_coord = tmp + reference_before_sigmoid
        if self.span_loss_type == "l1":
            outputs_coord = outputs_coord.sigmoid()
        out = {
            'pred_logits': outputs_class[-1],
            'pred_spans': outputs_coord[-1],
            'pred_quality': outputs_quality[-1],
        }
        if sim:
            out["sim"] = sim

        txt_mem = memory[:, src_aud.shape[1]:]  # (bsz, L_txt, d)
        aud_mem = memory[:, :src_aud.shape[1]]  # (bsz, L_aud, d)
            
        ### Neg Pairs ###
        if sim and "negative_idx" in sim:
            src_txt_neg = src_txt[sim["negative_idx"]]
            src_txt_mask_neg = src_txt_mask[sim["negative_idx"]]
        else:
            src_txt_neg = torch.cat([src_txt[1:], src_txt[0:1]], dim=0)
            src_txt_mask_neg = torch.cat([src_txt_mask[1:], src_txt_mask[0:1]], dim=0)
        src_neg = torch.cat([src_aud, src_txt_neg], dim=1)
        mask_neg = torch.cat([src_aud_mask, src_txt_mask_neg], dim=1).bool()

        mask_neg = torch.cat([mask_, mask_neg], dim=1)
        src_neg = torch.cat([src_, src_neg], dim=1)
        pos_neg = pos.clone()  # since it does not use actual content

        _, _, memory_neg, memory_global_neg, _ = self.transformer(
            src_neg,
            ~mask_neg,
            self.query_embed.weight,
            pos_neg,
            audio_length,
            epoch=epoch,
            negative_choose_epoch=self.negative_choose_epoch,
        )
        aud_mem_neg = memory_neg[:, :src_aud.shape[1]]

        out["saliency_scores"] = (torch.sum(self.saliency_proj1(aud_mem) * self.saliency_proj2(memory_global).unsqueeze(1), dim=-1) / np.sqrt(self.hidden_dim))
        out["saliency_scores_neg"] = (torch.sum(self.saliency_proj1(aud_mem_neg) * self.saliency_proj2(memory_global_neg).unsqueeze(1), dim=-1) / np.sqrt(self.hidden_dim))
        out["audio_mask"] = src_aud_mask
        if self.aux_loss:
            out['aux_outputs'] = [
                {'pred_logits': a, 'pred_spans': b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]
        return out


class SetCriterion(nn.Module):
    """ This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(
        self,
        matcher,
        weight_dict,
        eos_coef,
        losses, 
        span_loss_type,
        max_a_l,
        saliency_margin=1,
        short_span_loss_weight=False,
        short_span_loss_min_weight=1.0,
        short_span_loss_max_weight=3.0,
        short_span_loss_ref_len=5.0,

        # Boundary hard negative proposal learning
        boundary_hard_neg_enable=False,
        boundary_hard_neg_margin=0.05,
        boundary_hard_neg_iou_min=0.45,
        boundary_hard_neg_iou_max=0.75,

        boundary_hard_neg_expand_factors=(0.25,),
        boundary_hard_neg_shrink_factors=(0.15, 0.25),
        boundary_hard_neg_shift_factors=(0.25,),
        boundary_hard_neg_offset_factors=(0.35,),

        # old lower gate, kept for backward compatibility
        boundary_hard_neg_pred_iou_gate=None,

        # new prediction IoU interval gate
        boundary_hard_neg_pred_iou_min=None,
        boundary_hard_neg_pred_iou_max=0.75,

        # balance different boundary error types
        boundary_hard_neg_balance_types=True,
        boundary_hard_neg_max_per_type=1,

    ):
        """ Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            span_loss_type: str, [l1, ce]
            max_v_l: int,
            saliency_margin: float
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.span_loss_type = span_loss_type
        self.max_a_l = max_a_l
        self.saliency_margin = saliency_margin
        self.short_span_loss_weight = short_span_loss_weight
        self.short_span_loss_min_weight = short_span_loss_min_weight
        self.short_span_loss_max_weight = short_span_loss_max_weight
        self.short_span_loss_ref_len = short_span_loss_ref_len

        self.boundary_hard_neg_enable = boundary_hard_neg_enable
        self.boundary_hard_neg_margin = boundary_hard_neg_margin
        self.boundary_hard_neg_iou_min = boundary_hard_neg_iou_min
        self.boundary_hard_neg_iou_max = boundary_hard_neg_iou_max
        self.boundary_hard_neg_expand_factors = boundary_hard_neg_expand_factors
        self.boundary_hard_neg_shrink_factors = boundary_hard_neg_shrink_factors
        self.boundary_hard_neg_shift_factors = boundary_hard_neg_shift_factors
        self.boundary_hard_neg_offset_factors = boundary_hard_neg_offset_factors

        # Backward compatibility:
        # If old config still provides boundary_hard_neg_pred_iou_gate,
        # use it as the lower bound unless a new min is explicitly provided.
        if boundary_hard_neg_pred_iou_min is None:
            if boundary_hard_neg_pred_iou_gate is not None:
                boundary_hard_neg_pred_iou_min = boundary_hard_neg_pred_iou_gate
            else:
                boundary_hard_neg_pred_iou_min = 0.45

        self.boundary_hard_neg_pred_iou_min = boundary_hard_neg_pred_iou_min
        self.boundary_hard_neg_pred_iou_max = boundary_hard_neg_pred_iou_max

        self.boundary_hard_neg_balance_types = boundary_hard_neg_balance_types
        self.boundary_hard_neg_max_per_type = boundary_hard_neg_max_per_type

        # foreground and background classification
        self.foreground_label = 0
        self.background_label = 1
        self.eos_coef = eos_coef
        empty_weight = torch.ones(2)
        empty_weight[-1] = self.eos_coef  # lower weight for background (index 1, foreground index 0)
        self.register_buffer('empty_weight', empty_weight)

    def loss_spans(self, outputs, targets, indices):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "spans" containing a tensor of dim [nb_tgt_spans, 2]
           The target spans are expected in format (center_x, w), normalized by the image size.
        """
        assert 'pred_spans' in outputs
        targets = targets["span_labels"]
        idx = self._get_src_permutation_idx(indices)
        src_spans = outputs['pred_spans'][idx]  # (#spans, max_v_l * 2)
        tgt_spans = torch.cat([t['spans'][i] for t, (_, i) in zip(targets, indices)], dim=0)  # (#spans, 2)
        if self.span_loss_type == "l1":
            loss_span = F.l1_loss(src_spans, tgt_spans, reduction='none').mean(dim=1)
            loss_giou = 1 - torch.diag(generalized_temporal_iou(span_cxw_to_xx(src_spans), span_cxw_to_xx(tgt_spans)))

            if self.short_span_loss_weight and tgt_spans.numel() > 0:
                ref_width = self.short_span_loss_ref_len / float(self.max_a_l)
                tgt_width = tgt_spans[:, 1].clamp(min=1e-6)
                span_weights = torch.sqrt(tgt_width.new_tensor(ref_width) / tgt_width)
                span_weights = span_weights.clamp(
                    min=self.short_span_loss_min_weight,
                    max=self.short_span_loss_max_weight,
                )
                loss_span = loss_span * span_weights
                loss_giou = loss_giou * span_weights
        else:  # ce
            n_spans = src_spans.shape[0]
            src_spans = src_spans.view(n_spans, 2, self.max_v_l).transpose(1, 2)
            loss_span = F.cross_entropy(src_spans, tgt_spans, reduction='none')
            loss_giou = loss_span.new_zeros([1])

        losses = {}
        losses['loss_span'] = loss_span.mean()
        losses['loss_giou'] = loss_giou.mean()
        return losses

    def loss_labels(self, outputs, targets, indices, log=True):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        # TODO add foreground and background classifier.  use all non-matched as background.
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']  # (batch_size, #queries, #classes=2)
        # idx is a tuple of two 1D tensors (batch_idx, src_idx), of the same length == #objects in batch
        idx = self._get_src_permutation_idx(indices)
        target_classes = torch.full(src_logits.shape[:2], self.background_label,
                                    dtype=torch.int64, device=src_logits.device)  # (batch_size, #queries)
        target_classes[idx] = self.foreground_label

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight, reduction="none")
        losses = {'loss_label': loss_ce.mean()}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], self.foreground_label)[0]
        return losses

    def loss_quality(self, outputs, targets, indices):
        """
        Quality prediction loss.
        Supervise pred_quality with IoU between matched predicted span and matched GT span.
        Only Hungarian matched predictions are used.
        """
        if "pred_quality" not in outputs:
            return {"loss_quality": torch.zeros([], device=outputs["pred_spans"].device)}

        idx = self._get_src_permutation_idx(indices)
        src_quality = outputs["pred_quality"][idx]
        src_spans = outputs["pred_spans"][idx]

        target_spans = torch.cat(
            [t["spans"][i] for t, (_, i) in zip(targets["span_labels"], indices)],
            dim=0,
        )

        if src_quality.numel() == 0:
            return {"loss_quality": torch.zeros([], device=outputs["pred_spans"].device)}

        with torch.no_grad():
            pred_xx = span_cxw_to_xx(src_spans)
            tgt_xx = span_cxw_to_xx(target_spans)

            inter_left = torch.maximum(pred_xx[:, 0], tgt_xx[:, 0])
            inter_right = torch.minimum(pred_xx[:, 1], tgt_xx[:, 1])
            inter = (inter_right - inter_left).clamp(min=0)

            pred_len = (pred_xx[:, 1] - pred_xx[:, 0]).clamp(min=0)
            tgt_len = (tgt_xx[:, 1] - tgt_xx[:, 0]).clamp(min=0)
            union = (pred_len + tgt_len - inter).clamp(min=1e-6)
            quality_targets = (inter / union).clamp(min=0.0, max=1.0)

        loss_quality = F.l1_loss(src_quality, quality_targets, reduction="mean")

        return {"loss_quality": loss_quality}

    def loss_saliency(self, outputs, targets, indices, log=True):
        """higher scores for positive clips"""
        if "saliency_pos_labels" not in targets:
            return {"loss_saliency": 0}

        aud_token_mask = outputs["audio_mask"]

        # Neg pair loss
        saliency_scores_neg = outputs["saliency_scores_neg"].clone()  # (N, L)
        # loss_neg_pair = torch.sigmoid(saliency_scores_neg).mean()
        
        loss_neg_pair = (- torch.log(1. - torch.sigmoid(saliency_scores_neg)) * aud_token_mask).sum(dim=1).mean()

        saliency_scores = outputs["saliency_scores"].clone()  # (N, L)
        saliency_contrast_label = targets["saliency_all_labels"]

        saliency_scores = torch.cat([saliency_scores, saliency_scores_neg], dim=1)
        saliency_contrast_label = torch.cat([saliency_contrast_label, torch.zeros_like(saliency_contrast_label)], dim=1)

        aud_token_mask = aud_token_mask.repeat([1, 2])
        saliency_scores = aud_token_mask * saliency_scores + (1. - aud_token_mask) * -1e+3

        tau = 0.5
        loss_rank_contrastive = 0.

        # for rand_idx in range(1, 13, 3):
        #     # 1, 4, 7, 10 --> 5 stages
        for rand_idx in range(1, 12):
            drop_mask = ~(saliency_contrast_label > 100)  # no drop
            pos_mask = (saliency_contrast_label >= rand_idx)  # positive when equal or higher than rand_idx

            if torch.sum(pos_mask) == 0:  # no positive sample
                continue
            else:
                batch_drop_mask = torch.sum(pos_mask, dim=1) > 0  # negative sample indicator

            # drop higher ranks
            cur_saliency_scores = saliency_scores * drop_mask / tau + ~drop_mask * -1e+3

            # numerical stability
            logits = cur_saliency_scores - torch.max(cur_saliency_scores, dim=1, keepdim=True)[0]

            # softmax
            exp_logits = torch.exp(logits)
            log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

            mean_log_prob_pos = (pos_mask * log_prob * aud_token_mask).sum(1) / (pos_mask.sum(1) + 1e-6)

            loss = - mean_log_prob_pos * batch_drop_mask

            loss_rank_contrastive = loss_rank_contrastive + loss.mean()

        loss_rank_contrastive = loss_rank_contrastive / 12

        saliency_scores = outputs["saliency_scores"]  # (N, L)
        pos_indices = targets["saliency_pos_labels"]  # (N, #pairs)
        neg_indices = targets["saliency_neg_labels"]  # (N, #pairs)
        num_pairs = pos_indices.shape[1]  # typically 2 or 4
        batch_indices = torch.arange(len(saliency_scores)).to(saliency_scores.device)
        pos_scores = torch.stack(
            [saliency_scores[batch_indices, pos_indices[:, col_idx]] for col_idx in range(num_pairs)], dim=1)
        neg_scores = torch.stack(
            [saliency_scores[batch_indices, neg_indices[:, col_idx]] for col_idx in range(num_pairs)], dim=1)
        loss_saliency = torch.clamp(self.saliency_margin + neg_scores - pos_scores, min=0).sum() \
                        / (len(pos_scores) * num_pairs) * 2  # * 2 to keep the loss the same scale

        loss_saliency = loss_saliency + loss_rank_contrastive + loss_neg_pair
        return {"loss_saliency": loss_saliency}

    def _aligned_temporal_iou(self, spans1_xx, spans2_xx):
        """
        Element-wise temporal IoU with broadcasting.
        spans1_xx: (..., 2), spans2_xx: (..., 2)
        """
        left = torch.maximum(spans1_xx[..., 0], spans2_xx[..., 0])
        right = torch.minimum(spans1_xx[..., 1], spans2_xx[..., 1])
        inter = (right - left).clamp(min=0)

        len1 = (spans1_xx[..., 1] - spans1_xx[..., 0]).clamp(min=1e-6)
        len2 = (spans2_xx[..., 1] - spans2_xx[..., 0]).clamp(min=1e-6)
        union = len1 + len2 - inter

        return inter / union.clamp(min=1e-6)

    def _pairwise_temporal_iou(self, spans1_xx, spans2_xx):
        """
        Pairwise temporal IoU.
        spans1_xx: (N, 2)
        spans2_xx: (M, 2)
        return: (N, M)
        """
        left = torch.maximum(spans1_xx[:, None, 0], spans2_xx[None, :, 0])
        right = torch.minimum(spans1_xx[:, None, 1], spans2_xx[None, :, 1])
        inter = (right - left).clamp(min=0)

        len1 = (spans1_xx[:, 1] - spans1_xx[:, 0]).clamp(min=1e-6)
        len2 = (spans2_xx[:, 1] - spans2_xx[:, 0]).clamp(min=1e-6)

        union = len1[:, None] + len2[None, :] - inter
        return inter / union.clamp(min=1e-6)


    def _aligned_generalized_temporal_iou(self, spans1_xx, spans2_xx):
        """
        Element-wise generalized temporal IoU with broadcasting.
        spans1_xx: (..., 2), spans2_xx: (..., 2)
        """
        iou = self._aligned_temporal_iou(spans1_xx, spans2_xx)

        enc_left = torch.minimum(spans1_xx[..., 0], spans2_xx[..., 0])
        enc_right = torch.maximum(spans1_xx[..., 1], spans2_xx[..., 1])
        enclosing = (enc_right - enc_left).clamp(min=1e-6)

        left = torch.maximum(spans1_xx[..., 0], spans2_xx[..., 0])
        right = torch.minimum(spans1_xx[..., 1], spans2_xx[..., 1])
        inter = (right - left).clamp(min=0)

        len1 = (spans1_xx[..., 1] - spans1_xx[..., 0]).clamp(min=1e-6)
        len2 = (spans2_xx[..., 1] - spans2_xx[..., 0]).clamp(min=1e-6)
        union = len1 + len2 - inter

        return iou - (enclosing - union) / enclosing


    def _generate_boundary_hard_negatives(self, tgt_spans):
        """
        Generate boundary hard negatives and their error type ids.

        Input:
            tgt_spans: normalized cxw spans, shape (N, 2)

        Output:
            neg_spans: normalized cxw spans, shape (N, K, 2)
            valid_mask: bool mask, shape (N, K)
            neg_type_ids: long tensor, shape (K,)

        Type ids:
            0: over-expansion
            1: under-coverage
            2: temporal shift
            3: single-boundary offset
        """
        if tgt_spans.numel() == 0:
            return (
                tgt_spans.new_zeros((0, 0, 2)),
                tgt_spans.new_zeros((0, 0), dtype=torch.bool),
                tgt_spans.new_zeros((0,), dtype=torch.long),
            )

        gt_xx = span_cxw_to_xx(tgt_spans).clamp(0, 1)

        s = gt_xx[:, 0]
        e = gt_xx[:, 1]
        w = (e - s).clamp(min=1e-6)

        candidates = []
        type_ids = []

        def add_candidate(type_id, xx):
            candidates.append(xx)
            type_ids.append(type_id)

        # type 0: over-expansion
        # [s - d, e], [s, e + d], [s - d, e + d]
        for a in list(self.boundary_hard_neg_expand_factors):
            a = float(a)
            add_candidate(0, torch.stack([s - a * w, e], dim=-1))
            add_candidate(0, torch.stack([s, e + a * w], dim=-1))
            add_candidate(0, torch.stack([s - a * w, e + a * w], dim=-1))

        # type 1: under-coverage
        # [s + d, e], [s, e - d], [s + d, e - d]
        for b in list(self.boundary_hard_neg_shrink_factors):
            b = float(b)
            add_candidate(1, torch.stack([s + b * w, e], dim=-1))
            add_candidate(1, torch.stack([s, e - b * w], dim=-1))
            add_candidate(1, torch.stack([s + b * w, e - b * w], dim=-1))

        # type 2: pure temporal shift
        # [s - d, e - d], [s + d, e + d]
        for c in list(self.boundary_hard_neg_shift_factors):
            c = float(c)
            add_candidate(2, torch.stack([s - c * w, e - c * w], dim=-1))
            add_candidate(2, torch.stack([s + c * w, e + c * w], dim=-1))

        # type 3: single-boundary offset
        # start early / start late / end early / end late
        for d in list(self.boundary_hard_neg_offset_factors):
            d = float(d)
            add_candidate(3, torch.stack([s - d * w, e], dim=-1))
            add_candidate(3, torch.stack([s + d * w, e], dim=-1))
            add_candidate(3, torch.stack([s, e - d * w], dim=-1))
            add_candidate(3, torch.stack([s, e + d * w], dim=-1))

        if len(candidates) == 0:
            return (
                tgt_spans.new_zeros((tgt_spans.shape[0], 0, 2)),
                tgt_spans.new_zeros((tgt_spans.shape[0], 0), dtype=torch.bool),
                tgt_spans.new_zeros((0,), dtype=torch.long),
            )

        neg_xx = torch.stack(candidates, dim=1).clamp(0, 1)  # (N, K, 2)

        valid_width = neg_xx[..., 1] > neg_xx[..., 0] + 1e-6

        iou = self._aligned_temporal_iou(gt_xx[:, None, :], neg_xx)
        valid_iou = (
            (iou >= self.boundary_hard_neg_iou_min)
            & (iou < self.boundary_hard_neg_iou_max)
        )

        valid_mask = valid_width & valid_iou

        neg_c = (neg_xx[..., 0] + neg_xx[..., 1]) * 0.5
        neg_w = (neg_xx[..., 1] - neg_xx[..., 0]).clamp(min=1e-6)
        neg_spans = torch.stack([neg_c, neg_w], dim=-1)

        neg_type_ids = torch.tensor(
            type_ids,
            dtype=torch.long,
            device=tgt_spans.device,
        )

        return neg_spans, valid_mask, neg_type_ids

    def loss_boundary_hardneg(self, outputs, targets, indices, log=True):
        """
        Candidate-level boundary hard negative ranking loss.

        Instead of only supervising Hungarian matched predictions, this loss
        selects all prediction queries whose best IoU with any GT is within
        [boundary_hard_neg_pred_iou_min, boundary_hard_neg_pred_iou_max].

        This better matches mAP/top10 behavior, because top10 contains many
        non-matched candidate queries.
        """
        device = outputs["pred_spans"].device

        if (not self.boundary_hard_neg_enable) or self.span_loss_type != "l1":
            rank_loss = torch.zeros([], device=device)
            return {"loss_boundary_hardneg": rank_loss}

        span_targets = targets["span_labels"]
        all_pred_spans = outputs["pred_spans"]  # (B, Q, 2)
        all_pred_logits = outputs["pred_logits"]  # (B, Q, 2)
        all_fg_probs = F.softmax(all_pred_logits, dim=-1)[..., self.foreground_label]

        selected_src_spans = []
        selected_tgt_spans = []
        selected_weights = []
        

        #debug
        debug_total_queries = 0
        debug_band_030_040 = 0
        debug_band_040_045 = 0
        debug_band_045_075 = 0
        debug_band_075_100 = 0
        debug_selected = 0

        with torch.no_grad():
            for b, tgt in enumerate(span_targets):
                cur_tgt_spans = tgt["spans"]  # (T, 2)
                if cur_tgt_spans.numel() == 0:
                    continue

                cur_pred_spans = all_pred_spans[b]  # (Q, 2)

                cur_pred_xx = span_cxw_to_xx(cur_pred_spans).clamp(0, 1)
                cur_tgt_xx = span_cxw_to_xx(cur_tgt_spans).clamp(0, 1)

                iou_mat = self._pairwise_temporal_iou(cur_pred_xx, cur_tgt_xx)  # (Q, T)

                best_iou, best_gt_idx = iou_mat.max(dim=1)  # (Q,)

                #debug
                debug_total_queries += best_iou.numel()
                debug_band_030_040 += ((best_iou >= 0.30) & (best_iou < 0.40)).sum().item()
                debug_band_040_045 += ((best_iou >= 0.40) & (best_iou < 0.45)).sum().item()
                debug_band_045_075 += ((best_iou >= 0.45) & (best_iou <= 0.75)).sum().item()
                debug_band_075_100 += (best_iou > 0.75).sum().item()

                candidate_mask = (
                    (best_iou >= self.boundary_hard_neg_pred_iou_min)
                    & (best_iou <= self.boundary_hard_neg_pred_iou_max)
                )

                candidate_idx = torch.nonzero(candidate_mask, as_tuple=False).squeeze(1)

                debug_selected += candidate_idx.numel()

                if candidate_idx.numel() > 0:
                    selected_src_spans.append((b, candidate_idx))
                    selected_tgt_spans.append(cur_tgt_spans[best_gt_idx[candidate_idx]])

                    cur_weights = all_fg_probs[b, candidate_idx].detach()
                    selected_weights.append(cur_weights)

        #debug
        if not hasattr(self, "_candidate_boundary_debug_counter"):
            self._candidate_boundary_debug_counter = 0
        if self._candidate_boundary_debug_counter < 10:
            print(
                "[candidate_boundary debug] "
                f"selected_candidates={debug_selected} "
                f"total_queries={debug_total_queries} "
                f"band_030_040={debug_band_030_040} "
                f"band_040_045={debug_band_040_045} "
                f"band_045_075={debug_band_045_075} "
                f"band_075_100={debug_band_075_100} "
                f"pred_iou_min={self.boundary_hard_neg_pred_iou_min}"
            )
            self._candidate_boundary_debug_counter += 1

        if len(selected_src_spans) == 0:
            return {"loss_boundary_hardneg": torch.zeros([], device=device)}

        src_spans_list = []
        tgt_spans_list = []

        for (b, candidate_idx), cur_tgt in zip(selected_src_spans, selected_tgt_spans):
            src_spans_list.append(all_pred_spans[b, candidate_idx])
            tgt_spans_list.append(cur_tgt)

        src_spans = torch.cat(src_spans_list, dim=0)
        tgt_spans = torch.cat(tgt_spans_list, dim=0)

        raw_weights = torch.cat(selected_weights, dim=0)  # 原始 foreground prob, shape (N,)
        cand_weights = raw_weights.clamp(min=0.05)
        cand_weights = cand_weights / cand_weights.mean().clamp(min=1e-6)

        neg_spans, valid_mask, neg_type_ids = self._generate_boundary_hard_negatives(tgt_spans)

        if valid_mask.sum() == 0:
            return {"loss_boundary_hardneg": torch.zeros([], device=device)}

        src_xx = span_cxw_to_xx(src_spans)
        tgt_xx = span_cxw_to_xx(tgt_spans)
        neg_xx = span_cxw_to_xx(neg_spans)

        # Distance from prediction to GT
        l1_gt = F.l1_loss(src_spans, tgt_spans, reduction="none").mean(dim=1)

        giou_gt = torch.diag(
            generalized_temporal_iou(src_xx, tgt_xx)
        )

        dist_gt = l1_gt + (1.0 - giou_gt)

        # Distance from prediction to each boundary hard negative
        l1_neg = torch.abs(src_spans[:, None, :] - neg_spans).mean(dim=-1)

        giou_neg = self._aligned_generalized_temporal_iou(
            src_xx[:, None, :],
            neg_xx,
        )

        dist_neg = l1_neg + (1.0 - giou_neg)

        rank_loss = torch.clamp(
            self.boundary_hard_neg_margin + dist_gt[:, None] - dist_neg,
            min=0.0,
        )

        rank_loss = rank_loss * valid_mask.float()
        rank_loss = rank_loss * cand_weights[:, None]

        if self.boundary_hard_neg_balance_types:
            type_losses = []

            for type_id in torch.unique(neg_type_ids):
                type_mask = (neg_type_ids == type_id).unsqueeze(0)
                cur_mask = valid_mask & type_mask

                if cur_mask.sum() > 0:
                    cur_loss = rank_loss[cur_mask].mean()
                    type_losses.append(cur_loss)

            if len(type_losses) == 0:
                return {"loss_boundary_hardneg": torch.zeros([], device=device)}

            rank_loss = torch.stack(type_losses).mean()

        else:
            rank_loss = rank_loss.sum() / valid_mask.float().sum().clamp(min=1.0)

        return {"loss_boundary_hardneg": rank_loss}


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx  # two 1D tensors of the same length

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_sim_loss(self, outputs, targets, indices):
        if "sim" not in outputs or "ALA_Sim" not in outputs["sim"] or "CTA_Sim" not in outputs["sim"]:
            device = outputs["pred_logits"].device
            return {"loss_sim": torch.zeros([], device=device)}

        sim_inter = outputs["sim"]["ALA_Sim"]
        sim_clip_intra, mask_clip_intra = outputs["sim"]["CTA_Sim"]

        bs = sim_inter.shape[0]
        gt_inter = torch.eye(bs, device=sim_inter.device)
        loss_inter = -0.5 * (
            (gt_inter * sim_inter.log_softmax(dim=-1)).sum(dim=-1).mean()
            + (gt_inter * sim_inter.transpose(0, 1).log_softmax(dim=-1)).sum(dim=-1).mean()
        )

        gt_clip_intra = torch.zeros_like(sim_clip_intra)
        for idx, data in enumerate(targets["span_labels"]):
            clip_total = int(mask_clip_intra[idx].sum().item())
            if clip_total <= 0:
                continue
            windows = span_cxw_to_xx(data["spans"]) * clip_total
            for window in windows:
                st = int(torch.floor(window[0]).clamp(0, clip_total - 1).item())
                ed = int(torch.ceil(window[1]).clamp(min=st + 1, max=clip_total).item())
                gt_clip_intra[idx, st:ed] = 1

        valid_mask = mask_clip_intra.float()
        clip_log_prob = sim_clip_intra.log_softmax(dim=-1)
        clip_pos = gt_clip_intra * valid_mask
        loss_clip = -(
            (clip_log_prob * clip_pos).sum(dim=-1) / clip_pos.sum(dim=-1).clamp(min=1.0)
        ).mean()

        return {"loss_sim": 0.5 * loss_inter + 0.5 * loss_clip}

    def get_loss(self, loss, outputs, targets, indices, **kwargs):
        loss_map = {
            "spans": self.loss_spans,
            "labels": self.loss_labels,
            "saliency": self.loss_saliency,
            "quality": self.loss_quality,
            "boundary_hardneg": self.loss_boundary_hardneg,
            "similarity": self.get_sim_loss,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        # list(tuples), each tuple is (pred_span_indices, tgt_span_indices)

        indices = self.matcher(outputs_without_aux, targets)
        losses_target = self.losses

        # Compute all the requested losses
        losses = {}
        for loss in losses_target:
            losses.update(self.get_loss(loss, outputs, targets, indices))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                losses_target = self.losses

                for loss in losses_target:
                    if "saliency" == loss:
                        continue
                    if "similarity" == loss:
                        continue
                    if "boundary_hardneg" == loss:
                        continue
                    if "quality" == loss:
                        continue

                    kwargs = {}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)
        return losses


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class LinearLayer(nn.Module):
    """linear layer configurable with layer normalization, dropout, ReLU."""

    def __init__(self, in_hsz, out_hsz, layer_norm=True, dropout=0.1, relu=True):
        super(LinearLayer, self).__init__()
        self.relu = relu
        self.layer_norm = layer_norm
        if layer_norm:
            self.LayerNorm = nn.LayerNorm(in_hsz)
        layers = [
            nn.Dropout(dropout),
            nn.Linear(in_hsz, out_hsz)
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """(N, L, D)"""
        if self.layer_norm:
            x = self.LayerNorm(x)
        x = self.net(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x  # (N, L, D)


def build_model(args):
    # the `num_classes` naming here is somewhat misleading.
    # it indeed corresponds to `max_obj_id + 1`, where max_obj_id
    # is the maximum id for a class in your dataset. For example,
    # COCO has a max_obj_id of 90, so we pass `num_classes` to be 91.
    # As another example, for a dataset that has a single class with id 1,
    # you should pass `num_classes` to be 2 (max_obj_id + 1).
    # For more details on this, check the following discussion
    # https://github.com/facebookresearch/qd_detr/issues/108#issuecomment-650269223
    device = torch.device(args.device)
    transformer = build_transformer(args)
    position_embedding, txt_position_embedding = build_position_encoding(args)

    model = QDDETR(
        transformer,
        position_embedding,
        txt_position_embedding,
        max_a_l=args.max_a_l,
        txt_dim=args.t_feat_dim,
        aud_dim=args.a_feat_dim,
        aux_loss=args.aux_loss,
        num_queries=args.num_queries,
        input_dropout=args.input_dropout,
        span_loss_type=args.span_loss_type,
        n_input_proj=args.n_input_proj,
        neg_choose_epoch=getattr(args, "neg_choose_epoch", 80),
    )

    matcher = build_matcher(args)
    weight_dict = {
        "loss_span": args.span_loss_coef,
        "loss_giou": args.giou_loss_coef,
        "loss_label": args.label_loss_coef,
        "loss_saliency": args.lw_saliency
    }
    sim_loss_coef = getattr(args, "sim_loss_coef", 0.0)
    if sim_loss_coef != 0:
        weight_dict["loss_sim"] = sim_loss_coef

    if getattr(args, "boundary_hard_neg_enable", False):
        weight_dict["loss_boundary_hardneg"] = getattr(args, "boundary_hard_neg_coef", 0.05)

    quality_loss_coef = getattr(args, "quality_loss_coef", 0)
    if quality_loss_coef > 0:
        weight_dict["loss_quality"] = quality_loss_coef

    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({
                k + f'_{i}': v
                for k, v in weight_dict.items()
                if k not in {
                    "loss_saliency",
                    "loss_sim",
                    "loss_boundary_hardneg",
                    "loss_quality",
                }  # only apply to main loss
            })
        weight_dict.update(aux_weight_dict)

    losses = ['spans', 'labels', 'saliency']
    if getattr(args, "boundary_hard_neg_enable", False):
        losses.append("boundary_hardneg")

    if quality_loss_coef > 0:
        losses.append("quality")

    if sim_loss_coef != 0:
        losses.append("similarity")

    criterion = SetCriterion(
        matcher=matcher,
        weight_dict=weight_dict,
        losses=losses,
        eos_coef=args.eos_coef,
        span_loss_type=args.span_loss_type, 
        max_a_l=args.max_a_l,
        saliency_margin=args.saliency_margin,

        short_span_loss_weight=getattr(args, "short_span_loss_weight", False),
        short_span_loss_min_weight=getattr(args, "short_span_loss_min_weight", 1.0),
        short_span_loss_max_weight=getattr(args, "short_span_loss_max_weight", 3.0),
        short_span_loss_ref_len=getattr(args, "short_span_loss_ref_len", 5.0),

        boundary_hard_neg_enable=getattr(args, "boundary_hard_neg_enable", False),
        boundary_hard_neg_margin=getattr(args, "boundary_hard_neg_margin", 0.03),
        boundary_hard_neg_iou_min=getattr(args, "boundary_hard_neg_iou_min", 0.45),
        boundary_hard_neg_iou_max=getattr(args, "boundary_hard_neg_iou_max", 0.75),

        boundary_hard_neg_expand_factors=getattr(args, "boundary_hard_neg_expand_factors", [0.25]),
        boundary_hard_neg_shrink_factors=getattr(args, "boundary_hard_neg_shrink_factors", [0.15, 0.25]),
        boundary_hard_neg_shift_factors=getattr(args, "boundary_hard_neg_shift_factors", [0.25]),
        boundary_hard_neg_offset_factors=getattr(args, "boundary_hard_neg_offset_factors", [0.35]),

        boundary_hard_neg_pred_iou_gate=getattr(args, "boundary_hard_neg_pred_iou_gate", None),
        boundary_hard_neg_pred_iou_min=getattr(args, "boundary_hard_neg_pred_iou_min", 0.45),
        boundary_hard_neg_pred_iou_max=getattr(args, "boundary_hard_neg_pred_iou_max", 0.75),

        boundary_hard_neg_balance_types=getattr(args, "boundary_hard_neg_balance_types", True),
        boundary_hard_neg_max_per_type=getattr(args, "boundary_hard_neg_max_per_type", 1),

    )
    criterion.to(device)
    return model, criterion
