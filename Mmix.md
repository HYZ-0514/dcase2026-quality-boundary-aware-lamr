# MomentMix 数据增强算法调查报告

## 一、引言

MomentMix 是专为**时序定位任务**设计的数据增强方法，通过**重组音频中的前景（时刻）和背景（非时刻）片段**生成新训练样本，同时保持查询文本与前景时刻的语义对齐。本报告基于 [momentmix/](file:///home/dcase_task6/liuyiwei/audio_la_detr/src/momentmix/) 目录源码的逐行分析。

***

## 二、数据模型

### 原始样本格式

```json
{"qid": "00000", "query": "Machinery is running...", "duration": 300.0, "vid": "Stockholm_0.0_300.0", "relevant_windows": [[27.9, 52.9]]}
```

音频数据集为**单时刻标注**，每条样本只有一个前景窗口。

### 前景与背景划分

```
|----背景1(0-27.9s)----|====前景(27.9-52.9s)====|----背景2(52.9-300s)----|
```

### 增强样本新增字段

增强后样本新增 `org_clip_ids_order`——核心数据结构，记录新序列中每个片段的来源映射：

```json
{"org_clip_ids_order": [["vid_A", [0, 5]], ["vid_A", [27, 35]], ["vid_B", [10, 20]]]}
```

每个元素 `(vid, [start_clip, end_clip])` 指明从哪个视频的哪些 clip 加载特征，使**跨视频拼接**成为可能。

***

## 三、Foreground Mix (fg\_mix)

**目标**：将长前景时刻分割为子段，与背景段交错排列，生成新时序结构。查询文本不变。

**源码**：[fgmix.py](file:///home/dcase_task6/liuyiwei/audio_la_detr/src/momentmix/fgmix.py)

### 算法流程

1. **选最长时刻**：若 < `thres_crop×2`（默认20秒），跳过
2. **随机分割**：用 `crop_clip_index` 在时刻内随机选分割点，切为多个子段。每个子段记录：
   - `clip_id`：clip 索引范围
   - `seg_sec`：clip 边界内偏移量（精确窗口重建的关键）
   - `len`：clip 数量
3. **分割背景**：交错模式 `[bg, fg, bg, fg, ..., bg]` 需要 `N_fg+1` 个背景段，不足时分割长背景
4. **随机打乱并交错**：`random.shuffle` 后交替放置
5. **重建窗口**：基于 `seg_sec` 偏移在新序列中精确计算每个子段的 `relevant_windows`
6. **构建 org\_clip\_ids\_order**：所有片段来自同一视频，仅顺序重排

### 图解

```
原始: |-----背景1-----|=========前景(40s)=========|-----背景2-----|
                        |sub1| |sub2| |sub3| |sub4|

增强: |--bg1--|--fg sub1--|--bg2--|--fg sub2--|--bg1--|--fg sub3--|--bg2--|
              [5,14]              [22,30]              [38,46]
```

### seg\_sec 偏移量机制

子段可能不对齐 clip 边界（如 `[10.3, 22.7]`），`seg_sec=[0.3, 0.3]` 记录偏移量，确保窗口重建精确到亚秒级：

```python
window_start = cum_clip_pos * clip_len + seg_sec[0]
window_end = (cum_clip_pos + seg_len) * clip_len - seg_sec[1]
```

***

## 四、Background Mix (bg\_mix)

**目标**：用其他样本的内容替换当前样本的背景段，丰富背景多样性。前景和查询不变。

**源码**：[bgmix.py](file:///home/dcase_task6/liuyiwei/audio_la_detr/src/momentmix/bgmix.py)

### 时刻数据库

预构建按长度分级的数据库，`DB_RANGE = [150, 100, 80, 60, 40, 30, 20, 10, 0]`（秒），`moment_db[i]` 存储长度 ≥ `DB_RANGE[i]` 的条目 `(qid, vid, [start, end])`。

### 算法流程

1. **适用性检查**：仅对短前景（≤30秒）样本应用
2. **匹配替换**：对每个背景段，按长度在数据库中搜索候选（最多跨3个级别、每级200次尝试），过滤同 qid/vid 的候选
3. **裁剪对齐**：候选裁剪至与原背景等长，对齐 clip 边界
4. **按时序组装**：保持原始顺序 `[背景1, 前景, 背景2]`，不随机排列
5. **重建窗口**：根据累积位置重算 `relevant_windows`
6. **构建 org\_clip\_ids\_order**：背景段 `vid` 可以来自**不同视频**

### 图解

```
原始样本A: |--背景1(0-15s)--|==前景(15-30s)==|--背景2(30-90s)--|
样本B条目:  (qid_B, vid_B, [40, 70])

增强: |--来自B(40-55s)--|==前景(15-30s)==|--来自B(55-90s)--|
```

***

## 五、增强流水线

**源码**：[run\_augment.py](file:///home/dcase_task6/liuyiwei/audio_la_detr/src/momentmix/run_augment.py)

两阶段串行执行：

```
原始数据 ──Phase 1: fg_mix──→ 中间数据 ──Phase 2: bg_mix──→ 最终数据
```

- Phase 1 保留原始样本 + 追加 fg\_mix 成功的增强样本
- Phase 2 保留 Phase 1 结果 + 追加 bg\_mix 成功的增强样本
- **时间关系词过滤**：包含 "before/after/while/during..." 等24个词的查询跳过 fg\_mix

***

## 六、增强数据到模型输入的流转

**源码**：[dataset\_mmix.py](file:///home/dcase_task6/liuyiwei/audio_la_detr/src/dataset_mmix.py)

增强样本通过 `org_clip_ids_order` 延迟绑定特征——增强阶段只记录映射，实际拼接在数据加载时执行：

```python
if 'org_clip_ids_order' in meta:
    all_feats = []
    for vid, clip_id in meta['org_clip_ids_order']:
        feat = self._feat_cache[vid]    # 预加载的原始特征缓存
        s, e = clip_id
        all_feats.append(feat[s:e])
    audio_feat = torch.cat(all_feats, dim=0)[:self.max_a_l]
```

拼接后 TEF 位置编码基于新序列长度重算，标签（span/saliency/moment\_class）基于新窗口位置重算。

***

## 七、策略总结

| 维度   | fg\_mix         | bg\_mix     |
| ---- | --------------- | ----------- |
| 操作对象 | 前景时刻            | 背景段         |
| 操作方式 | 分割+交错排列         | 替换为其他样本内容   |
| 适用条件 | 前景 ≥ 20秒        | 前景 ≤ 30秒    |
| 跨视频  | 否（同视频重排）        | 是（背景来自其他视频） |
| 时序顺序 | 随机打乱            | 保持原始顺序      |
| 窗口重建 | seg\_sec 偏移精确计算 | 累积位置重算      |

***

***

## 八、增强后数据集

| 数据集                | 文件路径                                                                         |
| ------------------ | ---------------------------------------------------------------------------- |
| Castella (增强)      | `/home/dcase_task6/liuyiwei/castella_train_release_mmix_10_augseed_42.jsonl` |
| Clotho-Moment (增强) | `/home/dcase_task6/liuyiwei/clotho_moment_train_mmix_10_augseed_42.jsonl`    |

文件命名规则：`{原始文件名}_mmix_{thres_crop}_augseed_{seed}.jsonl`，当前参数为 `thres_crop=10, seed=42`。

***

## 九、使用 audio\_la\_detr 代码进行 MomentMix 增强

### 1. 生成增强数据

```bash
cd /home/dcase_task6/liuyiwei/audio_la_detr/src

# 为 clotho-moment 生成增强数据
python -m momentmix.run_augment --dataset clotho-moment --thres_crop 10 --seed 42

# 为 castella 生成增强数据
python -m momentmix.run_augment --dataset castella --thres_crop 10 --seed 42
```

**参数说明**：

- `--dataset`：选择 `clotho-moment` 或 `castella`
- `--thres_crop`：fg\_mix 的最小子段长度阈值（秒），默认10。值越小，分割越细，增强样本越多
- `--seed`：随机种子，默认42

输出文件自动保存到 `data/` 目录，命名格式为 `{原名}_mmix_{thres_crop}_augseed_{seed}.jsonl`。

### 2. 使用增强数据训练

在配置文件中设置 `use_mmix: True` 并指向增强数据路径：

```yaml
# config_la_pretrain.yml 或 config_la_finetune.yml
use_mmix: True
train_path: data/castella_train_mmix_10_augseed_42.jsonl   # 指向增强数据
```

然后正常训练：

```bash
cd /home/dcase_task6/liuyiwei/audio_la_detr/src

# 预训练
python train_la.py --config ../config_la_pretrain.yml

# 微调（加载预训练权重）
python train_la.py --config ../config_la_finetune.yml --resume <预训练checkpoint路径>
```

### 3. 关键配置项

| 配置项          | 说明                              | 增强时建议值                 |
| ------------ | ------------------------------- | ---------------------- |
| `use_mmix`   | 是否使用增强数据集类 `StartEndDatasetMix` | `True`                 |
| `m_classes`  | 时刻长度分类边界                        | `"[15,40,300]"`        |
| `cls_both`   | 是否启用辅助长度分类损失                    | `True`（配合 m\_classes）  |
| `train_path` | 训练数据路径                          | 指向 `*_mmix_*.jsonl` 文件 |

### 4. 不使用增强数据训练

将 `use_mmix` 设为 `False`，`train_path` 指向原始数据即可：

```yaml
use_mmix: False
train_path: data/castella_train_release.jsonl
```

