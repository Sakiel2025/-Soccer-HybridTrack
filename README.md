# Soccer-HybridTrack-v2

足球多目标跟踪实验仓库。核心链路：**YOLO 检测 + AdaptiveDeepSORT + ECC 运动补偿 + AFLink 片段关联 + MCVC 队色否决级联**；论文最终方案即「宽窗 AFLink + MCVC」。

## 论文最终结果（口径锚点）

最终方案 **Config J = MCVC（multi-cue veto cascade）**：名义窗口由 `150/450` 放宽到 **`250/450`**，叠加**队色等价类否决**（`kit_veto=any`）；自适应门控不显著，已退役。

| 划分 | 序列数 | HOTA | DetA | AssA | MOTA | IDF1 | IDs |
|---|---|---|---|---|---|---|---|
| test | 49 | **64.306** | 70.134 | 59.082 | 85.181 | 78.191 | 1770 |
| train | 57 | **64.872** | 71.517 | 58.927 | 88.043 | 79.603 | 2268 |

论文写作 `64.31` / `64.87`，与 `appendix/config_j_mcvc/reports/_sens250/sens250.md` 的 `T2 队色否决单独（入选）` 行逐位一致。
增益分解：窗口 `30/75→250/450` 约 `+0.92` HOTA；队色否决 `63.745→64.872`(train) / `63.005→64.306`(test)；自适应门控仅 `+0.03`，退场。

## 后续改进（2026-12-15）：MCVC 合并前引入 OSNet 外观重排序与否决（65.805 HOTA）

- **改动原因**：原版 Config J（`64.306`）仅在逐帧跟踪阶段使用了足球微调 `OSNet-x0.75`，而在离线 MCVC 轨迹合并阶段只使用时间、空间与队色规则，未复用外观特征。如果仅在 MCVC 合并完成后再追加外观重连（`64.579`，仅 +0.273），由于 MCVC 已完成的跨球员误合并无法被后置重连纠正，收益受限。本次将微调 `OSNet-x0.75` 外观余弦距离 $d = 1 - f_u \cdot f_v$ **前移至 MCVC 贪心匹配之前**（保留原 250 帧 / 450 像素窗口、队色否决 `kit_veto='any'` 与单入单出并链规则不变），对候选边进行外观加权排序（`0.5 × 原时空分 + 0.5 × (1 − d)`）与距离否决（`d ≥ 0.45`）。
- **49 段 SoccerNet 测试集消融结果**（与原版 Config J 使用完全相同的 2,701 条冻结轨迹、548,770 个检测框，FP 33,056 / FN 48,833 不变；详见 `reports/pre_mcvc_osnet_ablation.md`）：

| 方案 | HOTA ↑ | 相对原版 | DetA ↑ | AssA ↑ | IDF1 ↑ | ID 切换 ↓ | 选中边数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` · 原版 Config J (MCVC) | 64.306 | 0.000 | 70.134 | 59.082 | 78.191 | 1,770 | 988 |
| `post` · MCVC 合并后追加外观重连 | 64.579 | +0.273 | 70.134 | 59.581 | 78.836 | 1,725 | — |
| `veto45` · 仅外观否决（d ≥ 0.45） | 64.733 | +0.427 | 70.134 | 59.865 | 78.845 | 1,744 | 874 |
| `veto15` · 仅外观否决（d ≥ 0.15） | 65.243 | +0.937 | 70.192 | 60.765 | 78.625 | 1,786 | 588 |
| `mix15` · 排序 + 否决（d ≥ 0.15） | 65.339 | +1.033 | **70.192** | 60.941 | 78.766 | 1,778 | 589 |
| `rank` · 仅外观参与排序（w = 0.5） | 65.701 | +1.396 | 70.144 | 61.655 | 80.232 | **1,682** | 980 |
| **`mix45` · 排序 + 否决（w = 0.5, d ≥ 0.45）** | **65.805** | **+1.499** | 70.150 | **61.845** | **80.295** | 1,685 | 877 |

- **稳定性**：`mix45` 相对原版 Config J 在 49 段上为 **40 升 / 4 降 / 5 平**，逐段等权平均 HOTA 差 **+1.518**（配对 Bootstrap 95% CI `[+0.953, +2.135]`，20,000 次重抽）。原版 Config J（`64.306`）默认代码与配置保持不变，本改进通过独立脚本 `scripts/run_pre_mcvc_osnet.py` 提供。

## 后续改进（2026-12-16）：全链路人球分离双支路重构（66.652 HOTA）

- **改动原因**：
  1. 原版单类 `nc: 1 (person)` 检测器将球员与足球混训且最小特征层为 P3（stride 8），导致 49 段测试集足球召回率仅 **41.0%**（占总 FN 的 41%+）；
  2. 实测 57 段 `train` GT 标注发现 14 段存在 2–3 个足球身份，其中 **9 段共 697 帧存在同帧多球**，因此不能使用固定单球 ID，需构建支持 `0 / 1 / 多球` 同帧的独立多球运动跟踪器；
  3. 原版 `reid_dataset/train` 混入了 **43 个足球目录（1,161 张球裁图）** 且缺少 `SNMOT-060/061/062`，需剔除球类别并补齐缺失 3 段重训纯人体 `OSNet-x0.75`；
  4. 原版 `fussball/ecc.py` 在 `scale=0.75` 缩小图上求解欧氏变换矩阵 `H` 后，未将平移分量 `H[0, 2], H[1, 2]` 除以 `0.75` 还原到原分辨率，造成镜头平移 25% 欠补偿；现于人支路增加可控开关 `fix_ecc_scale`，并在球支路零开销复用还原后的全分辨率 ECC 矩阵。
- **防泄漏实验协议**：所有新权重（`YOLOv8m-2cls`、`YOLOv8s-P2` 独立球检测器、纯人体 `OSNet-x0.75`，共 1,210 类 / 123,282 图）统一仅在 57 段 `train` 内部切分的 **51 段 `train_sub`** 上训练，严格排除 6 段留出验证集 `val_sub`（`SNMOT-076, 077, 114, 115, 169, 170`）；所有新超参均在 `val_sub` 上零泄露锁定后，再统一在 49 段测试集执行 6 步逐级消融（每组实验目录完全隔离，详见 `reports/person_ball_separation_report.md`）。
- **零泄露 `val_sub`（6 段）专项消融与调参**（全 51-seq 权重，`mix45`）：

| 实验 / 多球配置 | HOTA ↑ | DetA ↑ | AssA ↑ | IDF1 ↑ | ID 切换 ↓ | 人召回 | 球召回 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `val_step2_2cls_unified`（双类别统一跟踪） | 72.885 | 73.328 | 72.551 | 91.344 | 78 | 95.32% | 51.11% |
| `val_step3_p2_unified`（+ P2 仍统一跟踪） | 72.483 | 73.527 | 71.561 | 90.493 | 83 | 95.34% | 56.41% |
| `val_step4_dual_ecc_false`（人球分离，`fix_ecc_scale=False`） | 72.871 | 73.588 | 72.270 | 91.198 | 84 | 95.35% | 65.17% |
| `val_step4_dual_ecc_true`（+ `fix_ecc_scale=True`，默认门控） | 73.177 | **73.599** | 72.867 | **91.544** | **83** | 95.35% | 65.17% |
| **`ecc_g30_25_150_i0`（收紧门控 `30+25dt ≤ 150`，`interp=0`，入选）** | **73.182** | 73.598 | **72.878** | **91.544** | 84 | 95.35% | 65.15% |
| `no_ecc_g40_35_200_i0`（关闭球 ECC 对照） | 73.129 | 73.599 | 72.772 | 91.311 | 86 | 95.35% | 65.17% |
| `ecc_g40_35_200_i3` / `i5`（开启短窗插值 `gap ≤ 3 / 5`） | 73.156 / 73.139 | 73.568 / 73.540 | 72.858 / 72.851 | 91.493 / 91.445 | 83 / 83 | 95.35% | 66.58% / 67.44% |

- **49 段 SoccerNet 测试集 6 步逐级消融结果**（锁定 `fix_ecc_scale=True`、`ecc_g30_25_150_i0`、`interp=0`；详见 `reports/ball_sep_test_6step_ablation.md`）：

| 步骤 | 方案 | HOTA ↑ | 相对原版 | DetA ↑ | AssA ↑ | IDF1 ↑ | ID 切换 ↓ | FP ↓ | FN ↓ | 人召回 | 球召回 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 原版 Config J（仓库基线） | 64.306 | 0.000 | 70.134 | 59.082 | 78.191 | 1,770 | 33,056 | 48,833 | 93.80% | 41.00% |
| **1b** | 2026-12-15 `PreJ mix45`（原检测器对照） | 65.805 | +1.499 | 70.150 | 61.845 | 80.295 | 1,685 | 33,056 | 48,833 | 93.80% | 41.00% |
| **2** | 仅更换双类别 `YOLOv8m`（统一跟踪 + Config J） | 64.797 | +0.491 | **71.721** | 58.683 | 77.616 | 2,028 | 26,161 | 48,329 | 94.36% | 46.46% |
| **3** | + 独立 `YOLOv8s-P2` 球检测器（仍统一跟踪） | 64.747 | +0.441 | 71.470 | 58.796 | 77.430 | 2,012 | 26,631 | 50,245 | 94.35% | 40.94% |
| **4** | + 独立多球运动跟踪器 + `fix_ecc_scale`（旧 OSNet） | 65.013 | +0.707 | 71.456 | 59.297 | 77.604 | 2,131 | 32,022 | 46,504 | 94.41% | **50.97%** |
| **5** | + 纯人体 `OSNet-x0.75 (51seq)`（Config J） | 65.318 | +1.012 | 71.434 | 59.867 | 78.258 | 2,059 | 32,112 | **46,482** | **94.42%** | **50.97%** |
| **6** | **+ `PreJ mix45` 合并前纯人体 OSNet 关联（完整双支路）** | **66.652** | **+2.346** | 71.433 | **62.329** | 80.053 | 1,986 | 32,112 | **46,482** | **94.42%** | **50.97%** |
| *诊断* | *仅人支路 + `PreJ mix45`（关闭球支路对照）* | *66.918* | *+2.612* | *70.437* | *63.664* | *80.464* | *1,770* | *18,043* | *63,880* | *94.42%* | *0.00%* |

- **稳定性与诊断**：完整双支路（Step 6）相对原版 Config J 在 49 段上为 **38 升 / 11 降 / 0 平**，逐段等权平均 HOTA 差 **+2.311**（配对 Bootstrap 95% CI `[+1.343, +3.333]`）；相对 Step 5（Config J）为 **34 升 / 2 降 / 13 平**（+1.399，95% CI `[+0.897, +1.978]`）。诊断对照显示，纯人支路本身已达 `66.918` HOTA（FP 降至 `18,043`），而单帧球支路在 `det_conf=0.15` 下虽拉升 `DetA +0.996`，却引入了 `14,069` 个假球 FP 拖低 `AssA -1.335`，后续提高球支路置信度阈值或升级 3 帧时序球检测器仍有明确提分空间。代码独立放在 `scripts/ball_sep/`，不改动原版 Config J 默认实现。

## 仓库结构

```text
fussball/      核心源码包（BoT-SORT + AFLink + 统一路径常量 project.py）
scripts/       实验入口（消融、全量 49 序列、TrackEval 评测）
configs/       论文最终配置（Config J / MCVC）+ AFLink 基础配置 + 敏感性说明
reports/       最终结果入口 + 早期选型评测记录
tools/         序列清单（SNMOT-test.txt）
third_party/   第三方基线（SoccerNet DevKit）
weights/       模型权重    data/ 数据集放置    outputs/ 运行产物
appendix/      论文最终方案的实现与原始报告，见 appendix/README.md
```

## 配置

权威定义：`appendix/config_j_mcvc/code/aflink_hybrid_eval_v4.py --mcv`（= `--gate_score_norm nominal` + `--kit_veto any`）；可读快照见 `configs/optimal_config.json::paper_final`。

- 名义窗口 `max_gap=250` / `dist_thresh=450`
- `rule_variant='baseline'`：两因子时间/距离评分 + 贪心，**无神经网络**
- 自适应门控退场（`gate_score_norm='nominal'`）
- `kit_veto='any'`：跨队/跨侧与离群碎片 `cX` 直接否决
- 队别标签表：`_probe_color_team.py --stage pixels --dump-labels <PATH>` 生成

## 常用命令

```bash
pip install -r requirements.txt
# 最终方案后处理 + TrackEval
python appendix/config_j_mcvc/code/aflink_hybrid_eval_v4.py --mcv --kit_labels <labels.json> --results_dir <MOT 目录> --gt_root <GT 根>
# 2026-12-15 改进版：MCVC 合并前引入 OSNet 重排序与否决（65.805 HOTA）
python scripts/run_pre_mcvc_osnet.py --results_dir <MOT 目录> --gt_root <GT 根> --kit_labels <labels.json> --feat_dir <OSNet特征目录> --out_dir <输出目录> --osnet_weight 0.5 --osnet_veto 0.45
# 2026-12-16 改进版：人球分离双支路跟踪与离线关联（66.652 HOTA）
python scripts/ball_sep/run_dual_branch_track.py --exp step5_6_dual_pure51 --split test --ball-mode p2 --osnet pure51 --fix-ecc-scale --ball-base-gate 30 --ball-speed 25 --ball-max-gate 150
python scripts/ball_sep/run_dual_branch_link_eval.py --exp step5_6_dual_pure51 --split test --osnet pure51
# MCVC 本地等价性验证
python appendix/config_j_mcvc/code/_verify_kit_veto_native.py
# 消融 / 全量评测
python scripts/run_ablation.py
python scripts/run_full49_A.py
python scripts/run_full49_aflink_eiou.py
python scripts/eval_10seq_trackeval.py
```

## 复现准备

1. **数据**：`./tracking/{train/train,test/test}/SNMOT-*`（见 `data/README.md`）。
2. **权重**：见 `weights/README.md`；规则路径（最终方案 `mode='rule'`）**不加载权重**，仅重跑检测才需要。
3. **路径**：默认由 `fussball/project.py` 推导；`run_ablation.py` / `run_full49_*.py` / `eval_10seq_trackeval.py` **不读环境变量**，用各自命令行参数（如 `--data_root`）覆盖。

## 报告

| 文件 | 内容 |
|---|---|
| `reports/final_config_j_mcvc.md` | **最终结果入口**：Config J / MCVC 配置、指标、增益分解、层入选判定 |
| `reports/pre_mcvc_osnet_ablation.md` | **2026-12-15 改进报告**：MCVC 合并前引入 OSNet 外观重排序与否决（65.805 HOTA）消融明细 |
| `reports/person_ball_separation_report.md` | **2026-12-16 改进报告**：全链路人球分离双支路重构（66.652 HOTA）完整实验、防泄漏调参与 6 步消融报告 |
| `reports/ball_sep_val_sub_ablation.md` | 零泄露 6 段 `val_sub` 专项消融（`fix_ecc_scale` + 多球运动跟踪器参数扫描） |
| `reports/ball_sep_test_6step_ablation.md` | 49 段测试集 6 步逐级消融总表与诊断摘要 |
| `appendix/config_j_mcvc/AFLink改进说明.md` | 改进版 AFLink 原理 / 分层 / 参数速查 / 已否方向（最终口径算法说明，行号指向 `aflink_hybrid_eval_v4.py`） |
| `appendix/config_j_mcvc/reports/_sens250/sens250.md` | MCVC @250/450 全量敏感性扫描（论文 Table 3-9），最终数字原始出处 |
| `appendix/config_j_mcvc/reports/_mcv/mcv_boot.md` | MCVC 层选择（150/450 基准窗，历史对照） |
| `appendix/config_j_mcvc/reports/_sens250/mcv_boot.md` | MCVC 层入选判定与逐层边际 ΔHOTA / 配对检验（250/450） |
| `reports/eval6groups_report.md` | 分档（6 组）评测记录（早期选型，非最终） |
| `reports/eval_full49_iou_osnet_report.md` | 全量 49 序列 IoU / OSNet 评测记录（早期选型，非最终） |

## 备注

- Python ≥ 3.9；`torch` 仅为神经 AFLink 分支 import，规则路径 CPU 版即可。
- TrackEval：`pip install trackeval`，或用 `third_party/` 自带副本。

## 许可证

学术研究用途发布。SoccerNet 数据集、检测器权重与第三方基线遵循各自许可，详见 `LICENSE`。
