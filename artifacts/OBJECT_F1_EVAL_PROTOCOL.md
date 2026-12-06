# Object List F1 评价协议（O1 Test 前锁定）

**锁定目的:** 消除 Macro/Micro / 「由平均 P、R 回推 F1」混用。

## 1. 主指标（与 V2-ES FULL_REPORT / metrics.json 对齐）

对每张图 \(i\)：

\[
P_i=\frac{|Pred_i\cap Gold_i|}{|Pred_i|},\quad
R_i=\frac{|Pred_i\cap Gold_i|}{|Gold_i|},\quad
F1_i=\frac{2P_i R_i}{P_i+R_i}
\]

（空集规则同 `f1_sets` / `list_f1`。）

**Image-macro（主报告）:**

\[
P^{macro}=\overline{P_i},\quad
R^{macro}=\overline{R_i},\quad
F1^{macro}=\overline{F1_i}
\]

对应字段：`list_macro_p` / `list_macro_r` / `list_macro_f1`。

**重要:** \(F1^{macro} \neq \dfrac{2 P^{macro} R^{macro}}{P^{macro}+R^{macro}}\)。  
后者记为 `f1_from_macro_PR`，仅诊断用，**不是**主指标。

这就是 Val 上 O1 出现「P=0.542, R=0.665 → 直观 F1≈0.597，但报告 F1=0.558」的原因：**0.558 = 逐图 F1 的平均**，0.597 = 先平均 P/R 再调和。

## 2. Micro（必报副指标）

汇总全局 TP/FP/FN：

\[
P^{micro}=\frac{TP}{TP+FP},\quad
R^{micro}=\frac{TP}{TP+FN},\quad
F1^{micro}=\frac{2P^{micro}R^{micro}}{P^{micro}+R^{micro}}
\]

> 注：`v2_es_full_eval.metrics.json` 里历史 `list_micro_f1` 使用了 `2*TP/(n_pred+n_gold)`（Dice 计数式），与标准 micro-F1 略有不同。O1 Test 报告将**同时**给出标准 micro-F1 与历史 Dice 式，避免断裂。

## 3. Gold / Pred

- **Gold:** `trusted_objects`（与 FULL_REPORT 同一缓存行；最多面积 Top-6 COCO 类）
- **Pred baseline:** `parse_object_list(predicted_objects)`
- **Pred O1:** `apply_o1(parse_object_list(...), coco_only=True, max_k=3)`

## 4. Test982 盲评规则

- 使用已冻结 `language_predictions.jsonl`（982）做**离线**配对比较；不再重新扫描阈值。
- Caption / MCQ / Retrieval **不重算为“优化结果”**——沿用同一文件中的原预测（证明未改这些分支）。
- S1 Subject Acc 58.7% 属于 **S1 Head** 指标，本轮不改 S1；LLaVA subject 字段另报但不替代 S1。
