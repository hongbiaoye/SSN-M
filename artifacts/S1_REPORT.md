# V2-ES-S1 · Open Subject Decoding Branch（正式晋升 / 冻结）

> **定位：已验证有效的独立 Subject 解码模块。**  
> **不是**宣布整个 V2-ES 全能力提升。  
> **状态：FROZEN** — 不再根据 test982 调参或追加训练。

## 成绩

| 集合 | V2-ES LLaVA | V2-ES-S1 Head | Δ |
|---|---:|---:|---:|
| Val300 | 59.0% | **75.3%** | +16.3pp |
| **Test982** | **50.2%** | **58.7%** | **+8.5pp** |
| Test Top-5 | — | **79.9%** | — |

Test982 频率分层（S1）：high **87%** / mid **52%** / low **22%**  
（V2-ES 诊断基线约 high 85% / mid 42% / low 8%）

## 配对显著性（test982，n=982）

- 点估计 Δ = **+8.55pp**
- 配对 Bootstrap 95% CI：**[+5.80pp, +11.30pp]**（B=10000, seed=0）
- \(P(\Delta\le 0)\approx 0\)（bootstrap）
- McNemar exact two-sided **p ≈ 1.1×10⁻⁹**
- 列联：V2错→S1对 **138**；V2对→S1错 **54**；双对 438；双错 352

→ 提升不仅是点估计，配对检验支持显著优于原 LLaVA 开放主体路径。

## 分支采用表（当前正式配置）

| 任务 | 采用版本 |
|---|---|
| MCQ | V2-ES@200 |
| Caption | V2-ES@200 |
| Object List | V2-ES@200 |
| Retrieval | V2-ES@200 |
| Image gen | V2-ES@200 |
| **Open Subject** | **V2-ES-S1**（本分支） |

## 金标定义（必须写进论文）

**最大面积 COCO 标注类别**；匹配为小写子串包含协议。  
可复现，但 ≠ 任意人类语义上的“主要视觉主体”。不得夸大成通用开放词汇理解。

## 冻结清单

- Checkpoint：`best.pt`（step 1800）
- SHA256：`a8a09117c27073af23ecb1129c94acb3b1c9ccd5de0026fe78a13cd49b76c77b`
- 勿再追 60% 口头目标调参；Val/Test 落差（+16.3 vs +8.5）如实保留。

## 与 C1 的区别

| | C1 Connector-LoRA | **S1 Subject Head** |
|---|---|---|
| 核心指标 | list F1 未升 → 回滚 | Subject Acc Val+Test 均升 → **晋升** |
| 作用范围 | 共享映射 | **仅 Open Subject** |
| 副作用 | Recall↑ Precision↓ | MCQ/Caption/List **不动** |

## 下一步（本轮结束）

停止 S1 优化。后续单模块方向：**Attribute → Relation → Neural Semantic Evidence**，保持独立分支、一次只改一块。
