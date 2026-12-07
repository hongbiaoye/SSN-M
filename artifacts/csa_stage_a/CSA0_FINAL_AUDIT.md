# CSA-0 Final Audit（补三项）

## 1. Train–Test 图像泄漏

| 交集 | COCO ID | NSD ID |
|------|--------:|-------:|
| Train ∩ Val | **0** | **0** |
| **Train ∩ Test** | **0** | **0** |
| Val ∩ Test | **0** | **0** |

n: Train 8558 · Val 300 · Test 982。**无泄漏。**

## 2. Dev 分层依据（消歧）

- **分层变量:** `subject_target`  
- **定义:** 图像上 **面积最大的 COCO 类别**（语义主体类别）  
- **不是** NSD 被试编号（全程固定 Subject1）  
- 草案: seed=0, frac=0.1 → Dev **856** / Train_core **7702**

## 3. Caption Target 规则（锁定草案）

| 阶段 | 监督 |
|------|------|
| Stage A CE | **每个 step 从该图全部 COCO refs（≈5）均匀随机抽 1 条** Teacher Forcing；refs 空则回退 bank `caption_target` |
| Stage B CIDEr | **始终**用该图全部 multi-ref 算 reward（Test 协议同构） |
| 评测 | Val/Dev: COCO multi-ref；Test: BrainHub≡COCO |

不再固定 7290 overlap / 1268 short 的单条终身绑定。

## 4. Val vs Test 分布补充

| 统计 | Val300 | Test982 |
|------|-------:|--------:|
| Ref 句长 mean±std | 10.42±2.31 | 10.36±2.24 |
| person 主体占比 | 25.3% | 27.2% |
| 主体类别数 | 53 | 61 |
| 稀有类(≤2张)质量占比 | 8.7% | 1.8% |
| Top 非 person | dining table, truck, bird… | giraffe, dining table, zebra… |

Ref 长度几乎相同；Test 动物类更突出。CIDEr 落差仍宜视为 **内容分布** 为主，而非 ref 口径；正式结论保留“同口径 + 分布差异”，不做单一归因夸大。

## 5. 结论

CSA-0 Final：**通过**（含 Train–Test 泄漏）。可进入 CSA-1；**训练未批准**。
