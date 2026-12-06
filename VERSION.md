# Method v1.0 — Paper Formal Stack (RETAINED)

独立留存目录（与 `runs/` 实验输出隔离）。

## 正式晋升
- **O1** Object List Decoding → Method v1.0
- **S1** Subject Head → 冻结晋升
- Caption C1/C2、A1 不采用；OCAA 未纳入

## Test982 主结果
| 指标 | 成绩 |
|------|-----:|
| Object Macro-F1 (O1) | 44.0%（基线 30.8%，+13.1 pp） |
| Subject Acc (S1) | 58.7%（LLaVA 50.2%，+8.5 pp） |
| MCQ | 90.0% |
| Caption CIDEr | 43.5 |
| Retrieval R@1 | 10.6% |

## 包内索引
- `METHOD_V1_0_ASCII.md` — 架构
- `RESULTS_TABLE.md` — 指标表
- `MANIFEST.json` / `FROZEN_AT.json` / `SEAL.txt`
- `artifacts/` — O1/S1/FULL 报告副本
- `code_snapshot/po_v1_object_postprocess.py`
- `paper_method_v1_0_SEALED.tar.gz` — 封存归档

**禁止：** 再用 Test982 调节 O1。
