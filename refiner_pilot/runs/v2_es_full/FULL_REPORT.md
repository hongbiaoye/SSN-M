# V2-ES@200 Full Test982 Report

> 现有V2-ES@200检查点的单版本、单训练seed全量测试  
> **不是**全量训练完成，**不是**多seed确认。

## Language

| 语言 | MCQ | 主体Acc | 列表P/R/F1 | B1–B4 | METEOR | ROUGE-L | CIDEr | SPICE |
|---|---:|---:|---|---|---:|---:|---:|---:|
| 正确脑输入 | 0.9002 | 0.5020 | 0.239/0.540/0.308 | 0.5637/0.3654/0.2318/0.1471 | 0.1683 | 0.4127 | 0.4353 | 0.0860 |
| 打乱脑输入 | 0.5112 | 0.1477 | 0.097/0.181/0.115 | 0.4138/0.1836/0.0798/0.0383 | 0.0956 | 0.2962 | 0.0508 | 0.0159 |

## Retrieval / Image

| 检索／图像 | R@1/5/10 | 图像对象P/R/F1 | CLIP相似度 | 正确对象传递率 |
|---|---|---|---:|---:|
| V2-ES | 0.1059/0.2627/0.3676 | 0.4459/0.3465/0.3556 | 0.6746 | 0.4765 (denom_mean=1.5143) |

## Notes
- n_test=982; MCQ/subject/list/caption valid n=982; MCQ excluded=0.
- Retrieval: official flat cosine vs locked `cache_s1_test/target.npy` gallery (n=982).
- Generation: SD-Turbo, 1 image/sample, scene caption only, seed=0, steps=4, 512×512.
- SPICE: CoreNLP 3.6.0 via Maven mirror + Temurin JDK8; computed post-hoc on cached captions.
