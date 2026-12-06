# Method v1.0 — ASCII Architecture (FROZEN)

**Status:** PAPER METHOD v1.0 · sealed  
**Scope:** Neural Evidence-Grounded Structured Visual Semantic Decoding  
**Constraint:** Test982 sealed for further O1 retuning

```
================================================================================
  Method v1.0  ·  Paper Formal Stack
================================================================================

  Story (locked):
    V2-ES  : fMRI → visual semantic representation
    LLaVA  : visual semantics → language understanding / description
    S1     : primary visual subject recognition  (50.2% → 58.7%)
    O1     : object-list reliability under COCO-80  (30.8% → 44.0%)


┌─ 0. Input ──────────────────────────────────────────────────────────────────┐
│  NSD Subject1  ·  fMRI β (+ paired COCO image for eval only)                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    v
┌─ I. Frozen Backbone ────────────────────────────────────────────────────────┐
│                         Frozen V2-ES@200                                     │
│              (Evidence-grounded visual semantic tokens Z)                    │
│                         Frozen Connector                                     │
│                         Frozen LLaVA                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          v                         v                         v
┌─ II. MCQ ─────────┐   ┌─ III. Caption ─────┐   ┌─ IV. Object LIST ──────────┐
│  original path    │   │  original CAPTION  │   │  Raw Object LIST           │
│  Test Acc 90.0%   │   │  prompt (C1/C2     │   │         │                  │
└───────────────────┘   │  rejected)         │   │         v                  │
                        │  CIDEr 43.5        │   │  COCO-80 Category Filter   │
                        └────────────────────┘   │         │                  │
                                                 │         v                  │
┌─ V. S1 Subject ──────┐                         │  Synonym Canonicalization │
│  Independent head    │                         │         │                  │
│  (does not replace   │                         │         v                  │
│   LLaVA MCQ/Capt.)   │                         │  Top-3 Selection (max_k=3)│
│  Test Acc 58.7%      │                         │  (preserve LIST order)    │
│  vs LLaVA 50.2%      │                         │         │                  │
└──────────────────────┘                         │         v                  │
                                                 │  Final Object List → F1   │
                                                 │         44.0%             │
                                                 └────────────────────────────┘
                                    │
                                    v
┌─ VI. Retrieval (original visual path) ──────────────────────────────────────┐
│  R@1 10.6%  ·  unchanged under O1 / S1                                       │
└─────────────────────────────────────────────────────────────────────────────┘


Object branch detail (O1 — Method v1.0 promoted):

             Frozen V2-ES@200
                     |
                     v
              Frozen LLaVA
                     |
                     v
             Raw Object LIST
                     |
                     v
          COCO-80 Category Filtering
                     |
                     v
           Synonym Canonicalization
                     |
                     v
              Top-3 Selection
                     |
                     v
             Final Object List
                     |
                     v
               Object F1
                44.0%

Paper wording lock:
  O1 = COCO-80–constrained object-list decoding (post-hoc, inference-only).
  Do NOT claim open-vocabulary recognition without category constraints.


Rolled back / not in Method v1.0:
  C1 Caption prompt · C2 length/decode · A1 Attribute · OCAA (CONDITIONAL GO, untrained)

Boundary:
  Test982 used for ONE-SHOT final eval of O1 and S1.
  No further parameter search on Test982.
```
