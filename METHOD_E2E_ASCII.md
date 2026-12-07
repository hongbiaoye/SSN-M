# SSN-M · End-to-End Method (CSA Stage A@2000 Test982 Blind — PASSED)

**Version:** Method v1.0 backbone + **CSA Stage A Caption LoRA@2000**  
**Test982 Caption:** CIDEr **0.609** (V2-ES baseline 0.435; Δ+0.174, 95% CI [+0.141, +0.207])  
**Not promoted:** CSA Stage B (SCST Gate FAIL)

```
================================================================================
  SSN-M  ·  Full End-to-End Pipeline  (evaluated stack)
================================================================================

  Method story (locked):
    V2-ES@200 : fMRI → visual semantic tokens Z          [FROZEN backbone]
    Connector : Z → LLaVA multimodal visual features     [FROZEN]
    LLaVA     : language understanding / generation      [FROZEN base]
    S1        : subject recognition head                 [FROZEN · Acc 58.7%]
    O1        : object-list COCO-80 refine (inference)   [PROMOTED · F1 44.0%]
    CSA-A     : Caption-only LoRA (CE+KL) @ Step2000     [Test982 PASS · CIDEr 60.9]
    CSA-B     : CE+KL+CIDEr SCST                         [REJECTED · Dev Gate FAIL]


┌─ 0. INPUT ──────────────────────────────────────────────────────────────────┐
│  NSD Subject1  ·  official Test982 (n=982)                                   │
│  fMRI β  (cache_s1_test/fmri.npy)                                            │
│  paired COCO image / multi-ref captions  →  EVAL ONLY (not used in forward)  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      v
┌─ I. FROZEN NEURAL–VISUAL BACKBONE ──────────────────────────────────────────┐
│                                                                              │
│     fMRI ──► V2-ES@200 (OpenAlign Encoder) ──► Z (visual semantic tokens)   │
│                        [FROZEN · ES_seed0/step200.pt]                        │
│                                      │                                       │
│                                      v                                       │
│                         Frozen Connector (scene_desc_wp2)                    │
│                                      │                                       │
│                                      v                                       │
│                         visual features for LLaVA                            │
│                                                                              │
│   Note: "BrainXS" = project family name; precise module = V2-ES@200          │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
          ┌───────────────┬───────────┼───────────┬───────────────┐
          v               v           v           v               v
┌─ II. RETRIEVAL ─┐ ┌─ III. MCQ ─┐ ┌─ IV. S1 ──┐ ┌─ V. OBJECT ──────┐ ┌─ VI. CAPTION ─────────────┐
│ Encoder-only    │ │ LLaVA path │ │ Indep.    │ │ LIST path        │ │ Caption path             │
│ cosine vs       │ │ 3-way      │ │ Subject   │ │                  │ │                          │
│ image gallery   │ │ length-norm│ │ Head on Z │ │ Frozen LLaVA     │ │ Frozen LLaVA             │
│                 │ │            │ │           │ │ + LIST prompt    │ │ + CAPTION prompt         │
│ Adapter: N/A    │ │ Adapter:   │ │ Adapter:  │ │                  │ │ + CSA Stage A LoRA       │
│ (no LLaVA)      │ │ DISABLED   │ │ N/A       │ │ Adapter:DISABLED │ │   ENABLED (q/v r=16 α=32)│
│                 │ │            │ │           │ │        │         │ │        │                 │
│ R@1 = 10.6%     │ │ Acc=90.0%  │ │ Acc=58.7% │ │        v         │ │        v                 │
└─────────────────┘ └────────────┘ └───────────┘ │  Raw Object LIST │ │  Greedy decode           │
                                                 │        │         │ │  max_new=32              │
                                                 │        v         │ │        │                 │
                                                 │  O1 post-hoc:    │ │        v                 │
                                                 │  · COCO-80 filter│ │  Predicted Caption       │
                                                 │  · synonym canon │ │        │                 │
                                                 │  · max_k=3       │ │        v                 │
                                                 │        │         │ │  vs COCO multi-refs      │
                                                 │        v         │ │  (fmri_cococap.json)     │
                                                 │  Object Macro-F1 │ │                          │
                                                 │     44.0%        │ │  Test982 CIDEr = 0.609   │
                                                 └──────────────────┘ │  (was 0.435 without CSA) │
                                                                      └──────────────────────────┘


┌─ VII. CSA Stage A  (what was trained; backbone untouched) ──────────────────┐
│                                                                              │
│  Trainable ONLY: Caption LoRA on LLaVA q_proj + v_proj                       │
│                  rank=16 · alpha=32 · params=8,388,608                        │
│                                                                              │
│  Frozen: V2-ES@200 · Connector · LLaVA base · S1 · O1                        │
│                                                                              │
│  Loss_A = L_CE  +  λ_KL · L_KL                                               │
│    CE  : random 1 of ~5 COCO refs / image                                    │
│    KL  : teacher = frozen base LLaVA ‖ student = LoRA (caption tokens)       │
│                                                                              │
│  Split: TrainCore 7702 · Dev856 (select) · Val300 (aux) · Test982 SEALED     │
│  Best: Step 2000  ·  Dev CIDEr 0.882  ·  Val CIDEr 0.907                     │
│                                                                              │
│  Stage B (CE+KL+multi-ref CIDEr SCST): tried from A@2000 → Dev Gate FAIL     │
│  → NOT in this release                                                       │
└─────────────────────────────────────────────────────────────────────────────┘


┌─ VIII. OFFICIAL Test982 ONE-SHOT (Caption Blind) ───────────────────────────┐
│  Init: adapter_step2000  SHA256 b5992359…2d010535                            │
│  Same fMRI / NSD order / CAPTION_PROMPT / greedy as V2-ES FULL_REPORT        │
│                                                                              │
│  Caption metrics (n=982):                                                    │
│    CIDEr   0.435 → 0.609   (+0.174)                                          │
│    BLEU-1  0.564 → 0.624                                                     │
│    BLEU-4  0.147 → 0.200                                                     │
│    METEOR  0.168 → 0.200                                                     │
│    SPICE   0.086 → 0.120                                                     │
│                                                                              │
│  Paired Bootstrap ΔCIDEr: mean +0.174 · 95% CI [+0.141, +0.207] · P(Δ>0)=1  │
│  Gates: CIDEr≥0.455 PASS · CI lower>0 PASS                                   │
│                                                                              │
│  Non-caption branches: NOT re-run (cite Method v1.0 sealed):                 │
│    MCQ 90.0% · O1 44.0% · S1 58.7% · R@1 10.6%                               │
└─────────────────────────────────────────────────────────────────────────────┘


Data / eval flow (Caption only):

  fmri[i] → V2-ES@200 → Connector → feat
       → LLaVA(+CSA LoRA ON) + "Describe the scene in one short sentence."
       → greedy tokens → caption
       → pycocoevalcap (PTB + CIDEr/BLEU/METEOR/ROUGE/SPICE)
       → vs BrainHub fmri_cococap.json multi-refs


Isolation rule (hard):
  Caption path  → enable_caption_adapter()
  MCQ / LIST    → disable_caption_adapter()
  S1 / R@1      → no LLaVA adapter involved


NOT in this evaluated release:
  CSA Stage B SCST · Caption C1/C2 · A1 Attribute · OCAA
```
