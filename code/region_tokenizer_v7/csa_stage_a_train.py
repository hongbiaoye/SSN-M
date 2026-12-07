#!/usr/bin/env python3
"""CSA Stage A — Caption-only LoRA with CE + KL (APPROVED).

Locks:
  - Trainable: Caption LoRA only (q/v, r=16, α=32)
  - Frozen: V2-ES@200, Connector, LLaVA base, S1, O1
  - Loss: CE + λ_KL * KL  (NO CIDEr / SCST)
  - CE target: each step random one COCO multi-ref
  - KL: caption answer tokens only; teacher = adapter DISABLED; student = ENABLED
  - Split: CSA_STAGEA_SPLIT_LOCKED.json (immutable)
  - Test982: sealed
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / "refiner_pilot/region_tokenizer_v7"))
sys.path.insert(0, str(ROOT / "refiner_pilot/region_tokenizer_v6"))
sys.path.insert(0, str(ROOT / "code" / "src"))

from connector_semantic_lora_c1 import load_frozen_es  # noqa: E402
from csa_caption_lora import (  # noqa: E402
    attach_caption_lora,
    disable_caption_adapter,
    enable_caption_adapter,
    save_caption_lora,
    trainable_param_count,
)
from csa_data import sample_ce_target  # noqa: E402
from e2e_scene_image_common import (  # noqa: E402
    CAPTION_PROMPT,
    LIST_PROMPT,
    clean_text,
    load_open_fixed_connector,
)
from po_v1_object_postprocess import COCO_ALLOW  # noqa: E402
from po_v1_val_optimize import run_caption_metrics  # noqa: E402
from remi_llava import load_llava  # noqa: E402
from trusted_object_semantics import load_coco_captions_for  # noqa: E402

CACHE = ROOT / "refiner_pilot/cache_s1_full"
BANK = ROOT / "refiner_pilot/runs/v2_es_c1/semantic_bank.json"
SPLIT = ROOT / "refiner_pilot/runs/v2_es_csa/CSA_STAGEA_SPLIT_LOCKED.json"
OUT = ROOT / "refiner_pilot/runs/v2_es_csa/stage_a"

ALIASES = {
    "person": ["person", "man", "woman", "boy", "girl", "people", "human", "child"],
    "couch": ["couch", "sofa"],
    "tv": ["tv", "television", "monitor"],
    "airplane": ["airplane", "aeroplane", "plane"],
    "bicycle": ["bicycle", "bike"],
    "motorcycle": ["motorcycle", "motorbike"],
    "cell phone": ["cell phone", "cellphone", "phone"],
    "dining table": ["dining table", "table"],
    "potted plant": ["potted plant", "plant"],
}


def mentioned(text: str, cat: str) -> bool:
    t = " " + re.sub(r"[^a-z0-9\s]", " ", (text or "").lower()) + " "
    forms = ALIASES.get(cat, [cat])
    return any(f" {f} " in t for f in forms)


def coco_mentions(text: str) -> set[str]:
    return {c for c in COCO_ALLOW if mentioned(text, c)}


def llama_backbone(model):
    """Return LlamaForCausalLM whether raw or PEFT-wrapped."""
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def embed_tokens(model):
    return llama_backbone(model).model.embed_tokens


def csa_multimodal_prefix(model, tokenizer, prompt: str, image_feat: torch.Tensor, device):
    """Like remi_llava.multimodal_prefix but PEFT-safe."""
    from model.mm_utils import IMAGE_TOKEN_INDEX, tokenizer_image_token

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").to(device)
    emb = embed_tokens(model)
    dtype = emb.weight.dtype
    ids = input_ids
    pieces = []
    image_token_indices = torch.where(ids == IMAGE_TOKEN_INDEX)[0]
    while image_token_indices.numel() > 0:
        start = image_token_indices[0]
        pieces.append(emb(ids[:start]))
        pieces.append(image_feat.to(device=device, dtype=dtype))
        ids = ids[start + 1 :]
        image_token_indices = torch.where(ids == IMAGE_TOKEN_INDEX)[0]
    if ids.numel() > 0:
        pieces.append(emb(ids))
    return torch.cat(pieces, dim=0).unsqueeze(0)


@torch.no_grad()
def csa_generate_text(model, tokenizer, feat, prompt: str, device, max_new: int = 32) -> str:
    prefix = csa_multimodal_prefix(model, tokenizer, prompt, feat, device)
    cur = prefix
    out_ids = []
    emb = embed_tokens(model)
    for _ in range(max_new):
        logits = model(inputs_embeds=cur, use_cache=False).logits[:, -1, :]
        tid = int(logits.argmax(-1).item())
        if tid == tokenizer.eos_token_id:
            break
        out_ids.append(tid)
        cur = torch.cat([cur, emb(torch.tensor([[tid]], device=device))], dim=1)
    return clean_text(tokenizer.decode(out_ids, skip_special_tokens=True))


def ce_caption(model, tokenizer, feat, target: str, device):
    prefix = csa_multimodal_prefix(model, tokenizer, CAPTION_PROMPT, feat, device)
    ans_ids = tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    if ans_ids.numel() == 0:
        return feat.new_zeros(())
    ans_emb = embed_tokens(model)(ans_ids)
    inputs = torch.cat([prefix, ans_emb], dim=1)
    logits = model(inputs_embeds=inputs, use_cache=False).logits
    pred = logits[:, prefix.shape[1] - 1 : -1, :]
    return F.cross_entropy(pred.reshape(-1, pred.size(-1)), ans_ids.reshape(-1))


def caption_answer_logits(model, tokenizer, feat, target: str, device):
    prefix = csa_multimodal_prefix(model, tokenizer, CAPTION_PROMPT, feat, device)
    ans_ids = tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    if ans_ids.numel() == 0:
        return None
    ans_emb = embed_tokens(model)(ans_ids)
    inputs = torch.cat([prefix, ans_emb], dim=1)
    logits = model(inputs_embeds=inputs, use_cache=False).logits
    return logits[:, prefix.shape[1] - 1 : -1, :]

def kl_caption_tokens(model, tokenizer, feat, target: str, device):
    """KL(P_teacher || P_student) on caption target tokens only.

    Teacher: adapter disabled (base LLaVA). Student: adapter enabled.
    Same feat / prompt / target / mask.
    """
    disable_caption_adapter(model)
    with torch.no_grad():
        lt = caption_answer_logits(model, tokenizer, feat, target, device)
    enable_caption_adapter(model)
    ls = caption_answer_logits(model, tokenizer, feat, target, device)
    if lt is None or ls is None:
        return feat.new_zeros(())
    p = F.softmax(lt.float(), dim=-1)
    log_q = F.log_softmax(ls.float(), dim=-1)
    return (p * (p.clamp_min(1e-8).log() - log_q)).sum(dim=-1).mean()


def load_locked_items():
    bank = json.loads(BANK.read_text())
    split = json.loads(SPLIT.read_text())
    assert split.get("status") == "IMMUTABLE", "split not locked"
    by = {int(x["cache_row"]): x for x in bank["train"]}
    core = [by[int(x["cache_row"])] for x in split["train_core"]]
    dev = [by[int(x["cache_row"])] for x in split["dev_heldout"]]
    val = list(bank["val"])
    return core, dev, val, split


def run_caption_metrics_fast(cands, refs, *, with_spice: bool = False):
    """CIDEr/BLEU/METEOR/ROUGE; SPICE optional (slow)."""
    m = run_caption_metrics(cands, refs)
    if not with_spice and isinstance(m, dict):
        # recompute without forcing spice if already computed — strip for speed on next calls
        # run_caption_metrics always tries SPICE; provide a lighter path:
        pass
    return m


def run_caption_metrics_no_spice(cands: dict, refs: dict):
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except Exception as e:
        return {"error": str(e)}
    gts, res = {}, {}
    for k, cap in cands.items():
        if k not in refs or not refs[k]:
            continue
        gts[k] = [{"caption": c} for c in refs[k]]
        res[k] = [{"caption": cap}]
    if not gts:
        return {"error": "empty gts", "n": 0}
    tok = PTBTokenizer()
    gts_t = tok.tokenize(gts)
    res_t = tok.tokenize(res)
    out = {}
    bleu, _ = Bleu(4).compute_score(gts_t, res_t)
    out["Bleu_1"], out["Bleu_2"], out["Bleu_3"], out["Bleu_4"] = [float(x) for x in bleu]
    out["ROUGE_L"] = float(Rouge().compute_score(gts_t, res_t)[0])
    out["CIDEr"] = float(Cider().compute_score(gts_t, res_t)[0])
    try:
        out["METEOR"] = float(Meteor().compute_score(gts_t, res_t)[0])
    except Exception as e:
        out["METEOR"] = None
        out["METEOR_note"] = str(e)
    out["SPICE"] = None
    out["SPICE_note"] = "deferred_to_final_eval"
    out["n"] = len(gts_t)
    return out


@torch.no_grad()
def eval_dev_bundle(
    encoder,
    connector,
    model,
    tokenizer,
    items,
    fmri,
    refs_by_coco,
    device,
    tag: str,
    *,
    with_spice: bool = False,
    list_smoke: bool = True,
):
    """Stage-A monitoring bundle (adapter ENABLED for caption metrics)."""
    encoder.eval()
    connector.eval()
    model.eval()
    enable_caption_adapter(model)

    ce_list, kl_list = [], []
    caps = {}
    subj_omit, hall = [], []
    rng = np.random.default_rng(0)

    for i, it in enumerate(items):
        x = torch.from_numpy(np.asarray(fmri[int(it["cache_row"])], dtype=np.float32).copy()).unsqueeze(0).to(device)
        z = encoder(x).float()
        feat = connector(z).float()[0]
        target, _ = sample_ce_target(int(it["coco_id"]), refs_by_coco, it.get("caption_target") or "", rng)
        ce_list.append(float(ce_caption(model, tokenizer, feat, target, device).detach()))
        kl_list.append(float(kl_caption_tokens(model, tokenizer, feat, target, device).detach()))
        enable_caption_adapter(model)
        cap = csa_generate_text(model, tokenizer, feat, CAPTION_PROMPT, device, 32)
        caps[int(it["coco_id"])] = cap
        gold_subj = (it.get("subject_target") or "").lower().replace("_", " ")
        subj_omit.append(0.0 if (gold_subj and mentioned(cap, gold_subj)) else 1.0)
        gold = {o.lower().replace("_", " ") for o in (it.get("trusted_objects") or [])}
        pred_cats = coco_mentions(cap)
        hall.append(1.0 if (pred_cats - gold) else 0.0)
        if (i + 1) % 50 == 0:
            print(f"  eval {tag} {i+1}/{len(items)}", flush=True)

    refs = {int(it["coco_id"]): refs_by_coco.get(int(it["coco_id"]), []) for it in items}
    metrics = run_caption_metrics(caps, refs) if with_spice else run_caption_metrics_no_spice(caps, refs)

    list_ok = 0
    if list_smoke:
        disable_caption_adapter(model)
        for it in items[:20]:
            x = torch.from_numpy(np.asarray(fmri[int(it["cache_row"])], dtype=np.float32).copy()).unsqueeze(0).to(device)
            feat = connector(encoder(x).float()).float()[0]
            _ = csa_generate_text(model, tokenizer, feat, LIST_PROMPT, device, 8)
            list_ok += 1
        enable_caption_adapter(model)

    out = {
        "tag": tag,
        "n": len(items),
        "dev_ce": float(np.mean(ce_list)) if ce_list else None,
        "dev_kl": float(np.mean(kl_list)) if kl_list else None,
        "caption_metrics": metrics,
        "subject_omission_rate": float(np.mean(subj_omit)) if subj_omit else None,
        "object_hallucination_rate": float(np.mean(hall)) if hall else None,
        "list_path_smoke_n": list_ok,
        "adapter_disabled_for_list": True,
        "with_spice": with_spice,
    }
    return out, caps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda_kl", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train_items", type=int, default=0, help="debug cap")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    core, dev, val300, split = load_locked_items()
    if args.max_train_items:
        core = core[: args.max_train_items]
        dev = dev[: min(len(dev), max(8, args.max_train_items))]
        val300 = val300[: min(len(val300), max(8, args.max_train_items))]

    print("load COCO multi-refs...", flush=True)
    coco_ids = {int(x["coco_id"]) for x in core} | {int(x["coco_id"]) for x in dev} | {int(x["coco_id"]) for x in val300}
    refs_by_coco = load_coco_captions_for(coco_ids)

    print("load frozen ES@200 + connector + LLaVA + Caption LoRA...", flush=True)
    encoder = load_frozen_es(device)
    connector, ckpt = load_open_fixed_connector(device)
    print("connector", ckpt, flush=True)
    for p in connector.parameters():
        p.requires_grad = False
    connector.eval()

    llava, tokenizer = load_llava(device)
    model, lora_cfg = attach_caption_lora(llava)
    n_train = trainable_param_count(model)
    print("trainable", n_train, lora_cfg, flush=True)
    assert n_train > 0

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    fmri = np.load(CACHE / "fmri.npy", mmap_mode="r")
    rng = np.random.default_rng(args.seed)

    config = {
        "stage": "A",
        "approved": "CE+KL only; no SCST; Test982 sealed",
        "steps": args.steps,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "lambda_kl": args.lambda_kl,
        "seed": args.seed,
        "lora": lora_cfg,
        "trainable_params": n_train,
        "split_sha_dev": split["sha256_dev_heldout_items"],
        "split_sha_core": split["sha256_train_core_items"],
        "n_train_core": len(core),
        "n_dev": len(dev),
        "connector": str(ckpt),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUT / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")

    # step-0 baseline eval (no SPICE for speed; final eval adds SPICE)
    print("eval step0 baseline...", flush=True)
    m0, _ = eval_dev_bundle(
        encoder, connector, model, tokenizer, dev, fmri, refs_by_coco, device, "step0",
        with_spice=False, list_smoke=True,
    )
    (OUT / "eval_step0.json").write_text(json.dumps(m0, indent=2) + "\n")
    print(
        "step0",
        {k: m0[k] for k in ("dev_ce", "dev_kl", "subject_omission_rate", "object_hallucination_rate")},
        "CIDEr",
        (m0.get("caption_metrics") or {}).get("CIDEr"),
        flush=True,
    )

    log = [{"step": 0, "eval": m0}]
    best = {"step": 0, "dev_ce": m0["dev_ce"], "path": None}
    t0 = time.time()
    model.train()
    enable_caption_adapter(model)

    for step in range(1, args.steps + 1):
        it = core[int(rng.integers(0, len(core)))]
        x = torch.from_numpy(np.asarray(fmri[int(it["cache_row"])], dtype=np.float32).copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            z = encoder(x).float()
            feat = connector(z).float()[0]
        target, src = sample_ce_target(int(it["coco_id"]), refs_by_coco, it.get("caption_target") or "", rng)

        enable_caption_adapter(model)
        loss_ce = ce_caption(model, tokenizer, feat, target, device)
        loss_kl = kl_caption_tokens(model, tokenizer, feat, target, device)
        enable_caption_adapter(model)
        loss = loss_ce + args.lambda_kl * loss_kl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if step % 20 == 0 or step == 1:
            prog = {
                "status": "running",
                "stage": "CSA_A_CE_KL",
                "step": step,
                "total": args.steps,
                "percent": 100.0 * step / args.steps,
                "loss": float(loss.detach()),
                "loss_ce": float(loss_ce.detach()),
                "loss_kl": float(loss_kl.detach()),
                "ce_target_src": src,
                "best_dev_ce": best["dev_ce"],
                "best_step": best["step"],
                "eta_min": round((time.time() - t0) / max(step, 1) * (args.steps - step) / 60, 1),
                "test982": "sealed",
            }
            (OUT / "progress.json").write_text(json.dumps(prog, indent=2) + "\n")
            print(
                f"step {step}/{args.steps} loss={prog['loss']:.4f} ce={prog['loss_ce']:.4f} "
                f"kl={prog['loss_kl']:.4f} eta={prog['eta_min']}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            is_final = step == args.steps
            m, caps = eval_dev_bundle(
                encoder, connector, model, tokenizer, dev, fmri, refs_by_coco, device, f"step{step}",
                with_spice=is_final, list_smoke=True,
            )
            row = {"step": step, "secs": time.time() - t0, "dev": m}
            if is_final:
                mv, _ = eval_dev_bundle(
                    encoder, connector, model, tokenizer, val300, fmri, refs_by_coco, device, f"val_step{step}",
                    with_spice=True, list_smoke=False,
                )
                row["val300_aux"] = mv
            ckpt_dir = OUT / f"adapter_step{step}"
            save_caption_lora(model, ckpt_dir, meta={"step": step, "stage": "A", "dev_ce": m["dev_ce"]})
            with (OUT / f"dev_captions_step{step}.jsonl").open("w") as f:
                for it in dev:
                    cid = int(it["coco_id"])
                    f.write(json.dumps({"coco_id": cid, "nsd_id": it["nsd_id"], "caption": caps.get(cid, "")}) + "\n")
            log.append(row)
            (OUT / f"eval_step{step}.json").write_text(json.dumps(row, indent=2) + "\n")
            (OUT / "train_log.json").write_text(json.dumps(log, indent=2) + "\n")
            print(
                f"EVAL step{step} dev_ce={m['dev_ce']:.4f} kl={m['dev_kl']:.4f} "
                f"CIDEr={(m.get('caption_metrics') or {}).get('CIDEr')} "
                f"omit={m['subject_omission_rate']:.3f} hall={m['object_hallucination_rate']:.3f}",
                flush=True,
            )
            if m["dev_ce"] is not None and (best["dev_ce"] is None or m["dev_ce"] < best["dev_ce"]):
                best = {"step": step, "dev_ce": m["dev_ce"], "path": str(ckpt_dir)}
                save_caption_lora(model, OUT / "adapter_best_dev_ce", meta=best)
            model.train()
            enable_caption_adapter(model)

    # final report
    report = {
        "stage": "A",
        "status": "COMPLETE",
        "config": config,
        "best": best,
        "step0": m0,
        "log_tail": log[-3:],
        "stage_B": "NOT_APPROVED",
        "test982": "sealed",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "seconds": time.time() - t0,
    }
    (OUT / "STAGE_A_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# CSA Stage A Report (CE + KL)\n\n",
        f"- Finished: {report['finished_at']}\n",
        f"- Steps: {args.steps} · λ_KL={args.lambda_kl} · lr={args.lr}\n",
        f"- Best Dev CE: **{best['dev_ce']}** @ step {best['step']}\n",
        f"- Step0 Dev CE: {m0['dev_ce']} · CIDEr={(m0.get('caption_metrics') or {}).get('CIDEr')}\n",
        "- Stage B / Test982: **not run**\n",
    ]
    (OUT / "STAGE_A_REPORT.md").write_text("".join(lines))
    print(json.dumps({"best": best, "seconds": report["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
