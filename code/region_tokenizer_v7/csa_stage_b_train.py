#!/usr/bin/env python3
"""CSA Stage B — CE + KL + Multi-ref CIDEr SCST (APPROVED).

Init from Stage A Step 2000 Caption LoRA. No Test982. No SCST on Dev (eval only).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
    disable_caption_adapter,
    enable_caption_adapter,
    load_caption_lora,
    save_caption_lora,
    trainable_param_count,
)
from csa_cider_reward import MultiRefCiderReward  # noqa: E402
from csa_data import sample_ce_target  # noqa: E402
from csa_stage_a_train import (  # noqa: E402
    ce_caption,
    csa_generate_text,
    csa_multimodal_prefix,
    embed_tokens,
    eval_dev_bundle,
    kl_caption_tokens,
    load_locked_items,
)
from e2e_scene_image_common import CAPTION_PROMPT, load_open_fixed_connector  # noqa: E402
from remi_llava import load_llava  # noqa: E402
from trusted_object_semantics import load_coco_captions_for  # noqa: E402

CACHE = ROOT / "refiner_pilot/cache_s1_full"
STAGE_A_ADAPTER = ROOT / "refiner_pilot/runs/v2_es_csa/stage_a/adapter_step2000"
OUT = ROOT / "refiner_pilot/runs/v2_es_csa/stage_b"


def sample_caption_with_logprobs(model, tokenizer, feat, device, max_new=32, temperature=1.0):
    """Sample caption; return (text, sum_logprob of sampled tokens)."""
    prefix = csa_multimodal_prefix(model, tokenizer, CAPTION_PROMPT, feat, device)
    cur = prefix
    out_ids = []
    logps = []
    emb = embed_tokens(model)
    for _ in range(max_new):
        logits = model(inputs_embeds=cur, use_cache=False).logits[:, -1, :]
        if temperature <= 0:
            tid = int(logits.argmax(-1).item())
            logp = F.log_softmax(logits.float(), dim=-1)[0, tid]
        else:
            probs = F.softmax(logits.float() / temperature, dim=-1)
            tid = int(torch.multinomial(probs, 1).item())
            logp = F.log_softmax(logits.float(), dim=-1)[0, tid]
        if tid == tokenizer.eos_token_id:
            break
        out_ids.append(tid)
        logps.append(logp)
        cur = torch.cat([cur, emb(torch.tensor([[tid]], device=device))], dim=1)
    text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    # re-clean like csa_generate_text
    from e2e_scene_image_common import clean_text

    text = clean_text(text)
    if not logps:
        return text, feat.new_zeros(())
    return text, torch.stack(logps).sum()


def greedy_caption(model, tokenizer, feat, device, max_new=32) -> str:
    return csa_generate_text(model, tokenizer, feat, CAPTION_PROMPT, device, max_new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lambda_kl", type=float, default=0.1)
    ap.add_argument("--lambda_scst", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_adapter", type=str, default=str(STAGE_A_ADAPTER))
    ap.add_argument("--max_train_items", type=int, default=0)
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

    print("load COCO multi-refs + CIDEr reward DF...", flush=True)
    coco_ids = {int(x["coco_id"]) for x in core} | {int(x["coco_id"]) for x in dev} | {
        int(x["coco_id"]) for x in val300
    }
    refs_by_coco = load_coco_captions_for(coco_ids)
    # DF from train-core refs only (not Dev — Dev must not enter reward/grads)
    train_refs = {int(x["coco_id"]): refs_by_coco[int(x["coco_id"])] for x in core if int(x["coco_id"]) in refs_by_coco}
    rewarder = MultiRefCiderReward(train_refs)
    print("reward DF images", len(train_refs), flush=True)

    print("load frozen stack + Stage A adapter...", flush=True)
    encoder = load_frozen_es(device)
    connector, ckpt = load_open_fixed_connector(device)
    for p in connector.parameters():
        p.requires_grad = False
    connector.eval()
    llava, tokenizer = load_llava(device)
    init_path = Path(args.init_adapter)
    assert init_path.exists(), f"missing init adapter {init_path}"
    model = load_caption_lora(llava, init_path)
    enable_caption_adapter(model)
    n_train = trainable_param_count(model)
    print("trainable", n_train, "init", init_path, flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    fmri = np.load(CACHE / "fmri.npy", mmap_mode="r")
    rng = np.random.default_rng(args.seed)

    config = {
        "stage": "B",
        "approved": "CE+KL+MultiRef CIDEr SCST; init StageA@2000; Test982 sealed",
        "init_adapter": str(init_path),
        "steps": args.steps,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "lambda_kl": args.lambda_kl,
        "lambda_scst": args.lambda_scst,
        "temperature": args.temperature,
        "seed": args.seed,
        "trainable_params": n_train,
        "split_sha_dev": split["sha256_dev_heldout_items"],
        "n_train_core": len(core),
        "n_dev": len(dev),
        "connector": str(ckpt),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gates": {
            "dev_cider_gt_stageA": 0.882120511789929,
            "bootstrap_ci_lower_gt_0": True,
            "no_worsen_omit_hall": True,
        },
    }
    (OUT / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")

    print("eval B-step0 (=StageA@2000) on Dev...", flush=True)
    m0, _ = eval_dev_bundle(
        encoder, connector, model, tokenizer, dev, fmri, refs_by_coco, device, "B_step0",
        with_spice=False, list_smoke=True,
    )
    (OUT / "eval_step0.json").write_text(json.dumps(m0, indent=2) + "\n")
    print(
        "B_step0",
        "CE", m0["dev_ce"], "KL", m0["dev_kl"],
        "CIDEr", (m0.get("caption_metrics") or {}).get("CIDEr"),
        "omit", m0["subject_omission_rate"], "hall", m0["object_hallucination_rate"],
        flush=True,
    )

    log = [{"step": 0, "eval": m0}]
    best = {
        "step": 0,
        "dev_cider": (m0.get("caption_metrics") or {}).get("CIDEr"),
        "dev_ce": m0["dev_ce"],
        "path": None,
    }
    t0 = time.time()
    model.train()
    enable_caption_adapter(model)

    for step in range(1, args.steps + 1):
        it = core[int(rng.integers(0, len(core)))]
        cid = int(it["coco_id"])
        x = torch.from_numpy(np.asarray(fmri[int(it["cache_row"])], dtype=np.float32).copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = connector(encoder(x).float()).float()[0]

        target, src = sample_ce_target(cid, refs_by_coco, it.get("caption_target") or "", rng)

        enable_caption_adapter(model)
        loss_ce = ce_caption(model, tokenizer, feat, target, device)
        loss_kl = kl_caption_tokens(model, tokenizer, feat, target, device)
        enable_caption_adapter(model)

        # SCST (train images only)
        y_s, sum_logp = sample_caption_with_logprobs(
            model, tokenizer, feat, device, max_new=32, temperature=args.temperature
        )
        with torch.no_grad():
            y_g = greedy_caption(model, tokenizer, feat, device, max_new=32)
            # multi-ref CIDEr; refs for this coco_id (may use train_refs DF)
            r_s = rewarder.score(cid, y_s)
            r_g = rewarder.score(cid, y_g)
            adv = float(r_s - r_g)
        loss_scst = -(feat.new_tensor(adv)) * sum_logp

        loss = loss_ce + args.lambda_scst * loss_scst + args.lambda_kl * loss_kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if step % 20 == 0 or step == 1:
            prog = {
                "status": "running",
                "stage": "CSA_B_CE_KL_SCST",
                "step": step,
                "total": args.steps,
                "percent": 100.0 * step / args.steps,
                "loss": float(loss.detach()),
                "loss_ce": float(loss_ce.detach()),
                "loss_kl": float(loss_kl.detach()),
                "loss_scst": float(loss_scst.detach()),
                "adv": adv,
                "r_s": r_s,
                "r_g": r_g,
                "ce_target_src": src,
                "best_dev_cider": best["dev_cider"],
                "best_step": best["step"],
                "eta_min": round((time.time() - t0) / max(step, 1) * (args.steps - step) / 60, 1),
                "test982": "sealed",
            }
            (OUT / "progress.json").write_text(json.dumps(prog, indent=2) + "\n")
            print(
                f"step {step}/{args.steps} loss={prog['loss']:.4f} ce={prog['loss_ce']:.4f} "
                f"kl={prog['loss_kl']:.4f} scst={prog['loss_scst']:.4f} adv={adv:.3f} eta={prog['eta_min']}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            is_final = step == args.steps
            m, caps = eval_dev_bundle(
                encoder, connector, model, tokenizer, dev, fmri, refs_by_coco, device, f"B_step{step}",
                with_spice=is_final, list_smoke=True,
            )
            row = {"step": step, "secs": time.time() - t0, "dev": m}
            if is_final:
                mv, _ = eval_dev_bundle(
                    encoder, connector, model, tokenizer, val300, fmri, refs_by_coco, device, f"val_B_step{step}",
                    with_spice=True, list_smoke=False,
                )
                row["val300_aux"] = mv
            ckpt_dir = OUT / f"adapter_step{step}"
            cider = (m.get("caption_metrics") or {}).get("CIDEr")
            save_caption_lora(model, ckpt_dir, meta={"step": step, "stage": "B", "dev_cider": cider})
            with (OUT / f"dev_captions_step{step}.jsonl").open("w") as f:
                for it2 in dev:
                    cid2 = int(it2["coco_id"])
                    f.write(json.dumps({"coco_id": cid2, "nsd_id": it2["nsd_id"], "caption": caps.get(cid2, "")}) + "\n")
            log.append(row)
            (OUT / f"eval_step{step}.json").write_text(json.dumps(row, indent=2) + "\n")
            (OUT / "train_log.json").write_text(json.dumps(log, indent=2) + "\n")
            print(
                f"EVAL B_step{step} ce={m['dev_ce']:.4f} kl={m['dev_kl']:.4f} "
                f"CIDEr={cider} omit={m['subject_omission_rate']:.3f} hall={m['object_hallucination_rate']:.3f}",
                flush=True,
            )
            if cider is not None and (best["dev_cider"] is None or cider > best["dev_cider"]):
                best = {"step": step, "dev_cider": cider, "dev_ce": m["dev_ce"], "path": str(ckpt_dir)}
                save_caption_lora(model, OUT / "adapter_best_dev_cider", meta=best)
            model.train()
            enable_caption_adapter(model)

    report = {
        "stage": "B",
        "status": "COMPLETE",
        "config": config,
        "best": best,
        "step0": m0,
        "stage_A_frozen": str(STAGE_A_ADAPTER),
        "test982": "sealed",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "seconds": time.time() - t0,
    }
    (OUT / "STAGE_B_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "STAGE_B_REPORT.md").write_text(
        f"# CSA Stage B Report\n\n"
        f"- Finished: {report['finished_at']}\n"
        f"- Init: Stage A Step2000\n"
        f"- Best Dev CIDEr: **{best['dev_cider']}** @ step {best['step']}\n"
        f"- B_step0 CIDEr: {(m0.get('caption_metrics') or {}).get('CIDEr')}\n"
        f"- Test982: sealed\n"
    )
    print(json.dumps({"best": best, "seconds": report["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
