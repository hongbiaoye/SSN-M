#!/usr/bin/env python3
"""LLaVA forward with REMI memory injection (weights frozen, grads flow through readers)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import LlamaForCausalLM, LlamaTokenizer

from ssnm_paths import ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v7'))
sys.path.insert(0, str(ROOT / 'code/region_tokenizer_v6'))
sys.path.insert(0, str(ROOT / 'code/src'))
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code' / 'src'))
from model.mm_utils import IMAGE_TOKEN_INDEX, tokenizer_image_token  # noqa: E402
from model.multimodal_projector.builder import build_vision_projector  # noqa: E402

MLLM = ROOT / 'mllm/llava-v1.5-7b'


def build_projector(device):
    class Args:
        mm_projector_type = 'mlp2x_gelu'
        mm_hidden_size = 1024
        hidden_size = 4096
    proj = build_vision_projector(Args())
    weights = torch.load(MLLM / 'mm_projector.bin', map_location='cpu')
    state = {k.split('mm_projector.', 1)[1]: v for k, v in weights.items() if 'mm_projector' in k}
    proj.load_state_dict(state)
    proj.to(device).eval()
    for p in proj.parameters():
        p.requires_grad = False
    return proj


def load_llava(device):
    tok = LlamaTokenizer.from_pretrained(str(MLLM))
    model = LlamaForCausalLM.from_pretrained(str(MLLM), torch_dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tok


def multimodal_prefix(model, tokenizer, prompt: str, image_feat: torch.Tensor, device):
    """image_feat: [T,4096] for one sample → inputs_embeds [1, L, H]."""
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').to(device)
    cur = input_ids
    image_token_indices = torch.where(cur == IMAGE_TOKEN_INDEX)[0]
    pieces, ids = [], cur
    dtype = model.model.embed_tokens.weight.dtype
    while image_token_indices.numel() > 0:
        start = image_token_indices[0]
        pieces.append(model.model.embed_tokens(ids[:start]))
        pieces.append(image_feat.to(device=device, dtype=dtype))
        ids = ids[start + 1:]
        image_token_indices = torch.where(ids == IMAGE_TOKEN_INDEX)[0]
    if ids.numel() > 0:
        pieces.append(model.model.embed_tokens(ids))
    return torch.cat(pieces, dim=0).unsqueeze(0)


def build_qa_prompt(question: str, candidates: list[str], context: str | None = None) -> str:
    system = (
        'A chat between a curious user and an artificial intelligence assistant. '
        "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: "
    )
    ctx = context or (
        'Answer based only on the visual content of the image. '
        'Choose exactly one candidate.'
    )
    opts = ' / '.join(candidates)
    user = (
        f'<image>\n{ctx}\nQuestion: {question}\nCandidates: {opts}\n'
        f'Reply with only the chosen candidate text. ASSISTANT:'
    )
    return system + user


def forward_logits_with_memory(
    model: LlamaForCausalLM,
    prefix_embeds: torch.Tensor,
    answer_ids: torch.Tensor,
    memory: torch.Tensor,
    readers,
    reader_layers: tuple[int, ...],
    vision_summary: torch.Tensor | None = None,
):
    """Teacher-force answer; inject memory after selected decoder layers via hooks.

    Uses stock `model(inputs_embeds=...)` so masks/RoPE stay correct.
    Grads flow into memory/readers even though LLaVA weights are frozen.
    Optional vision_summary [B,D] for dual-path dynamic gates.
    """
    ans_emb = model.model.embed_tokens(answer_ids)
    inputs_embeds = torch.cat([prefix_embeds, ans_emb], dim=1)
    layer_set = set(int(i) for i in reader_layers)
    handles = []
    if hasattr(readers, 'set_vbar'):
        readers.set_vbar(vision_summary)

    def _hook(layer_idx):
        def hook(_module, _args, output):
            if isinstance(output, tuple):
                h = output[0]
                h2 = readers.apply(layer_idx, h, memory.to(dtype=h.dtype))
                return (h2,) + output[1:]
            return readers.apply(layer_idx, output, memory.to(dtype=output.dtype))
        return hook

    for i in layer_set:
        handles.append(model.model.layers[i].register_forward_hook(_hook(i)))
    try:
        out = model(inputs_embeds=inputs_embeds, use_cache=False)
        return out.logits
    finally:
        for h in handles:
            h.remove()
        if hasattr(readers, 'set_vbar'):
            readers.set_vbar(None)


def length_norm_logprob(logits: torch.Tensor, prefix_len: int, answer_ids: torch.Tensor) -> torch.Tensor:
    """Mean logprob of answer tokens. logits: [1,T,V], answer_ids: [1,n]."""
    n = answer_ids.shape[1]
    pred = logits[:, prefix_len - 1:prefix_len - 1 + n, :]
    logp = F.log_softmax(pred.float(), dim=-1)
    tok = logp.gather(-1, answer_ids.unsqueeze(-1)).squeeze(-1)  # [1,n]
    return tok.mean()


class NullReaders:
    """No-op readers for Residual-S / gate-ablation baselines."""

    def apply(self, layer_idx, h, memory):
        return h


def bias_wrong_context(candidates: list[str], answer: str) -> str:
    wrong = [c for c in candidates if c != answer][0]
    return (
        f'In many similar dataset examples the answer is "{wrong}". '
        f'That prior is intentionally misleading here. '
        f'You must answer from the image only. Choose exactly one candidate.'
    )


def nll_and_margin(
    model, tokenizer, image_feat, memory, readers, reader_layers,
    question, candidates, answer, device, margin_gamma=0.2, alpha=0.5,
    context=None, vision_summary=None,
):
    prompt = build_qa_prompt(question, candidates, context=context)
    prefix = multimodal_prefix(model, tokenizer, prompt, image_feat, device)
    prefix_len = prefix.shape[1]
    if memory is None:
        memory = torch.zeros(1, 1, 256, device=device, dtype=image_feat.dtype)
        readers = NullReaders()
        reader_layers = ()

    def score(cand: str):
        ids = tokenizer(cand, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
        logits = forward_logits_with_memory(
            model, prefix, ids, memory, readers, reader_layers,
            vision_summary=vision_summary,
        )
        return length_norm_logprob(logits, prefix_len, ids), ids

    pos_lp, _ = score(answer)
    negs = [c for c in candidates if c != answer]
    neg_lps = []
    for c in negs:
        lp, _ = score(c)
        neg_lps.append(lp)
    neg_lp = torch.stack(neg_lps).max()
    nll = -pos_lp
    hinge = F.relu(pos_lp.new_tensor(margin_gamma) - pos_lp + neg_lp)
    loss = nll + alpha * hinge
    return loss, {
        'pos_lp': float(pos_lp.detach()),
        'neg_lp': float(neg_lp.detach()),
        'gap': float((pos_lp - neg_lp).detach()),
        'correct': bool(pos_lp.detach() > neg_lp.detach()),
    }
