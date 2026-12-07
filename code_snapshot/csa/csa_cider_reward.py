#!/usr/bin/env python3
"""Multi-reference CIDEr reward with corpus DF (for SCST).

Uses a fast deterministic tokenizer for train-time rewards (not Java PTB).
Dev/Test gate metrics still use official pycocoevalcap elsewhere.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from pycocoevalcap.cider.cider_scorer import cook_refs, cook_test


def fast_tokenize(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"([.,!?;:\"()])", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class MultiRefCiderReward:
    """CIDEr-D style reward; DF fitted on train multi-refs."""

    def __init__(self, refs_by_coco: dict[int, list[str]], n: int = 4, sigma: float = 6.0):
        self.n = n
        self.sigma = sigma
        self.refs_tok: dict[int, list[str]] = {}
        self.document_frequency = defaultdict(float)
        cooked_refs = []
        for cid, refs in refs_by_coco.items():
            toks = [fast_tokenize(c) for c in refs if c and c.strip()]
            toks = [t for t in toks if t]
            if not toks:
                continue
            self.refs_tok[int(cid)] = toks
            cooked_refs.append(cook_refs(toks, n=self.n))
        for refs in cooked_refs:
            for ngram in set(ng for ref in refs for ng in ref.keys()):
                self.document_frequency[ngram] += 1
        self.ref_len = np.log(max(float(len(cooked_refs)), 1.0))

    def _score_cooked(self, test, refs_cooked: list) -> float:
        def counts2vec(cnts):
            vec = [defaultdict(float) for _ in range(self.n)]
            length = 0
            norm = [0.0 for _ in range(self.n)]
            for (ngram, term_freq) in cnts.items():
                df = np.log(max(1.0, self.document_frequency[ngram]))
                idf = max(self.ref_len - df, 0)
                nn = len(ngram) - 1
                vec[nn][ngram] = float(term_freq) * idf
                norm[nn] += pow(vec[nn][ngram], 2)
                if nn == 1:
                    length += term_freq
            norm = [np.sqrt(x) for x in norm]
            return vec, norm, length

        def sim(vec_hyp, vec_ref, norm_hyp, norm_ref, length_hyp, length_ref):
            delta = float(length_hyp - length_ref)
            val = np.array([0.0 for _ in range(self.n)])
            for nn in range(self.n):
                for (ngram, count) in vec_hyp[nn].items():
                    val[nn] += min(vec_hyp[nn][ngram], vec_ref[nn][ngram]) * vec_ref[nn][ngram]
                if (norm_hyp[nn] != 0) and (norm_ref[nn] != 0):
                    val[nn] /= (norm_hyp[nn] * norm_ref[nn])
                val[nn] *= np.e ** (-(delta ** 2) / (2 * self.sigma ** 2))
            return val

        vec, norm, length = counts2vec(test)
        score = np.array([0.0 for _ in range(self.n)])
        for ref in refs_cooked:
            vec_ref, norm_ref, length_ref = counts2vec(ref)
            score += sim(vec, vec_ref, norm, norm_ref, length, length_ref)
        score /= max(len(refs_cooked), 1)
        return float(np.mean(score) * 10.0)

    def score(self, coco_id: int, hyp: str) -> float:
        refs = self.refs_tok.get(int(coco_id))
        if not refs:
            return 0.0
        hyp_tok = fast_tokenize(hyp)
        if not hyp_tok:
            return 0.0
        return self._score_cooked(cook_test(hyp_tok, n=self.n), cook_refs(refs, n=self.n))
