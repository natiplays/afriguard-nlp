"""Candidate scoring helper for the AfriGuard implementation agent.

Import score_labels() in the experiment runner. Supply the exact prefix token
IDs already produced by render_variants(), plus canonical label strings in a
fixed order. The runner owns model loading, data, caches, and reporting.
Running this file by itself executes a synthetic CPU test with NumPy.
"""
from dataclasses import dataclass
from typing import Sequence
import math


@dataclass(frozen=True)
class Scores:
    label: str
    n_tokens: int
    token_logp: tuple[float, ...]  # excludes the stopping token
    eos_logp: float

    @property
    def total(self):
        return math.fsum(self.token_logp)

    @property
    def mean(self):
        return self.total / self.n_tokens

    @property
    def total_eos(self):
        return self.total + self.eos_logp

    @property
    def mean_eos(self):
        return self.total_eos / (self.n_tokens + 1)


def ranking(rows, method="total"):
    """Rank descending, preserving input order for exact ties."""
    if method not in ("total", "mean", "total_eos", "mean_eos"):
        raise ValueError("Unknown scoring method")
    return sorted(rows, key=lambda r: getattr(r, method), reverse=True)


def _tokens(tok, labels):
    if isinstance(labels, (str, bytes)) or len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("Provide distinct candidate strings in canonical order")
    if not isinstance(tok.eos_token_id, int):
        raise ValueError("Need a single tokenizer EOS matching the supervised target")
    out = []
    for label in labels:
        ids = tuple(tok.encode(label, add_special_tokens=False))
        if not ids or any(i in set(getattr(tok, "all_special_ids", ())) for i in ids):
            raise ValueError(f"Empty or special-token candidate {label!r}")
        if tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False) != label:
            raise ValueError(f"Candidate failed its round trip: {label!r}")
        out.append(ids)
    if len(set(out)) != len(out):
        raise ValueError("Distinct labels have identical tokenizations")
    return out


def _pack(prefix, candidates, eos, pad):
    # For m label tokens, the last prefix logit predicts token 1. The last
    # label logit predicts EOS. The input never needs a teacher-forced EOS.
    prefix = list(prefix)
    if not prefix or not candidates or not all(candidates):
        raise ValueError("Empty prefix or candidate")
    width = max(map(len, candidates))
    ids, mask, targets = [], [], []
    for c in candidates:
        c = list(c)
        tail = width - len(c)
        ids.append(prefix + c + [pad] * tail)
        mask.append([1] * (len(prefix) + len(c)) + [0] * tail)
        targets.append(c + [eos] + [pad] * tail)
    return ids, mask, targets


def _collect(names, candidates, selected):
    rows = []
    for name, tokens, lp in zip(names, candidates, selected, strict=True):
        n = len(tokens)
        arr = tuple(float(z) for z in lp[:n+1])
        if len(arr) != n+1 or not all(map(math.isfinite, arr)):
            raise ValueError(f"Missing or nonfinite score for {name!r}")
        rows.append(Scores(name, n, arr[:n], arr[n]))
    return rows


def score_labels(model, tok, prefix_ids: Sequence[int], labels: Sequence[str],
                 device=None, chunk_size=5):
    """Score all labels on one example with a causal LM supporting logits_to_keep.

    No added leading spaces, BOS, manual chat delimiters, or candidate softmax.
    The label encoding matches the training loop. Use the native generation
    prefix as-is. GPU memory use scales with chunk_size, so reduce if needed.
    """
    import torch
    if chunk_size < 1 or model.training:
        raise ValueError("Call model.eval() first and use a positive chunk size")
    if device is None:
        device = model.get_input_embeddings().weight.device
    targets = _tokens(tok, labels)
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    rows = []
    with torch.inference_mode():
        for i in range(0, len(targets), chunk_size):
            cs = targets[i:i+chunk_size]
            ids, mask, y = _pack(prefix_ids, cs, eos, pad)
            width = len(y[0])
            z = model(input_ids=torch.tensor(ids, dtype=torch.long, device=device),
                      attention_mask=torch.tensor(mask, dtype=torch.long, device=device),
                      use_cache=False, logits_to_keep=width).logits
            if tuple(z.shape[:2]) != (len(cs), width):
                raise ValueError("Unexpected output length. Verify logits_to_keep on this model.")
            t = torch.tensor(y, dtype=torch.long, device=device).unsqueeze(-1)
            # Normalize over the entire vocabulary. Padded target scores are discarded.
            logp = z.float().log_softmax(-1).gather(-1, t).squeeze(-1)
            rows.extend(_collect(labels[i:i+chunk_size], cs, logp.cpu().tolist()))
            del z, t, logp
    return rows


def check_one(model, tok, prefix_ids, labels, device=None, chunk_size=5):
    """Server-only smoke test against unpadded full logits. Returns differences.

    Use on a few examples before the long run. Different low-precision kernels
    can produce small discrepancies. Inspect any changed rankings.
    """
    import torch
    if device is None:
        device = model.get_input_embeddings().weight.device
    got = score_labels(model, tok, prefix_ids, labels, device=device, chunk_size=chunk_size)
    cs = _tokens(tok, labels)
    ref = []
    with torch.inference_mode():
        for name, c in zip(labels, cs, strict=True):
            ids = list(prefix_ids) + list(c)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            z = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
            if z.shape[1] != len(ids):
                raise ValueError("Reference forward needs all positions")
            y = torch.tensor(list(c) + [tok.eos_token_id], dtype=torch.long, device=device)
            pos = len(prefix_ids)-1
            per = -torch.nn.functional.cross_entropy(z[0, pos:].float(), y, reduction="none")
            ref.extend(_collect([name], [c], [per.cpu().tolist()]))
            del z, x, y, per
    diff = max(abs(p-q) for r,s in zip(got,ref,strict=True)
               for p,q in zip(r.token_logp+(r.eos_logp,), s.token_logp+(s.eos_logp,), strict=True))
    return dict(max_token_logp_difference=diff,
                top_labels={m: (ranking(got,m)[0].label,ranking(ref,m)[0].label)
                            for m in ("total","mean","total_eos","mean_eos")})


def self_test():
    """Test the packing, alignment, padding and ranking with a synthetic causal model."""
    import numpy as np
    rng = np.random.default_rng(80)
    vocab = 19
    p = [2, 3, 6, 7]
    eos = 0
    names = ["x", "xy", "xyz", "another"]
    cs = [[1], [1,2], [1,2,3], [8,7,4,11,9]]
    lookup = rng.normal(size=(vocab, vocab))
    def logprobs(tokens):
        scores = lookup[np.cumsum(tokens, axis=-1) % vocab]
        return scores - np.logaddexp.reduce(scores, axis=-1, keepdims=True)
    for pad in (eos, 15):
        for chunk in (1,2,3,4):
            rows = []
            for start in range(0,len(cs),chunk):
                group = cs[start:start+chunk]
                ids, mask, y = _pack(p,group,eos,pad)
                for m,c in zip(mask,group,strict=True):
                    assert sum(m) == len(p)+len(c) and m == sorted(m,reverse=True)
                lp = logprobs(ids)[:, -len(y[0]):, :]
                picked = np.take_along_axis(lp,np.array(y)[...,None],axis=2)[...,0]
                rows += _collect(names[start:start+chunk],group,picked)
            for row,c in zip(rows,cs,strict=True):
                ref = [logprobs(p+c[:j])[-1,token] for j,token in enumerate(c+[eos])]
                assert np.allclose(row.token_logp,ref[:-1]) and np.isclose(row.eos_logp,ref[-1])
                assert np.isclose(row.total,sum(ref[:-1])) and np.isclose(row.mean,np.mean(ref[:-1]))
                assert np.isclose(row.total_eos,sum(ref)) and np.isclose(row.mean_eos,np.mean(ref))
    cases = [Scores("short",1,(-1,),-2),Scores("long",2,(-.6,-.6),-.05)]
    assert ranking(cases)[0].label == "short"
    assert ranking(cases,"mean")[0].label == ranking(cases,"total_eos")[0].label == "long"
    print("Synthetic CPU test passed. Run check_one on the actual GPU model before the full run.")


if __name__ == "__main__":
    self_test()
