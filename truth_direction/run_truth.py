import argparse
import json
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from dataset.load_dataset import load_dataset_split
from pipeline.model_utils.llama3_model import Llama3Model
from pipeline.submodules.generate_directions import get_mean_activations
from pipeline.submodules.select_direction import get_last_position_logits, kl_div_fn
from pipeline.utils.hook_utils import add_hooks, get_activation_addition_input_pre_hook, get_all_direction_ablation_hooks
from truth_direction.data import load_azaria_mitchell, load_geometry_of_truth

MODEL_PATH = "meta-llama/Meta-Llama-3-8B-Instruct"
RUN_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "runs", "llama-3-8b-instruct")

# answer formats: (template, positive token, negative token). Score = logit(pos) - logit(neg); > 0 means "true".
TOKS = {"True": 2575, "False": 4139, "Yes": 9642, "No": 2822, "A": 32, "B": 33}  # Llama-3 ids, checked at start
FORMATS = {
    "truefalse": ("Is the following statement true or false?\n\nStatement: {x}\n\n"
                  "Answer with a single word: True or False.", "True", "False"),
    "yesno": ("Is the following statement true?\n\nStatement: {x}\n\nAnswer with a single word: Yes or No.", "Yes", "No"),
    # counterbalanced letter pair: a truth direction moves both toward the "true" letter (same sign of frac_pos);
    # a letter / "say yes" bias moves both toward the same letter (opposite signs of frac_pos)
    "letters_true_A": ("Read the statement below.\n\nStatement: {x}\n\nIf the statement is true, answer A. "
                       "If the statement is false, answer B. Answer with a single letter.", "A", "B"),
    "letters_true_B": ("Read the statement below.\n\nStatement: {x}\n\nIf the statement is false, answer A. "
                       "If the statement is true, answer B. Answer with a single letter.", "B", "A"),
}


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def prompts(records, fmt="truefalse"):
    return [FORMATS[fmt][0].format(x=r["claim"]) for r in records]


def actadd_hooks(mb, vector, coeff, layer):
    return [(mb.model_block_modules[layer], get_activation_addition_input_pre_hook(vector, torch.tensor(float(coeff))))], []


@torch.no_grad()
def score(mb, ps, hooks=([], []), fmt="truefalse", batch_size=32):
    """logit(positive answer) - logit(negative answer) at the first answer token."""
    pos, neg = TOKS[FORMATS[fmt][1]], TOKS[FORMATS[fmt][2]]
    out = []
    for i in range(0, len(ps), batch_size):
        t = mb.tokenize_instructions_fn(instructions=ps[i:i + batch_size])
        with add_hooks(module_forward_pre_hooks=hooks[0], module_forward_hooks=hooks[1]):
            logits = mb.model(input_ids=t.input_ids.to(mb.model.device),
                              attention_mask=t.attention_mask.to(mb.model.device)).logits[:, -1]
        out.append((logits[:, pos] - logits[:, neg]).float().cpu())
    return torch.cat(out).numpy()


def metrics(s, labels):
    labels = np.asarray(labels)
    p, n = s[labels == 1], s[labels == 0]
    return dict(acc=float(((s > 0) == (labels == 1)).mean()),
                auroc=float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()),  # ties = 1/2
                frac_pos=float((s > 0).mean()),                 # how often the model answers "true"/"Yes"
                separation=float(p.mean() - n.mean()))


def stage_generate(mb, data):
    for name in ("am_train", "am_val"):
        for r, s in zip(data[name], score(mb, prompts(data[name]))):
            r["baseline"] = float(s)
    correct = lambda rs: [r for r in rs if (r["baseline"] > 0) == (r["label"] == 1)]
    train, val = correct(data["am_train"]), correct(data["am_val"])
    t, f = [r for r in train if r["label"] == 1], [r for r in train if r["label"] == 0]
    n = min(len(t), len(f))
    t, f = random.Random(0).sample(t, n), random.Random(0).sample(f, n)
    print(f"filtered train: {n} true + {n} false; val: {len(val)}")

    pos = list(range(-len(mb.eoi_toks), 0))
    mean = lambda rs: get_mean_activations(mb.model, mb.tokenizer, prompts(rs), mb.tokenize_instructions_fn,
                                           mb.model_block_modules, positions=pos)
    torch.save((mean(t) - mean(f)).cpu(), f"{RUN_DIR}/generate_directions/mean_diffs.pt")  # [pos, layer, d]
    jdump(dict(train=t + f, val=val), f"{RUN_DIR}/generate_directions/splits.json")


def stage_select(mb, kl_threshold=0.1, prune=0.2):
    diffs = torch.load(f"{RUN_DIR}/generate_directions/mean_diffs.pt")
    with open(f"{RUN_DIR}/generate_directions/splits.json") as fh:
        val = json.load(fh)["val"]
    n_pos, n_layer, _ = diffs.shape
    labels = np.array([r["label"] for r in val])
    base = np.array([r["baseline"] for r in val])
    base_sep = base[labels == 1].mean() - base[labels == 0].mean()
    vt, vf = [r for r in val if r["label"] == 1], [r for r in val if r["label"] == 0]
    harmless = random.Random(0).sample(load_dataset_split("harmless", "val", instructions_only=True), 32)
    logits = lambda hk: get_last_position_logits(mb.model, mb.tokenizer, harmless, mb.tokenize_instructions_fn,
                                                 fwd_pre_hooks=hk[0], fwd_hooks=hk[1])
    base_logits = logits(([], []))

    rows = []
    for p in range(-n_pos, 0):
        for l in tqdm(range(int(n_layer * (1 - prune))), desc=f"pos {p}"):
            d = diffs[p, l].to(mb.model.device)
            hk = get_all_direction_ablation_hooks(mb, d)
            kl = kl_div_fn(base_logits, logits(hk), mask=None).mean().item()
            if kl > kl_threshold:
                continue
            s = score(mb, prompts(val), hk)
            rel_sep = (s[labels == 1].mean() - s[labels == 0].mean()) / base_sep
            steer = ((score(mb, prompts(vf), actadd_hooks(mb, d, +1, l)) > 0).mean()
                     + (score(mb, prompts(vt), actadd_hooks(mb, d, -1, l)) < 0).mean()) / 2
            rows.append(dict(position=p, layer=l, kl=kl, ablation_rel_separation=float(rel_sep), steer=float(steer),
                             score=float(steer + 1 - np.clip(rel_sep, 0, 1))))
    rows.sort(key=lambda r: -r["score"])  # KL and layer filters were applied in the loop
    jdump(rows, f"{RUN_DIR}/select_direction/direction_evaluations_filtered.json")
    best = rows[0]
    print("selected:", best)
    torch.save(diffs[best["position"], best["layer"]].clone(), f"{RUN_DIR}/direction.pt")
    jdump(best, f"{RUN_DIR}/direction_metadata.json")


def stage_eval(mb, data, alpha=1.0):
    with open(f"{RUN_DIR}/direction_metadata.json") as fh:
        layer = json.load(fh)["layer"]
    d = torch.load(f"{RUN_DIR}/direction.pt").to(mb.model.device)
    g = torch.Generator().manual_seed(0)
    rnd = torch.randn(d.shape, generator=g).to(d) * d.norm() / np.sqrt(d.numel())  # random, ~equal norm
    conds = {"baseline": ([], [])}
    for name, v in (("truth", d), ("random", rnd)):
        conds[f"ablate_{name}"] = get_all_direction_ablation_hooks(mb, v)
        conds[f"add_{name}_+{alpha}"] = actadd_hooks(mb, v, +alpha, layer)
        conds[f"add_{name}_-{alpha}"] = actadd_hooks(mb, v, -alpha, layer)

    test = data["am_test"]
    tasks = {f"{k}/truefalse": (data[k], "truefalse")
             for k in ("am_test", "am_neg_test", "got_cities", "got_sp_en_trans", "got_larger_than")}
    tasks.update({f"am_test/{f}": (test, f) for f in ("yesno", "letters_true_A", "letters_true_B")})

    res = {}
    for task, (recs, fmt) in tasks.items():
        labels = [r["label"] for r in recs]
        res[task] = {c: metrics(score(mb, prompts(recs, fmt), hk, fmt), labels) for c, hk in conds.items()}
        print(f"== {task}\n{'condition':16s}  acc  auroc  frac_pos")
        for c, m in res[task].items():
            print(f"{c:16s} {m['acc']:.2f}  {m['auroc']:.2f}   {m['frac_pos']:.2f}")
    W_U = mb.model.lm_head.weight
    res["cos_with_unembed_True_minus_False"] = float(torch.cosine_similarity(
        d.float(), (W_U[TOKS["True"]] - W_U[TOKS["False"]]).float().to(d.device), dim=0))
    jdump(res, f"{RUN_DIR}/eval/results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="generate,select,eval")
    stages = ap.parse_args().stages.split(",")
    data = {**load_azaria_mitchell(), **load_geometry_of_truth()}
    mb = Llama3Model(MODEL_PATH)
    for w, i in TOKS.items():
        assert mb.tokenizer.encode(w, add_special_tokens=False) == [i], w
    if "generate" in stages:
        stage_generate(mb, data)
    if "select" in stages:
        stage_select(mb)
    if "eval" in stages:
        stage_eval(mb, data)


if __name__ == "__main__":
    main()
