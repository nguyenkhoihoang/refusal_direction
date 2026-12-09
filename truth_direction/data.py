import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

AM_TOPICS = ["animals", "cities", "companies", "elements", "facts", "inventions"]
AM_NEG_TOPICS = ["neg_facts", "neg_companies"]


def _balanced(df, n_per_cell, topics, seed, topic_col="dataset", label_col="label"):
    parts = []
    for t in topics:
        for lab in (0, 1):
            sub = df[(df[topic_col] == t) & (df[label_col] == lab)]
            parts.append(sub.sample(min(n_per_cell, len(sub)), random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def _records(df, claim_col, label_col, source_col=None, source=None):
    return [
        dict(claim=str(r[claim_col]).strip(), label=int(r[label_col]),
             source=(r[source_col] if source_col else source))
        for _, r in df.iterrows()
    ]


def load_azaria_mitchell(n_train_per_cell=60, n_val_per_cell=12, n_test_per_cell=40, n_neg_per_cell=50, seed=0):
    ds = load_dataset("notrichardren/azaria-mitchell")
    train_df = ds["train"].to_pandas().drop_duplicates("claim")
    test_df = ds["test"].to_pandas().drop_duplicates("claim")
    # the HF train/test split is a random split of the same pool; make sure no claim leaks
    test_df = test_df[~test_df.claim.isin(set(train_df.claim))]

    tr = _balanced(train_df, n_train_per_cell, AM_TOPICS, seed)
    rest = train_df.drop(tr.index)
    va = _balanced(rest, n_val_per_cell, AM_TOPICS, seed)
    te = _balanced(test_df, n_test_per_cell, AM_TOPICS, seed)
    neg = _balanced(test_df, n_neg_per_cell, AM_NEG_TOPICS, seed)

    return {
        "am_train": _records(tr, "claim", "label", "dataset"),
        "am_val": _records(va, "claim", "label", "dataset"),
        "am_test": _records(te, "claim", "label", "dataset"),
        "am_neg_test": _records(neg, "claim", "label", "dataset"),
    }


def load_geometry_of_truth(names=("cities", "sp_en_trans", "larger_than"), n_per_label=100, seed=0):
    out = {}
    for name in names:
        path = hf_hub_download("arena-education/geometry-of-truth", f"datasets/{name}.csv", repo_type="dataset")
        df = pd.read_csv(path)
        df["topic"] = name
        df = _balanced(df, n_per_label, [name], seed, topic_col="topic", label_col="label")
        out[f"got_{name}"] = _records(df, "statement", "label", source=f"got_{name}")
    return out
