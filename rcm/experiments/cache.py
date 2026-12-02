"""Frozen V0 content-addressed embeddings and subset-specific fixed rankings."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rcm.scoring import score_rcm
from rcm.workflows.score_preupdate import extract, class_centroids
from .artifacts import digest, file_hash, read_json, write_json

SCORING = dict(embedding="frozen_v0_final_hidden_state_cls", centroids="training_mean",
               rcm="max_active_incoming_cosine_minus_true_old_cosine",
               softmax="1_minus_top1_minus_top2_probability_margin", schema=1)


def tokenizer_identity(tokenizer):
    return digest(dict(vocab=tokenizer.get_vocab(), special_tokens=tokenizer.special_tokens_map,
                       init=tokenizer.init_kwargs, padding_side=tokenizer.padding_side,
                       truncation_side=tokenizer.truncation_side,
                       backend=tokenizer.backend_tokenizer.to_str() if tokenizer.is_fast else None))


def array_cache(root, key, compute):
    identity = digest(key)
    directory = Path(root) / identity
    metadata = directory / "metadata.json"
    target = directory / "arrays.npz"
    if metadata.exists():
        saved = read_json(metadata)
        if saved["identity"] != identity or saved["key"] != key:
            raise ValueError(f"Incompatible frozen artifact cache {directory}")
        if not target.is_file() or file_hash(target) != saved["array_sha256"]:
            raise ValueError(f"Corrupt frozen artifact cache {directory}")
        print(f"Cache hit: {key['kind']} {identity[:12]}", flush=True)
        with np.load(target, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}, identity
    print(f"Cache miss: {key['kind']} {identity[:12]}", flush=True)
    values = compute()
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "arrays.tmp.npz"
    np.savez_compressed(temporary, **values)
    temporary.replace(target)
    write_json(metadata, dict(identity=identity, key=key, array_sha256=file_hash(target)))
    return values, identity


def frozen_artifacts(root, model, tokenizer, splits, *, checkpoint_identity, device,
                     batch_size, max_length, tokenizer_settings):
    context = dict(checkpoint=checkpoint_identity, tokenizer=tokenizer_identity(tokenizer),
                   tokenizer_settings=tokenizer_settings, max_length=max_length, scoring=SCORING)
    result, identities = {}, {}
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name, rows in (("old_train", splits["train"]["old"]),
                       ("incoming_train", splits["train"]["new"]),
                       ("old_test", splits["test"]["old"])):
        key = dict(kind=name, context=context, rows=rows)

        def compute(rows=rows):
            z, pred, risk = extract(model, tokenizer, rows, device, batch_size, max_length)
            return dict(embeddings=z, predictions=pred, softmax=risk,
                        ids=np.array([r["cve_id"] for r in rows]),
                        labels=np.array([r["label"] for r in rows]))
        result[name], identities[name] = array_cache(root, key, compute)
    return result, identities


def subset_scores(root, frozen, identities, subset, metadata, old_count):
    """Only selected incoming training rows contribute to active centroids."""
    key = dict(kind="subset_scores", frozen=identities, scoring=SCORING,
               mapping=metadata["cwe_to_active_id"], incoming_train_ids=metadata["incoming_train_ids"])

    def compute():
        old, incoming, test = (frozen[k] for k in ("old_train", "incoming_train", "old_test"))
        old_c, _ = class_centroids(old["embeddings"], old["labels"], list(range(old_count)))
        indices = {sample_id: i for i, sample_id in enumerate(incoming["ids"].tolist())}
        rows = subset["train"]["new"]
        take = [indices[r["cve_id"]] for r in rows]
        active_ids = list(range(old_count, len(metadata["cwe_to_active_id"])))
        new_c, _ = class_centroids(incoming["embeddings"][take],
                                    np.array([r["label"] for r in rows]), active_ids)
        scores = score_rcm(test["embeddings"], test["labels"], old_c, np.arange(old_count),
                           new_c, np.array(active_ids))
        return dict(**scores, softmax_margin_risk=test["softmax"],
                    old_predictions=test["predictions"], labels=test["labels"], ids=test["ids"])
    return array_cache(root, key, compute)
