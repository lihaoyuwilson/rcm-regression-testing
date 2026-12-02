"""Offline tiny BERT + synthetic CWE fixture. Integration checks only."""
from __future__ import annotations

from pathlib import Path

from .artifacts import write_csv, write_json


def create_fixture(directory):
    import torch
    from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

    directory = Path(directory)
    source = directory / "source.csv"
    pretrained = directory / "pretrained"
    if not source.exists():
        write_csv(source, [dict(cve_id=f"CVE-SMOKE-{c:02d}-{i:03d}",
                               description=f"vulnerability type{c} type{c} sample token{i % 4}", cwe_id=f"CWE-{100+c}")
                           for c in range(5) for i in range(20)])
    if not (pretrained / "config.json").exists():
        pretrained.mkdir(parents=True, exist_ok=True)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "vulnerability", "sample"]
        vocab += [f"type{i}" for i in range(5)] + [f"token{i}" for i in range(4)]
        vocab_path = pretrained / "vocab.txt"
        vocab_path.write_text("\n".join(vocab) + "\n")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
        tokenizer.save_pretrained(pretrained)
        torch.manual_seed(17)
        model = BertForMaskedLM(BertConfig(vocab_size=len(vocab), hidden_size=16,
                                          num_hidden_layers=1, num_attention_heads=2,
                                          intermediate_size=24, max_position_embeddings=64))
        model.save_pretrained(pretrained)
    write_json(directory / "INTEGRATION_CHECK_ONLY.json", dict(
        scientific_results=False, description="Synthetic rows and unpretrained tiny BERT fixture; validates execution only"))
    return source, pretrained
