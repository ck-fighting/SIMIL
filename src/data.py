"""TSV records and CPU token packing; training never opens the test table."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import torch

from .model import VOCAB, tokenize_sequences


def _stable_id(kind, *values):
    payload = json.dumps([kind, *values], separators=(",", ":"), ensure_ascii=True)
    return kind + "_" + hashlib.sha256(payload.encode()).hexdigest()


def make_pair_id(cdr3, peptide):
    return _stable_id("pair", cdr3, peptide)


def make_bag_id(cdr3, peptides):
    return _stable_id("bag", cdr3, sorted(peptides))


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    cdr3: str
    peptide: str
    target: float
    source: str = "singleton"
    split: str = "train"


@dataclass(frozen=True)
class BagRecord:
    bag_id: str
    cdr3: str
    peptides: tuple[str, ...]
    split: str = "train"
    bag_label: float = 1.


def _sequence(value):
    value = (value or "").strip().upper()
    if not value or any(aa not in VOCAB or aa == "-" for aa in value):
        raise ValueError("Expected a nonempty canonical amino-acid sequence")
    return value


def _label(value):
    target = float(value)
    if target not in (0., 1.):
        raise ValueError("Expected a binary label")
    return target


def _default_split(path):
    stem = Path(path).stem.lower()
    if stem == "val":
        return "validation"
    return stem if stem in ("train", "validation", "test") else "train"


def load_pairs(path, source=None, split=None):
    records, seen = [], set()
    inferred_split = _default_split(path)
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or ())
        label_col = "Label" if "Label" in fields else ("label" if "label" in fields else None)
        if label_col is None or not {"CDR3", "Epitope"}.issubset(fields):
            raise ValueError(f"Pair TSV {path} requires CDR3, Epitope, and Label/label columns")
        for row in reader:
            cdr3, peptide = _sequence(row["CDR3"]), _sequence(row["Epitope"])
            pair_id = make_pair_id(cdr3, peptide)
            if pair_id in seen or row.get("PairID") not in (None, "", pair_id):
                raise ValueError("Duplicate pair or inconsistent PairID")
            seen.add(pair_id)
            row_split = row.get("Split") or row.get("split") or inferred_split
            records.append(PairRecord(
                pair_id, cdr3, peptide, _label(row[label_col]),
                source if source is not None else (row.get("Source") or row.get("source") or "singleton"),
                split if split is not None else row_split,
            ))
    return records


def load_bags(path, split=None):
    records, seen = [], set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or ())
        cand_col = "Epitope_candidates" if "Epitope_candidates" in fields else ("Epitope" if "Epitope" in fields else None)
        label_col = "BagLabel" if "BagLabel" in fields else ("Label" if "Label" in fields else ("label" if "label" in fields else None))
        if cand_col is None or label_col is None or "CDR3" not in fields:
            raise ValueError(f"Bag TSV {path} requires CDR3, Epitope_candidates/Epitope, and BagLabel/label columns")
        for row in reader:
            cdr3 = _sequence(row["CDR3"])
            peptides = tuple(_sequence(value) for value in row[cand_col].split(","))
            bag_id = make_bag_id(cdr3, peptides)
            if (bag_id in seen or len(set(peptides)) != len(peptides)
                    or row.get("BagID") not in (None, "", bag_id)):
                raise ValueError("Duplicate bag/candidate or inconsistent BagID")
            seen.add(bag_id)
            row_split = row.get("Split") or row.get("split") or "train"
            records.append(BagRecord(
                bag_id, cdr3, peptides,
                split if split is not None else row_split,
                _label(row[label_col]),
            ))
    return records


read_pairs, read_bags = load_pairs, load_bags


def load_inputs(config):
    paths = config["data_paths"]
    return dict(
        train=load_pairs(paths["train"], split="train"),
        validation=load_pairs(paths["validation"], split="validation"),
        mixed_bags=load_bags(paths["bags"], split="train"),
    )


def pack_pairs(records, device="cpu"):
    def field(row, name):
        return row[name] if isinstance(row, dict) else getattr(row, name)
    return dict(cdr3_tokens=tokenize_sequences([field(row, "cdr3") for row in records], device),
        peptide_tokens=tokenize_sequences([field(row, "peptide") for row in records], device),
        targets=torch.tensor([field(row, "target") for row in records], device=device, dtype=torch.float32),
        records=records)


@dataclass
class PackedBags:
    records: tuple
    bag_cdr3_tokens: torch.Tensor
    unique_peptide_tokens: torch.Tensor
    unique_peptides: tuple[str, ...]
    flat_peptide_indices: torch.Tensor
    counts: torch.Tensor
    offsets: torch.Tensor
    labels: torch.Tensor

    def __len__(self):
        return len(self.records)

    @property
    def candidate_count(self):
        return int(self.offsets[-1])

    def select(self, bag_indices):
        indices = torch.as_tensor(bag_indices, device="cpu")
        if indices.ndim != 1 or (indices.numel() and indices.dtype not in
                (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            raise ValueError("Bag indices must be a one-dimensional integer sequence")
        indices = indices.long()
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= len(self)):
            raise IndexError("Bag index is outside the dataset")
        counts = self.counts[indices]
        groups = torch.repeat_interleave(torch.arange(indices.numel()), counts)
        starts = counts.cumsum(0) - counts
        relative = torch.arange(int(counts.sum())) - torch.repeat_interleave(starts, counts)
        flat_indices = torch.repeat_interleave(self.offsets[indices], counts) + relative
        return dict(cdr3_tokens=torch.repeat_interleave(self.bag_cdr3_tokens[indices], counts, dim=0),
            peptide_tokens=self.unique_peptide_tokens[self.flat_peptide_indices[flat_indices]],
            flat_indices=flat_indices, bag_groups=groups, counts=counts,
            labels=self.labels[indices], bag_indices=indices)


def _tokens(tokenizer, sequences):
    return tokenizer(sequences).detach().to(device="cpu", dtype=torch.long).contiguous()


def compile_bags(records, tokenizer=tokenize_sequences, peptide_tokenizer=None):
    records = tuple(records)
    if not records or any(not bag.peptides or bag.bag_label not in (0, 1) for bag in records):
        raise ValueError("Require nonempty bags with binary labels")
    peptide_ids, flat_ids = {}, []
    for bag in records:
        for peptide in bag.peptides:
            flat_ids.append(peptide_ids.setdefault(peptide, len(peptide_ids)))
    peptides = tuple(peptide_ids)
    counts = torch.tensor([len(bag.peptides) for bag in records], dtype=torch.long)
    return PackedBags(records, _tokens(tokenizer, [bag.cdr3 for bag in records]),
        _tokens(peptide_tokenizer or tokenizer, list(peptides)), peptides,
        torch.tensor(flat_ids, dtype=torch.long), counts,
        torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0))),
        torch.tensor([bag.bag_label for bag in records], dtype=torch.float32))
