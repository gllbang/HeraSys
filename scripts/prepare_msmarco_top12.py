#!/usr/bin/env python3
"""Retrieve BM25 top-k MS MARCO v1 passages for a question JSONL file."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

from pyserini.search.lucene import LuceneSearcher


def main():
    src = Path(sys.argv[1])
    corpus = Path(sys.argv[2])
    out = Path(sys.argv[3])
    index = Path(sys.argv[4])
    k = int(sys.argv[5]) if len(sys.argv) > 5 else 12

    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    searcher = LuceneSearcher(str(index))
    retrieved = []
    ids = set()
    for i, row in enumerate(rows):
        hits = searcher.search(row["question"], k=k)
        docids = [h.docid for h in hits]
        retrieved.append(docids)
        ids.update(docids)
        if (i + 1) % 100 == 0:
            print("searched", i + 1, flush=True)

    texts = {}
    line_no = 0
    with gzip.open(corpus, "rt") as f:
        for line_no, line in enumerate(f):
            obj = json.loads(line)
            did = str(obj["docid"])
            if did in ids:
                text = obj.get("text", "").strip()
                if text:
                    texts[did] = text
            if len(texts) == len(ids):
                break
    print("mapped", len(texts), "of", len(ids), "lines", line_no + 1, flush=True)
    if len(texts) != len(ids):
        missing = sorted(ids - texts)
        raise SystemExit(f"missing {len(missing)} ids: {missing[:10]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row, docids in zip(rows, retrieved):
            docs = [texts[d] for d in docids if d in texts]
            if len(docs) != k:
                raise SystemExit("short result")
            f.write(
                json.dumps(
                    {"question": row["question"], "documents": docs}, ensure_ascii=True
                )
                + "\n"
            )

    meta = {
        "source_dataset": str(src),
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "corpus": str(corpus),
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "index": str(index),
        "index_tar_sha256": "d332f54d40e4900c51a54d4c5312419a09c18ccc3f6658fbd977a56a29c24ffe",
        "records": len(rows),
        "candidates_per_query": k,
        "retrieval": "Lucene BM25 top-k from MS MARCO v1 passage corpus",
    }
    out.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
