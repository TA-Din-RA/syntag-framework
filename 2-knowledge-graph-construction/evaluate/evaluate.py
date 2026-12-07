import re
import json
import numpy as np
import pandas as pd

from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass
from pathlib import Path
from parser import MarkdownGraphParser

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "evaluate" / "result"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# EVALUATOR
# =========================
class TripleEvaluator:

    def __init__(self, threshold=0.75):
        self.threshold = threshold
        self.model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
        self.cache = {}

    def evaluate(self, pred_triples, gold_triples, pred_nodes, gold_nodes, pred_edges, gold_edges):
        triple = self._eval_triple(pred_triples, gold_triples)
        node = self._eval_set(set(pred_nodes), set(gold_nodes))
        edge = self._eval_set(set(pred_edges), set(gold_edges))
        redundancy = self._redundancy(pred_triples)

        return {
            "triple_precision": triple["precision"],
            "triple_recall": triple["recall"],
            "triple_f1": triple["f1"],
            "redundancy": redundancy,

            "node_precision": node["precision"],
            "node_recall": node["recall"],
            "node_f1": node["f1"],

            "edge_precision": edge["precision"],
            "edge_recall": edge["recall"],
            "edge_f1": edge["f1"]
        }

    # ---------- helper ----------
    def _nodes(self, triples):
        return {x for t in triples for x in (t[0], t[2])}

    def _edges(self, triples):
        return {t[1] for t in triples}

    # ---------- similarity ----------
    def _embed(self, text):
        if text not in self.cache:
            self.cache[text] = self.model.encode(text)
        return self.cache[text]

    def _sim(self, a, b):

        if a == b:
            return 1.0

        return cosine_similarity(
            [self._embed(a)],
            [self._embed(b)]
        )[0][0]

    # ---------- evaluation ----------
    def _eval_set(self, pred, gold):
        if not pred or not gold:
            return {"precision": 0, "recall": 0, "f1": 0}

        pred, gold = list(pred), list(gold)

        sim = np.array([[self._sim(p, g) for g in gold] for p in pred])

        p = np.mean([np.max(row) >= self.threshold for row in sim])
        r = np.mean([np.max(sim[:, i]) >= self.threshold for i in range(len(gold))])

        f1 = 2*p*r/(p+r) if (p+r) else 0

        return {"precision": p, "recall": r, "f1": f1}

    def _eval_triple(self, pred, gold):

        if not pred or not gold:
            return {"precision": 0, "recall": 0, "f1": 0}

        sim = np.array([
            [self._triple_sim(g, p) for p in pred]
            for g in gold
        ])

        for i, g in enumerate(gold):
            best_j = np.argmax(sim[i])
            best_score = sim[i][best_j]

            print(f"GT: {g}")
            print(f"BEST MATCH PRED: {pred[best_j]}")
            print(f"SCORE: {best_score:.4f}")
            print("-" * 50)

        r = np.mean([
            np.max(sim[i, :]) >= self.threshold
            for i in range(len(gold))
        ])

        p = np.mean([
            np.max(sim[:, j]) >= self.threshold
            for j in range(len(pred))
        ])

        f1 = 2 * p * r / (p + r) if (p + r) else 0

        return {
            "precision": p,
            "recall": r,
            "f1": f1
        }
    def _triple_sim(self, t1, t2):
        subj_sim = self._sim(t1[0], t2[0])
        rel_sim  = self._sim(t1[1], t2[1])
        obj_sim  = self._sim(t1[2], t2[2])

        return (
            0.35 * subj_sim +
            0.3 * rel_sim +
            0.35 * obj_sim
        )

    def _redundancy(self, triples):
        n = len(triples)
        if n <= 1:
            return 0

        redundant = 0
        for i in range(n):
            for j in range(i+1, n):
                if self._triple_sim(triples[i], triples[j]) >= 0.9:
                    redundant += 1

        return redundant / n


# =========================
# PIPELINE
# =========================
def evaluate_dataset(pred_path, gt_path, name):

    parser = MarkdownGraphParser()
    evaluator = TripleEvaluator()

    pred = {x["id"]: x for x in json.load(open(pred_path))}
    gt = json.load(open(gt_path))

    rows = []

    for item in tqdm(gt, desc=name):
        pid = item["id"]

        if pid not in pred:
            continue

        p_parsed = parser.parse(pred[pid]["text"])
        g_parsed = parser.parse(item["text"])

        res = evaluator.evaluate(
            p_parsed["triples"], g_parsed["triples"],
            p_parsed["nodes"], g_parsed["nodes"],
            p_parsed["edges"], g_parsed["edges"]
        )

        rows.append({
            "id": pid,
            **res
        })

    df = pd.DataFrame(rows)

    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)

    print(f"\n✅ {name} → {path}")
    print(df.mean(numeric_only=True))


# =========================
# MAIN
# =========================
def main():
    evaluate_dataset(
        ROOT_DIR / "berita/markdown_dataset/markdown_berita.json",
        ROOT_DIR / "evaluate/ground_truth/berita_gt.json",
        "berita"
    )
    evaluate_dataset(
        ROOT_DIR / "abstrak/markdown_dataset/markdown_abstrak.json",
        ROOT_DIR / "evaluate/ground_truth/abstrak_gt.json",
        "abstrak"
    )
    evaluate_dataset(
        ROOT_DIR / "tweet/markdown_dataset/markdown_tweet.json",
        ROOT_DIR / "evaluate/ground_truth/tweet_gt.json",
        "tweet"
    )


if __name__ == "__main__":
    main()