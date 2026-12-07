import re
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dataclasses import dataclass
from pathlib import Path
import importlib

parser_module = importlib.import_module("2b-parser")
TurtleGraphParser = parser_module.TurtleGraphParser

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "result"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# EVALUATOR (With Text Logger)
# =========================
class TripleEvaluator:

    def __init__(self, threshold=0.75):
        self.threshold = threshold
        self.model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
        self.cache = {}

    def evaluate(self, pred_triples, gold_triples, pred_nodes, gold_nodes, pred_edges, gold_edges, current_id=None):
        triple = self._eval_triple(pred_triples, gold_triples, current_id)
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
        }, triple["text_log"]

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

        r = np.mean(np.max(sim, axis=1) >= self.threshold)
        p = np.mean(np.max(sim, axis=0) >= self.threshold)
        f1 = 2*p*r/(p+r) if (p+r) else 0

        return {"precision": p, "recall": r, "f1": f1}

    def _eval_triple(self, pred, gold, current_id):
        if not pred or not gold:
            empty_log = f"================================================================================\nID: {current_id}\n⚠️ Prediksi atau Ground Truth Kosong!\n"
            return {"precision": 0, "recall": 0, "f1": 0, "text_log": empty_log}

        sim = np.array([
            [self._triple_sim(g, p) for p in pred]
            for g in gold
        ])

        log_lines = []
        log_lines.append("================================================================================")
        log_lines.append(f"ID: {current_id}")

        for i, g in enumerate(gold):
            best_j = np.argmax(sim[i])
            best_score = sim[i][best_j]
            
            log_lines.append(f"GT              : {g}")
            log_lines.append(f"BEST MATCH PRED : {pred[best_j]}")
            log_lines.append(f"SCORE           : {best_score:.4f}")
            log_lines.append("-" * 50)

        r = np.mean(np.max(sim, axis=1) >= self.threshold)
        p = np.mean(np.max(sim, axis=0) >= self.threshold)
        f1 = 2 * p * r / (p + r) if (p + r) else 0

        log_lines.append(f"PRECISION : {p:.4f}")
        log_lines.append(f"RECALL    : {r:.4f}")
        log_lines.append(f"F1 SCORE  : {f1:.4f}\n")

        text_log_output = "\n".join(log_lines)

        return {
            "precision": p,
            "recall": r,
            "f1": f1,
            "text_log": text_log_output
        }

    def _triple_sim(self, t1, t2):
        subj_sim = self._sim(t1[0], t2[0])
        rel_sim  = self._sim(t1[1], t2[1])
        obj_sim  = self._sim(t1[2], t2[2])

        return (0.35 * subj_sim) + (0.3 * rel_sim) + (0.35 * obj_sim)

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
def evaluate_dataset(pred_csv_path, gt_json_path, target_col, name):
    parser = TurtleGraphParser()
    evaluator = TripleEvaluator()

    df_pred = pd.read_csv(pred_csv_path)
    id_col = "Text ID" if "Text ID" in df_pred.columns else "id"
    pred_dict = {str(row[id_col]): row for _, row in df_pred.iterrows()}

    with open(gt_json_path, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)

    rows = []
    all_text_logs = [] 

    print(f"\n=== Running Skenario: {name} ===")
    for item in tqdm(gt_data, desc=name):
        pid = str(item["id"])

        if pid not in pred_dict:
            continue

        raw_pred_graph = str(pred_dict[pid].get(target_col, ""))
        raw_gold_graph = str(item.get("text", ""))

        p_parsed = parser.parse(raw_pred_graph)
        g_parsed = parser.parse(raw_gold_graph)

        res, text_log = evaluator.evaluate(
            p_parsed["triples"], g_parsed["triples"],
            p_parsed["nodes"], g_parsed["nodes"],
            p_parsed["edges"], g_parsed["edges"],
            current_id=pid
        )

        rows.append({"id": pid, **res})
        all_text_logs.append(text_log)

    if not rows:
        print(f"No matching rows.")
        return

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(csv_path, index=False)

    txt_log_path = OUTPUT_DIR / "log" / f"{name}_match_analysis.txt"
    with open(txt_log_path, "w", encoding="utf-8") as txt_file:
        txt_file.write("\n".join(all_text_logs))

# =========================
# MAIN
# =========================
def main():
    # PRED_CSV_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_evaluated_ie_8b.csv"
    PRED_CSV_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_evaluated_ie_llm.csv"
    # PRED_CSV_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_evaluated_llm.csv"
    GT_JSON_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_gt.json"  

    if not PRED_CSV_PATH.exists() or not GT_JSON_PATH.exists():
        print("File input incomplete.")
        return

    # scenarios = [
    #     ("Base_ZeroShot", "eval_base_zeroshot"),
    #     ("FineTuned_ZeroShot", "eval_finetuned_zeroshot"),
    #     ("Base_OneShot", "eval_base_oneshot"),
    #     ("FineTuned_OneShot", "eval_finetuned_oneshot")
    # ]

    scenarios = [
        ("Zero-Shot", "eval_groq_zeroshot"),
        # ("One-Shot", "eval_groq_oneshot"),
    ]

    for target_col, output_name in scenarios:
        evaluate_dataset(PRED_CSV_PATH, GT_JSON_PATH, target_col, output_name)

if __name__ == "__main__":
    main()