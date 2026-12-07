import json
import pandas as pd
from pathlib import Path
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass
import networkx as nx
from scipy.optimize import linear_sum_assignment
import importlib

parser_module = importlib.import_module("2b-parser")
TurtleGraphParser = parser_module.TurtleGraphParser

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "result"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATALOADER
# ============================================================================
class DataLoader:
    def __init__(self, pred_csv_path: Path, gt_json_path: Path, target_col: str):
        self.pred_csv_path = Path(pred_csv_path)
        self.gt_json_path = Path(gt_json_path)
        self.target_col = target_col
        self.parser = TurtleGraphParser()

    def align_predictions_and_ground_truth(self, debug: bool = False) -> List[Dict]:
        
        df_pred = pd.read_csv(self.pred_csv_path)
        id_col = "Text ID" if "Text ID" in df_pred.columns else "id"
        pred_dict = {str(row[id_col]): str(row[self.target_col]) for _, row in df_pred.iterrows()}

        with open(self.gt_json_path, 'r', encoding='utf-8') as f:
            ground_truths = json.load(f)

        aligned_pairs = []

        for gt_item in ground_truths:
            gt_id = str(gt_item.get("id"))

            if gt_id not in pred_dict:
                continue

            pred_text = pred_dict[gt_id]
            gt_text = str(gt_item.get("text", ""))

            parsed_gt_item = self.parser.parse(gt_text)
            gt_triples = parsed_gt_item["triples"]

            parsed_pred_item = self.parser.parse(pred_text)
            pred_triples = parsed_pred_item["triples"]
            
            aligned_pairs.append({
                "sample_id": gt_id,
                "prediction": pred_triples,
                "ground_truth": gt_triples
            })

        return aligned_pairs

    def load_aligned_data(self, debug: bool = False) -> Dict:
        aligned_pairs = self.align_predictions_and_ground_truth(debug=debug)

        predictions = [pair["prediction"] for pair in aligned_pairs]
        ground_truths = [pair["ground_truth"] for pair in aligned_pairs]
        sample_ids = [pair["sample_id"] for pair in aligned_pairs]

        return {
            "predictions": predictions,
            "ground_truths": ground_truths,
            "sample_ids": sample_ids,
            "aligned_pairs": aligned_pairs,
            "num_samples": len(aligned_pairs)
        }

# ============================================================================
# GRAF EDIT DISTANCE
# ============================================================================
@dataclass
class GraphEditOperation:
    """Representasi operasi edit pada graph"""
    operation_type: str
    cost: float
    details: Dict
    
    def __repr__(self):
        return f"{self.operation_type}: cost={self.cost:.3f}, {self.details}"


class GraphEditDistance:
    """Graph Edit Distance calculator untuk evaluasi IE results"""
    
    def __init__(self, 
                 node_insertion_cost: float = 1.0,
                 node_deletion_cost: float = 1.0,
                 node_substitution_cost_fn: callable = None,
                 edge_insertion_cost: float = 1.0,
                 edge_deletion_cost: float = 1.0,
                 edge_substitution_cost_fn: callable = None):
        
        self.c_node_ins = node_insertion_cost
        self.c_node_del = node_deletion_cost
        self.c_node_sub = node_substitution_cost_fn or self._default_node_substitution_cost
        
        self.c_edge_ins = edge_insertion_cost
        self.c_edge_del = edge_deletion_cost
        self.c_edge_sub = edge_substitution_cost_fn or self._default_edge_substitution_cost
    
    def _default_node_substitution_cost(self, node1: str, node2: str) -> float:
        from difflib import SequenceMatcher
        if node1 == node2:
            return 0.0
        similarity = SequenceMatcher(None, node1.lower(), node2.lower()).ratio()
        return 1.0 - similarity
    
    def _default_edge_substitution_cost(self, edge1_label: str, edge2_label: str) -> float:
        from difflib import SequenceMatcher
        if edge1_label == edge2_label:
            return 0.0
        similarity = SequenceMatcher(None, edge1_label.lower(), edge2_label.lower()).ratio()
        return 1.0 - similarity
    
    def triples_to_graph(self, triples: List[Tuple[str, str, str]]) -> nx.DiGraph:
        G = nx.DiGraph()
        for subj, rel, obj in triples:
            G.add_node(subj, label=subj)
            G.add_node(obj, label=obj)
            G.add_edge(subj, obj, label=rel)
        return G
    
    def compute_ged(self, pred_triples: List[Tuple[str, str, str]], 
                    gold_triples: List[Tuple[str, str, str]], method: str = 'approximate') -> Dict:
        if not pred_triples and not gold_triples:
            return {'ged': 0.0, 'normalized_ged': 0.0, 'similarity': 1.0, 'edit_operations': [],
                    'num_operations': 0, 'pred_nodes': 0, 'pred_edges': 0, 'gold_nodes': 0, 'gold_edges': 0}
        
        if not pred_triples:
            G_gold = self.triples_to_graph(gold_triples)
            return {'ged': G_gold.number_of_nodes() + G_gold.number_of_edges(), 'normalized_ged': 1.0,
                    'similarity': 0.0, 'edit_operations': [], 'num_operations': G_gold.number_of_nodes() + G_gold.number_of_edges(),
                    'pred_nodes': 0, 'pred_edges': 0, 'gold_nodes': G_gold.number_of_nodes(), 'gold_edges': G_gold.number_of_edges()}
        
        if not gold_triples:
            G_pred = self.triples_to_graph(pred_triples)
            return {'ged': G_pred.number_of_nodes() + G_pred.number_of_edges(), 'normalized_ged': 1.0,
                    'similarity': 0.0, 'edit_operations': [], 'num_operations': G_pred.number_of_nodes() + G_pred.number_of_edges(),
                    'pred_nodes': G_pred.number_of_nodes(), 'pred_edges': G_pred.number_of_edges(), 'gold_nodes': 0, 'gold_edges': 0}
        
        G_pred = self.triples_to_graph(pred_triples)
        G_gold = self.triples_to_graph(gold_triples)
        
        if method == 'exact':
            ged, edit_path = self._compute_exact_ged(G_pred, G_gold)
        else:
            ged, edit_path = self._compute_approximate_ged(G_pred, G_gold)
        
        max_nodes = max(G_pred.number_of_nodes(), G_gold.number_of_nodes())
        max_edges = max(G_pred.number_of_edges(), G_gold.number_of_edges())
        max_ged = (max_nodes * max(self.c_node_ins, self.c_node_del) + max_edges * max(self.c_edge_ins, self.c_edge_del))
        
        normalized_ged = ged / max_ged if max_ged > 0 else 0.0
        similarity = 1.0 - normalized_ged
        
        return {'ged': ged, 'normalized_ged': normalized_ged, 'similarity': similarity,
                'edit_operations': edit_path, 'num_operations': len(edit_path),
                'pred_nodes': G_pred.number_of_nodes(), 'pred_edges': G_pred.number_of_edges(),
                'gold_nodes': G_gold.number_of_nodes(), 'gold_edges': G_gold.number_of_edges()}
    
    def _compute_approximate_ged(self, G1: nx.DiGraph, G2: nx.DiGraph) -> Tuple[float, List]:
        nodes1, nodes2 = list(G1.nodes()), list(G2.nodes())
        n1, n2 = len(nodes1), len(nodes2)
        max_n = max(n1, n2)
        cost_matrix = np.full((max_n, max_n), float('inf'))
        
        for i, node1 in enumerate(nodes1):
            for j, node2 in enumerate(nodes2):
                node_cost = self.c_node_sub(G1.nodes[node1].get('label', node1), G2.nodes[node2].get('label', node2))
                edge_cost = self._edge_difference_cost(G1, G2, node1, node2)
                cost_matrix[i, j] = node_cost + edge_cost
        
        for i in range(n1):
            for j in range(n2, max_n):
                cost_matrix[i, j] = self.c_node_del
        
        for i in range(n1, max_n):
            for j in range(n2):
                cost_matrix[i, j] = self.c_node_ins
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        total_cost = cost_matrix[row_ind, col_ind].sum()
        edit_path = self._build_edit_path(G1, G2, nodes1, nodes2, row_ind, col_ind)
        return total_cost, edit_path
    
    def _edge_difference_cost(self, G1: nx.DiGraph, G2: nx.DiGraph, node1: str, node2: str) -> float:
        edges1_out, edges1_in = list(G1.out_edges(node1, data=True)), list(G1.in_edges(node1, data=True))
        edges2_out, edges2_in = list(G2.out_edges(node2, data=True)), list(G2.in_edges(node2, data=True))
        cost = 0.0
        cost += abs(len(edges1_out) - len(edges2_out)) * self.c_edge_ins
        cost += abs(len(edges1_in) - len(edges2_in)) * self.c_edge_ins
        return cost
    
    def _build_edit_path(self, G1: nx.DiGraph, G2: nx.DiGraph, nodes1: List, nodes2: List, row_ind: np.ndarray, col_ind: np.ndarray) -> List[GraphEditOperation]:
        edit_path = []
        n1, n2 = len(nodes1), len(nodes2)
        for i, j in zip(row_ind, col_ind):
            if i < n1 and j < n2:
                node1, node2 = nodes1[i], nodes2[j]
                label1, label2 = G1.nodes[node1].get('label', node1), G2.nodes[node2].get('label', node2)
                if label1 != label2:
                    cost = self.c_node_sub(label1, label2)
                    edit_path.append(GraphEditOperation(operation_type='node_substitution', cost=cost, details={'from': label1, 'to': label2}))
            elif i < n1 and j >= n2:
                label1 = G1.nodes[nodes1[i]].get('label', nodes1[i])
                edit_path.append(GraphEditOperation(operation_type='node_deletion', cost=self.c_node_del, details={'node': label1}))
            elif i >= n1 and j < n2:
                label2 = G2.nodes[nodes2[j]].get('label', nodes2[j])
                edit_path.append(GraphEditOperation(operation_type='node_insertion', cost=self.c_node_ins, details={'node': label2}))
        return edit_path
    
    def _compute_exact_ged(self, G1: nx.DiGraph, G2: nx.DiGraph) -> Tuple[float, List]:
        try:
            ged = nx.graph_edit_distance(
                G1, G2,
                node_subst_cost=lambda n1, n2: self.c_node_sub(n1.get('label', ''), n2.get('label', '')),
                node_del_cost=lambda n: self.c_node_del,
                node_ins_cost=lambda n: self.c_node_ins,
                edge_subst_cost=lambda e1, e2: self.c_edge_sub(e1.get('label', ''), e2.get('label', '')),
                edge_del_cost=lambda e: self.c_edge_del,
                edge_ins_cost=lambda e: self.c_edge_ins
            )
            return ged, []
        except Exception as e:
            print(f"Exact GED computation failed: {e}")
            return self._compute_approximate_ged(G1, G2)


class SemanticGraphEditDistance(GraphEditDistance):
    def __init__(self, use_embeddings: bool = True, embedding_model: str = 'paraphrase-multilingual-mpnet-base-v2'):
        self.use_embeddings = use_embeddings
        if use_embeddings:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
            print(f"Loading embedding model: {embedding_model}")
            self.model = SentenceTransformer(embedding_model)
            self.cosine_similarity = cosine_similarity
        
        super().__init__(
            node_insertion_cost=1.0, node_deletion_cost=1.0, node_substitution_cost_fn=self._semantic_node_cost,
            edge_insertion_cost=1.0, edge_deletion_cost=1.0, edge_substitution_cost_fn=self._semantic_edge_cost
        )
    
    def _semantic_node_cost(self, node1: str, node2: str) -> float:
        if node1 == node2: return 0.0
        if not self.use_embeddings: return self._default_node_substitution_cost(node1, node2)
        emb1, emb2 = self.model.encode([node1]), self.model.encode([node2])
        similarity = self.cosine_similarity(emb1, emb2)[0][0]
        return 1.0 - max(0.0, similarity)
    
    def _semantic_edge_cost(self, edge1: str, edge2: str) -> float:
        if edge1 == edge2: return 0.0
        if not self.use_embeddings: return self._default_edge_substitution_cost(edge1, edge2)
        emb1, emb2 = self.model.encode([edge1]), self.model.encode([edge2])
        similarity = self.cosine_similarity(emb1, emb2)[0][0]
        return 1.0 - max(0.0, similarity)


# ============================================================================
# BATCH GED EVALUATOR
# ============================================================================
class GEDEvaluator:
    def __init__(self, use_semantic: bool = True):
        if use_semantic:
            self.ged_calculator = SemanticGraphEditDistance(use_embeddings=True)
        else:
            self.ged_calculator = GraphEditDistance()
    
    def evaluate_from_csv(self, pred_csv: Path, gt_json: Path, target_col: str) -> Dict:
        loader = DataLoader(pred_csv, gt_json, target_col)
        data = loader.load_aligned_data(debug=True)
        
        print(f"\n{'='*70}")
        print(f"COMPUTING GED FOR: {target_col} ({data['num_samples']} SAMPLES)")
        print(f"{'='*70}\n")
        
        results = self.evaluate_batch(data['predictions'], data['ground_truths'], data['sample_ids'])
        return results
    
    def evaluate_batch(self, predictions: List[List[Tuple[str, str, str]]], 
                       ground_truths: List[List[Tuple[str, str, str]]], sample_ids) -> Dict:
        from tqdm import tqdm
        results = []
        for sample_id, pred, gold in tqdm(zip(sample_ids, predictions, ground_truths), total=len(sample_ids), desc="GED Progress"):
            try:
                result = self.ged_calculator.compute_ged(pred, gold, method='approximate')
                result['sample_id'] = sample_id
                results.append(result)
            except Exception as e:
                print(f"Error computing GED for sample {sample_id}: {e}")
                results.append({'sample_id': sample_id, 'ged': float('inf'), 'normalized_ged': 1.0, 'similarity': 0.0, 'error': str(e)})
        
        # valid_results = [r for r in results if r['ged'] != float('inf')]
        # ged_scores = [r['ged'] for r in valid_results]
        return {'individual_results': results}

def results_to_dataframe(results: Dict):
    rows = []
    for r in results["individual_results"]:
        rows.append({
            "sample_id": r.get("sample_id"),
            "ged": r.get("ged"),
            "normalized_ged": r.get("normalized_ged"),
            "ged_similarity": r.get("similarity"),
            "ged_num_operations": r.get("num_operations")
        })
    return pd.DataFrame(rows)


# ============================================================================
# MAIN ROUTINE
# ============================================================================
def main():
    # PRED_CSV_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_evaluated.csv"
    PRED_CSV_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_evaluated_llm.csv"
    GT_JSON_PATH = ROOT_DIR / "dataset" / "rdf" / "dataset_gt.json"
    
    if not PRED_CSV_PATH.exists() or not GT_JSON_PATH.exists():
        print(f"File not found.")
        return

    # scenarios = [
        # ("Base_ZeroShot", "eval_base_zeroshot"),
        # ("FineTuned_ZeroShot", "eval_finetuned_zeroshot"),
        # ("Base_OneShot", "eval_base_oneshot"),
        # ("FineTuned_OneShot", "eval_finetuned_oneshot")
    # ]

    scenarios = [
        # ("Zero-Shot", "eval_groq_zeroshot"),
        # ("One-Shot", "eval_groq_oneshot"),
        ("Framework", "eval_groq_framework")
    ]

    evaluator = GEDEvaluator(use_semantic=True)

    for target_col, eval_csv_name in scenarios:
        results = evaluator.evaluate_from_csv(PRED_CSV_PATH, GT_JSON_PATH, target_col)
        ged_df = results_to_dataframe(results)
        ged_df["sample_id"] = ged_df["sample_id"].astype(str)

        output_csv_path = OUTPUT_DIR / f"{eval_csv_name}_ged.csv"
        ged_df.to_csv(output_csv_path, index=False)

        print(f"GED Similarity ({target_col}): {ged_df['ged_similarity'].mean():.4f}\n")

if __name__ == "__main__":
    main()