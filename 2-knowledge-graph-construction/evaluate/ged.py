import json
import pandas as pd
from pathlib import Path
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass
import networkx as nx
from scipy.optimize import linear_sum_assignment
from parser import MarkdownGraphParser
from pathlib import Path
import logging

class DataLoader:

    def __init__(self, root_dir: Path, data_type: str):

        self.root_dir = Path(root_dir)

        self.prediction_path = (
            self.root_dir / f"{data_type}/markdown_dataset/markdown_{data_type}.json"
        )

        self.ground_truth_path = (
            self.root_dir / f"evaluate/ground_truth/{data_type}_gt.json"
        )

        self.parser = MarkdownGraphParser()

    def align_predictions_and_ground_truth(
        self,
        debug: bool = False
    ) -> List[Tuple[List[Tuple], List[Tuple]]]:
        
        with open(self.prediction_path, 'r', encoding='utf-8') as f:
            predictions = json.load(f)

        with open(self.ground_truth_path, 'r', encoding='utf-8') as f:
            ground_truths = json.load(f)

        pred_by_id = {
            str(item.get("id")): item
            for item in predictions
        }

        aligned_pairs = []

        for i in range(len(ground_truths)):

            gt_item = ground_truths[i]
            gt_id = str(gt_item.get("id"))

            pred_item = pred_by_id[gt_id]

            parsed_gt_item = self.parser.parse(gt_item['text'])
            gt_triples = parsed_gt_item["triples"]

            parsed_pred_item = self.parser.parse(pred_item['text'])
            pred_triples = parsed_pred_item["triples"]
            
            aligned_pairs.append({
                "sample_id": gt_id,
                "prediction": pred_triples,
                "ground_truth": gt_triples
            })

        return aligned_pairs

    def load_aligned_data(
        self,
        debug: bool = False
    ) -> Dict:

        aligned_pairs = self.align_predictions_and_ground_truth(
            debug=debug
        )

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
    
@dataclass
class GraphEditOperation:
    """Representasi operasi edit pada graph"""
    operation_type: str
    cost: float
    details: Dict
    
    def __repr__(self):
        return f"{self.operation_type}: cost={self.cost:.3f}, {self.details}"


class GraphEditDistance:
    """
    Graph Edit Distance calculator untuk evaluasi IE results
    """
    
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
        """Default node substitution cost based on string similarity"""
        from difflib import SequenceMatcher
        
        if node1 == node2:
            return 0.0
        
        similarity = SequenceMatcher(None, node1.lower(), node2.lower()).ratio()
        return 1.0 - similarity
    
    def _default_edge_substitution_cost(self, edge1_label: str, edge2_label: str) -> float:
        """Default edge substitution cost based on string similarity"""
        from difflib import SequenceMatcher
        
        if edge1_label == edge2_label:
            return 0.0
        
        similarity = SequenceMatcher(None, edge1_label.lower(), edge2_label.lower()).ratio()
        return 1.0 - similarity
    
    def triples_to_graph(self, triples: List[Tuple[str, str, str]]) -> nx.DiGraph:
        """Convert list of triples to NetworkX directed graph"""
        G = nx.DiGraph()
        
        for subj, rel, obj in triples:
            G.add_node(subj, label=subj)
            G.add_node(obj, label=obj)
            G.add_edge(subj, obj, label=rel)
        
        return G
    
    def compute_ged(self, 
                    pred_triples: List[Tuple[str, str, str]], 
                    gold_triples: List[Tuple[str, str, str]],
                    method: str = 'approximate') -> Dict:
        """Compute Graph Edit Distance"""
        
        # Handle empty inputs
        if not pred_triples and not gold_triples:
            return {
                'ged': 0.0,
                'normalized_ged': 0.0,
                'similarity': 1.0,
                'edit_operations': [],
                'num_operations': 0,
                'pred_nodes': 0,
                'pred_edges': 0,
                'gold_nodes': 0,
                'gold_edges': 0
            }
        
        if not pred_triples:
            G_gold = self.triples_to_graph(gold_triples)
            return {
                'ged': G_gold.number_of_nodes() + G_gold.number_of_edges(),
                'normalized_ged': 1.0,
                'similarity': 0.0,
                'edit_operations': [],
                'num_operations': G_gold.number_of_nodes() + G_gold.number_of_edges(),
                'pred_nodes': 0,
                'pred_edges': 0,
                'gold_nodes': G_gold.number_of_nodes(),
                'gold_edges': G_gold.number_of_edges()
            }
        
        if not gold_triples:
            G_pred = self.triples_to_graph(pred_triples)
            return {
                'ged': G_pred.number_of_nodes() + G_pred.number_of_edges(),
                'normalized_ged': 1.0,
                'similarity': 0.0,
                'edit_operations': [],
                'num_operations': G_pred.number_of_nodes() + G_pred.number_of_edges(),
                'pred_nodes': G_pred.number_of_nodes(),
                'pred_edges': G_pred.number_of_edges(),
                'gold_nodes': 0,
                'gold_edges': 0
            }
        
        # Convert to graphs
        G_pred = self.triples_to_graph(pred_triples)
        G_gold = self.triples_to_graph(gold_triples)
        
        if method == 'exact':
            ged, edit_path = self._compute_exact_ged(G_pred, G_gold)
        else:
            ged, edit_path = self._compute_approximate_ged(G_pred, G_gold)
        
        # Normalize GED
        max_nodes = max(G_pred.number_of_nodes(), G_gold.number_of_nodes())
        max_edges = max(G_pred.number_of_edges(), G_gold.number_of_edges())
        max_ged = (max_nodes * max(self.c_node_ins, self.c_node_del) + 
                   max_edges * max(self.c_edge_ins, self.c_edge_del))
        
        normalized_ged = ged / max_ged if max_ged > 0 else 0.0
        similarity = 1.0 - normalized_ged
        
        return {
            'ged': ged,
            'normalized_ged': normalized_ged,
            'similarity': similarity,
            'edit_operations': edit_path,
            'num_operations': len(edit_path),
            'pred_nodes': G_pred.number_of_nodes(),
            'pred_edges': G_pred.number_of_edges(),
            'gold_nodes': G_gold.number_of_nodes(),
            'gold_edges': G_gold.number_of_edges()
        }
    
    def _compute_approximate_ged(self, G1: nx.DiGraph, G2: nx.DiGraph) -> Tuple[float, List]:
        """Approximate GED using bipartite matching"""
        nodes1 = list(G1.nodes())
        nodes2 = list(G2.nodes())
        
        n1 = len(nodes1)
        n2 = len(nodes2)
        
        max_n = max(n1, n2)
        cost_matrix = np.full((max_n, max_n), float('inf'))
        
        # Fill cost matrix
        for i, node1 in enumerate(nodes1):
            for j, node2 in enumerate(nodes2):
                node_cost = self.c_node_sub(
                    G1.nodes[node1].get('label', node1),
                    G2.nodes[node2].get('label', node2)
                )
                
                edge_cost = self._edge_difference_cost(G1, G2, node1, node2)
                cost_matrix[i, j] = node_cost + edge_cost
        
        # Add deletion costs
        for i in range(n1):
            for j in range(n2, max_n):
                cost_matrix[i, j] = self.c_node_del
        
        # Add insertion costs
        for i in range(n1, max_n):
            for j in range(n2):
                cost_matrix[i, j] = self.c_node_ins
        
        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        total_cost = cost_matrix[row_ind, col_ind].sum()
        
        edit_path = self._build_edit_path(G1, G2, nodes1, nodes2, row_ind, col_ind)
        
        return total_cost, edit_path
    
    def _edge_difference_cost(self, G1: nx.DiGraph, G2: nx.DiGraph, 
                             node1: str, node2: str) -> float:
        """Compute cost untuk edge differences"""
        edges1_out = list(G1.out_edges(node1, data=True))
        edges1_in = list(G1.in_edges(node1, data=True))
        
        edges2_out = list(G2.out_edges(node2, data=True))
        edges2_in = list(G2.in_edges(node2, data=True))
        
        cost = 0.0
        cost += abs(len(edges1_out) - len(edges2_out)) * self.c_edge_ins
        cost += abs(len(edges1_in) - len(edges2_in)) * self.c_edge_ins
        
        return cost
    
    def _build_edit_path(self, G1: nx.DiGraph, G2: nx.DiGraph,
                        nodes1: List, nodes2: List,
                        row_ind: np.ndarray, col_ind: np.ndarray) -> List[GraphEditOperation]:
        """Build list of edit operations"""
        edit_path = []
        
        n1 = len(nodes1)
        n2 = len(nodes2)
        
        for i, j in zip(row_ind, col_ind):
            if i < n1 and j < n2:
                node1 = nodes1[i]
                node2 = nodes2[j]
                
                label1 = G1.nodes[node1].get('label', node1)
                label2 = G2.nodes[node2].get('label', node2)
                
                if label1 != label2:
                    cost = self.c_node_sub(label1, label2)
                    edit_path.append(GraphEditOperation(
                        operation_type='node_substitution',
                        cost=cost,
                        details={'from': label1, 'to': label2}
                    ))
            
            elif i < n1 and j >= n2:
                node1 = nodes1[i]
                label1 = G1.nodes[node1].get('label', node1)
                
                edit_path.append(GraphEditOperation(
                    operation_type='node_deletion',
                    cost=self.c_node_del,
                    details={'node': label1}
                ))
            
            elif i >= n1 and j < n2:
                node2 = nodes2[j]
                label2 = G2.nodes[node2].get('label', node2)
                
                edit_path.append(GraphEditOperation(
                    operation_type='node_insertion',
                    cost=self.c_node_ins,
                    details={'node': label2}
                ))
        
        return edit_path
    
    def _compute_exact_ged(self, G1: nx.DiGraph, G2: nx.DiGraph) -> Tuple[float, List]:
        """Exact GED using NetworkX (slow for large graphs)"""
        try:
            ged = nx.graph_edit_distance(
                G1, G2,
                node_subst_cost=lambda n1, n2: self.c_node_sub(
                    n1.get('label', ''), n2.get('label', '')
                ),
                node_del_cost=lambda n: self.c_node_del,
                node_ins_cost=lambda n: self.c_node_ins,
                edge_subst_cost=lambda e1, e2: self.c_edge_sub(
                    e1.get('label', ''), e2.get('label', '')
                ),
                edge_del_cost=lambda e: self.c_edge_del,
                edge_ins_cost=lambda e: self.c_edge_ins
            )
            
            return ged, []
        
        except Exception as e:
            print(f"Exact GED computation failed: {e}")
            print("Falling back to approximate method")
            return self._compute_approximate_ged(G1, G2)


# ============================================================================
# SEMANTIC-AWARE GED
# ============================================================================

class SemanticGraphEditDistance(GraphEditDistance):
    
    def __init__(self, 
                 use_embeddings: bool = True,
                 embedding_model: str = 'paraphrase-multilingual-mpnet-base-v2'):
        
        self.use_embeddings = use_embeddings
        
        if use_embeddings:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
            
            print(f"Loading embedding model: {embedding_model}")
            self.model = SentenceTransformer(embedding_model)
            self.cosine_similarity = cosine_similarity
        
        super().__init__(
            node_insertion_cost=1.0,
            node_deletion_cost=1.0,
            node_substitution_cost_fn=self._semantic_node_cost,
            edge_insertion_cost=1.0,
            edge_deletion_cost=1.0,
            edge_substitution_cost_fn=self._semantic_edge_cost
        )
    
    def _semantic_node_cost(self, node1: str, node2: str) -> float:
        """Semantic node substitution cost"""
        if node1 == node2:
            return 0.0
        
        if not self.use_embeddings:
            return self._default_node_substitution_cost(node1, node2)
        
        emb1 = self.model.encode([node1])
        emb2 = self.model.encode([node2])
        
        similarity = self.cosine_similarity(emb1, emb2)[0][0]
        cost = 1.0 - max(0.0, similarity)
        
        return cost
    
    def _semantic_edge_cost(self, edge1: str, edge2: str) -> float:
        """Semantic edge substitution cost"""
        if edge1 == edge2:
            return 0.0
        
        if not self.use_embeddings:
            return self._default_edge_substitution_cost(edge1, edge2)
        
        emb1 = self.model.encode([edge1])
        emb2 = self.model.encode([edge2])
        
        similarity = self.cosine_similarity(emb1, emb2)[0][0]
        cost = 1.0 - max(0.0, similarity)
        
        return cost


# ============================================================================
# BATCH GED EVALUATOR WITH FILE I/O
# ============================================================================

class GEDEvaluator:
    """Batch evaluator menggunakan GED dengan file I/O support"""
    
    def __init__(self, use_semantic: bool = True):
        if use_semantic:
            self.ged_calculator = SemanticGraphEditDistance(use_embeddings=True)
        else:
            self.ged_calculator = GraphEditDistance()
    
    def evaluate_from_files(self, root_dir: Path, data_type: str, log_path: Path = None) -> Dict:
        """
        Evaluate predictions dari file
        
        Args:
            root_dir: Root directory
            
        Returns:
            Evaluation results
        """
        # Load data
        loader = DataLoader(root_dir, data_type)
        data = loader.load_aligned_data(debug=True)
        
        print(f"\n{'='*70}")
        print(f"EVALUATING {data['num_samples']} SAMPLES")
        print(f"{'='*70}\n")
        
        # Evaluate
        results = self.evaluate_batch(
            data['predictions'], 
            data['ground_truths'],
            data['sample_ids'],
            log_path=log_path
        )
        
        return results
    
    def evaluate_batch(
        self,
        predictions: List[List[Tuple[str, str, str]]],
        ground_truths: List[List[Tuple[str, str, str]]],
        sample_ids,
        log_path: Path = None
    ) -> Dict:
        """Evaluate batch of predictions using GED"""

        from tqdm import tqdm

        # setup logger
        logger = None

        if log_path is not None:

            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)

            logger = logging.getLogger(f"GED_{log_path.stem}")

            if logger.hasHandlers():
                logger.handlers.clear()

            logger.setLevel(logging.INFO)

            file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
            formatter = logging.Formatter("%(message)s")
            file_handler.setFormatter(formatter)

            logger.addHandler(file_handler)

        results = []

        for sample_id, pred, gold in tqdm(
            zip(sample_ids, predictions, ground_truths),
            total=len(sample_ids),
            desc="Computing GED"
        ):

            try:

                result = self.ged_calculator.compute_ged(
                    pred,
                    gold,
                    method='approximate'
                )

                result['sample_id'] = sample_id
                results.append(result)

                # =========================
                # LOG PER SAMPLE
                # =========================
                if logger:

                    logger.info("=" * 80)
                    logger.info(f"SAMPLE ID : {sample_id}")

                    logger.info("\n[PREDICTION TRIPLES]")
                    for triple in pred:
                        logger.info(f"  {triple}")

                    logger.info("\n[GROUND TRUTH TRIPLES]")
                    for triple in gold:
                        logger.info(f"  {triple}")

                    logger.info("\n[RESULT]")
                    logger.info(f"GED              : {result['ged']:.4f}")
                    logger.info(f"Normalized GED   : {result['normalized_ged']:.4f}")
                    logger.info(f"Similarity       : {result['similarity']:.4f}")
                    logger.info(f"Num Operations   : {result['num_operations']}")

                    logger.info("\n[EDIT OPERATIONS]")
                    if result['edit_operations']:
                        for op in result['edit_operations']:
                            logger.info(f"  {op}")
                    else:
                        logger.info("  No edit operations")

                    logger.info("\n")

            except Exception as e:

                print(f"Error computing GED for sample {sample_id}: {e}")

                results.append({
                    'sample_id': sample_id,
                    'ged': float('inf'),
                    'normalized_ged': 1.0,
                    'similarity': 0.0,
                    'error': str(e)
                })

                if logger:
                    logger.info("=" * 80)
                    logger.info(f"SAMPLE ID : {sample_id}")
                    logger.info(f"ERROR      : {str(e)}")
                    logger.info("\n")

        # Aggregate statistics
        valid_results = [r for r in results if r['ged'] != float('inf')]

        ged_scores = [r['ged'] for r in valid_results]
        normalized_ged_scores = [r['normalized_ged'] for r in results]
        similarity_scores = [r['similarity'] for r in results]

        return {
            'mean_ged': np.mean(ged_scores) if ged_scores else float('inf'),
            'std_ged': np.std(ged_scores) if ged_scores else 0.0,
            'median_ged': np.median(ged_scores) if ged_scores else float('inf'),
            'mean_normalized_ged': np.mean(normalized_ged_scores),
            'std_normalized_ged': np.std(normalized_ged_scores),
            'mean_similarity': np.mean(similarity_scores),
            'std_similarity': np.std(similarity_scores),
            'median_similarity': np.median(similarity_scores),
            'min_similarity': np.min(similarity_scores),
            'max_similarity': np.max(similarity_scores),
            'num_samples': len(results),
            'num_valid': len(valid_results),
            'num_errors': len(results) - len(valid_results),
            'individual_results': results
        }    
    def save_results(self, results: Dict, output_path: Path):
        """
        Save evaluation results to JSON
        
        Args:
            results: Evaluation results dict
            output_path: Path to save results
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for JSON (remove non-serializable objects)
        save_data = {
            'summary': {
                'mean_ged': results['mean_ged'],
                'std_ged': results['std_ged'],
                'median_ged': results['median_ged'],
                'mean_normalized_ged': results['mean_normalized_ged'],
                'std_normalized_ged': results['std_normalized_ged'],
                'mean_similarity': results['mean_similarity'],
                'std_similarity': results['std_similarity'],
                'median_similarity': results['median_similarity'],
                'min_similarity': results['min_similarity'],
                'max_similarity': results['max_similarity'],
                'num_samples': results['num_samples'],
                'num_valid': results['num_valid'],
                'num_errors': results['num_errors']
            },
            'individual_results': []
        }
        
        # Add individual results (without edit_operations for size)
        for r in results['individual_results']:
            save_data['individual_results'].append({
                'sample_id': r.get('sample_id'),
                'ged': r.get('ged'),
                'normalized_ged': r.get('normalized_ged'),
                'similarity': r.get('similarity'),
                'num_operations': r.get('num_operations', 0),
                'pred_nodes': r.get('pred_nodes', 0),
                'pred_edges': r.get('pred_edges', 0),
                'gold_nodes': r.get('gold_nodes', 0),
                'gold_edges': r.get('gold_edges', 0),
                'error': r.get('error')
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Results saved to: {output_path}")

def results_to_dataframe(results: Dict):

    rows = []

    for r in results["individual_results"]:

        rows.append({
            "sample_id": r.get("sample_id"),
            "ged": r.get("ged"),
            "normalized_ged": r.get("normalized_ged"),
            "similarity": r.get("similarity"),
            "num_operations": r.get("num_operations"),
            "pred_nodes": r.get("pred_nodes"),
            "pred_edges": r.get("pred_edges"),
            "gold_nodes": r.get("gold_nodes"),
            "gold_edges": r.get("gold_edges"),
            "error": r.get("error")
        })

    return pd.DataFrame(rows)

def evaluate_ged(root_dir: Path, data_type: str, use_semantic: bool = True, save_results: bool = True):
    evaluator = GEDEvaluator(use_semantic=use_semantic)
    log_path = (
        root_dir /
        f"evaluate/result/logs/{data_type}_ged.log"
    )
    results = evaluator.evaluate_from_files(
        root_dir,
        data_type,
        log_path
    )


    if save_results:
        output_path = (
            root_dir /
            f"evaluate/result/{data_type}_ged_results.json"
        )

        evaluator.save_results(results,output_path)
    return results

if __name__ == "__main__":

    data_types = ['abstrak', 'tweet', 'berita']

    ROOT_DIR = Path(__file__).resolve().parent.parent
    OUTPUT_DIR = ROOT_DIR / "evaluate" / "result"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for data_type in data_types:

        results = evaluate_ged(
            root_dir=ROOT_DIR,
            data_type=data_type,
            use_semantic=True,
            save_results=True
        )

        ged_df = results_to_dataframe(results)
        ged_df.to_csv(OUTPUT_DIR / f"{data_type}_ged.csv",index=False)
        