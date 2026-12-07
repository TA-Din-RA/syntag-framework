from typing import List, Dict
import re
from dataclasses import dataclass
import unicodedata

# =========================
# DATA STRUCTURE
# =========================
@dataclass
class Node:
    id: str
    label: str
    type: str

@dataclass
class Edge:
    source: str
    target: str
    label: str

# =========================
# PARSER
# =========================
class TurtleGraphParser:
    """
    Parser untuk mengekstrak triples dari format RDF/Turtle.
    Disesuaikan agar serasi dengan arsitektur Node & Edge dari evaluator utama.
    """

    def parse(self, turtle_text: str) -> Dict:
        triples = []
        nodes_dict = {}
        edges_list = []

        if not isinstance(turtle_text, str) or not turtle_text.strip():
            return {"triples": [], "nodes": [], "edges": []}

        clean_text = turtle_text.strip()
        if "```" in clean_text:
            blocks = clean_text.split("```")
            for block in blocks:
                if ":" in block and ("." in block or ";" in block):
                    clean_text = block.replace("turtle", "").replace("rdf", "").strip()
                    break

        lines = clean_text.split("\n")
        current_subject = None

        triple_pattern = re.compile(r"([a-zA-Z0-9_]*:\w+)\s+([a-zA-Z0-9_]*:\w+)\s+(?:([a-zA-Z0-9_]*:\w+)|'([^']*)'|\"([^\"]*)\")")
        
        predicate_object_pattern = re.compile(r"^\s*(?:;\s*)?([a-zA-Z0-9_]*:\w+)\s+(?:([a-zA-Z0-9_]*:\w+)|'([^']*)'|\"([^\"]*)\")")

        for line in lines:
            line_clean = line.strip()
            if line_clean.startswith("@prefix") or line_clean.startswith("#") or not line_clean:
                continue

            match_triple = triple_pattern.search(line_clean)
            if match_triple:
                subj_raw = match_triple.group(1)
                pred_raw = match_triple.group(2)
                obj_raw = match_triple.group(3) or match_triple.group(4) or match_triple.group(5)
                
                subj = self._normalize_text(subj_raw)
                pred = self._normalize_text(pred_raw)
                obj = self._normalize_text(obj_raw)
                
                current_subject = subj
                triples.append((subj, pred, obj))
                
                if subj not in nodes_dict:
                    nodes_dict[subj] = Node(id=subj, label=subj, type="Entity")
                if obj not in nodes_dict:
                    nodes_dict[obj] = Node(id=obj, label=obj, type="Entity")
                    
                edges_list.append(Edge(source=subj, target=obj, label=pred))
                continue

            match_po = predicate_object_pattern.search(line_clean)
            if match_po and current_subject:
                pred_raw = match_po.group(1)
                obj_raw = match_po.group(2) or match_po.group(3) or match_po.group(4)
                
                pred = self._normalize_text(pred_raw)
                obj = self._normalize_text(obj_raw)
                
                triples.append((current_subject, pred, obj))
                
                if obj not in nodes_dict:
                    nodes_dict[obj] = Node(id=obj, label=obj, type="Entity")
                    
                edges_list.append(Edge(source=current_subject, target=obj, label=pred))

        return {
            "triples": triples,
            "nodes": [n.label for n in nodes_dict.values()],
            "edges": [e.label for e in edges_list]
        }

    def _normalize_text(self, text: str) -> str:
        if not text:
            return text
        
        text = text.lower()
        text = text.replace('*', '')
        text = text.replace('_', ' ')
        text = text.replace('\u202f', ' ')
        text = unicodedata.normalize('NFKC', text)
        text = text.strip()
        
        return text