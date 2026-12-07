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
class MarkdownGraphParser:

    def parse(self, markdown_text: str) -> Dict:
        nodes, edges = [], []

        sections = self._split_sections(markdown_text)

        if 'nodes' in sections:
            nodes = self._parse_nodes(sections['nodes'])

        if 'edges' in sections:
            edges = self._parse_edges(sections['edges'])

        node_map = {n.id: n.label for n in nodes}

        triples = [
            (
                node_map.get(e.source, e.source),
                e.label,
                node_map.get(e.target, e.target)
            )
            for e in edges
        ]

        return {
            "triples": triples,
            "nodes": [n.label for n in nodes],
            "edges": [e.label for e in edges]
        }

    def _split_sections(self, text: str) -> Dict[str, str]:
        sections = {}

        nodes_match = re.search(r'#\s*Nodes\s*(.*?)(?=#\s*Edges|$)', text, re.DOTALL | re.IGNORECASE)
        edges_match = re.search(r'#\s*Edges\s*(.*?)$', text, re.DOTALL | re.IGNORECASE)

        if nodes_match:
            sections['nodes'] = nodes_match.group(1).strip()

        if edges_match:
            sections['edges'] = edges_match.group(1).strip()

        return sections

    def _parse_nodes(self, text: str) -> List[Node]:
        blocks = re.split(r'###\s*Node ID:\s*', text)

        nodes = []
        for block in blocks:
            if not block.strip():
                continue

            lines = block.strip().split('\n')
            node_id = self._normalize_text(lines[0])

            label = re.search(r'\*\*Label\*\*:\s*(.+)', block)
            node_type = re.search(r'\*\*Type\*\*:\s*(.+)', block)

            nodes.append(Node(
                id=node_id,
                label=self._normalize_text(label.group(1)) if label else node_id,
                type=self._normalize_text(node_type.group(1)) if node_type else "entity"
            ))

        return nodes

    def _parse_edges(self, text: str) -> List[Edge]:
        blocks = re.split(r'(?=\*\*Source\*\*:)', text)

        edges = []
        for block in blocks:
            if not block.strip():
                continue

            s = re.search(r'\*\*Source\*\*:\s*(.+)', block)
            t = re.search(r'\*\*Target\*\*:\s*(.+)', block)
            l = re.search(r'\*\*Label\*\*:\s*(.+)', block)

            if s and t and l:
                edges.append(Edge(
                    source=self._normalize_text(s.group(1)),
                    target=self._normalize_text(t.group(1)),
                    label=self._normalize_text(l.group(1))
                ))

        return edges
    
    def _normalize_text(self, text: str) -> str:
        if not text:
            return text
        
        text = text.lower()
        text = text.replace('*', '')
        text = text.replace('\u202f', ' ')
        text = unicodedata.normalize('NFKC', text)
        text = text.strip()
        
        return text
