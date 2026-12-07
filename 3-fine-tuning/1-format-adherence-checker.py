import os
import pandas as pd
from rdflib import Graph

def validate_rdf_syntax(text_content: str) -> bool:
    """
    Validates if a given string conforms to proper RDF/Turtle syntax.
    Returns True if parsing succeeds, False otherwise.
    """
    if not isinstance(text_content, str) or not text_content.strip():
        return False
        
    rdf_graph = Graph()
    clean_text = text_content.strip()

    if "```" in clean_text:
        blocks = clean_text.split("```")
        for block in blocks:
            if ":" in block and ("." in block or ";" in block):
                clean_text = block.replace("turtle", "").replace("rdf", "").strip()
                break
                
    try:
        rdf_graph.parse(data=clean_text, format="turtle")
        return True
    except Exception:
        return False

def evaluate_pipeline_adherence(file_path: str, target_columns: list):
    """
    Computes the syntax format adherence rate for specified model output columns.
    """
    df = pd.read_csv(file_path)
    total_records = len(df)
    
    evaluation_metrics = {}
    
    print(f"=== Quantitative Evaluation: Syntax Format Adherence (N = {total_records}) ===")
    
    for col in target_columns:
        if col not in df.columns:
            print(f"⚠️ Column '{col}' not found in the dataset. Skipping...")
            continue

        parsing_results = df[col].apply(validate_rdf_syntax)
        successful_parses = parsing_results.sum()
        failed_parses = total_records - successful_parses
        adherence_rate = (successful_parses / total_records) * 100
        
        evaluation_metrics[col] = {
            "Valid Graphs": successful_parses,
            "Invalid Graphs": failed_parses,
            "Adherence Rate (%)": round(adherence_rate, 2)
        }
        print(f"✔ Evaluation for '{col}' completed.")
        
    metrics_df = pd.DataFrame(evaluation_metrics).T
    return metrics_df

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    local_csv_path = os.path.join(script_dir, "dataset_evaluated_llm.csv")

    evaluation_columns = ["Zero-Shot", "One-Shot", "Framework"]

    if os.path.exists(local_csv_path):
        summary_table = evaluate_pipeline_adherence(local_csv_path, evaluation_columns)
        print("\n=== SYNTAX FORMAT ADHERENCE METRICS ===")
        print(summary_table)
    else:
        print(f"File not found at: {local_csv_path}")