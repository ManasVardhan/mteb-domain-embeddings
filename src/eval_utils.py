"""
Evaluation utilities for MTEB benchmarking.

Handles:
- Running MTEB evaluation on specific tasks
- Comparing baseline vs fine-tuned model scores
- Generating results tables
- Preparing model card metadata for HuggingFace Hub submission
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# MTEB Evaluation
# ---------------------------------------------------------------------------

# Target medical/scientific retrieval tasks on MTEB
MEDICAL_RETRIEVAL_TASKS = [
    "NFCorpus",
    "SciFact",
    "TRECCOVID",
    "SCIDOCS",
]

# Additional general retrieval tasks for regression checking
GENERAL_RETRIEVAL_TASKS = [
    "NQ",
    "FiQA2018",
    "ArguAna",
    "QuoraRetrieval",
]

# Domain-specific benchmarks
DOMAIN_BENCHMARKS = {
    "medical": {
        "primary": ["NFCorpus", "SciFact", "TRECCOVID"],
        "secondary": ["SCIDOCS"],
        "regression": ["NQ", "FiQA2018"],
    },
    "scientific": {
        "primary": ["SCIDOCS", "SciFact"],
        "secondary": ["NFCorpus", "TRECCOVID"],
        "regression": ["NQ", "FiQA2018"],
    },
    "legal": {
        "primary": ["LegalBenchRetrieval"],
        "secondary": [],
        "regression": ["NQ", "FiQA2018"],
    },
    "code": {
        "primary": ["CQADupstackRetrieval"],
        "secondary": [],
        "regression": ["NQ", "FiQA2018"],
    },
}


def get_evaluation_tasks(domain: str = "medical", include_regression: bool = True) -> list[str]:
    """Get the list of MTEB tasks to evaluate for a given domain."""
    benchmark = DOMAIN_BENCHMARKS.get(domain, DOMAIN_BENCHMARKS["medical"])
    tasks = benchmark["primary"] + benchmark["secondary"]
    if include_regression:
        tasks += benchmark["regression"]
    return tasks


def run_mteb_evaluation(
    model_name_or_path: str,
    tasks: Optional[list[str]] = None,
    domain: str = "medical",
    output_folder: str = "./results",
    batch_size: int = 64,
    trust_remote_code: bool = True,
) -> dict:
    """
    Run MTEB evaluation on specified tasks.

    Args:
        model_name_or_path: HuggingFace model name or local path
        tasks: List of MTEB task names. If None, uses domain defaults.
        domain: Domain for default task selection
        output_folder: Where to save results
        batch_size: Encoding batch size
        trust_remote_code: Whether to trust remote code

    Returns:
        Dict mapping task names to their results
    """
    import mteb
    from sentence_transformers import SentenceTransformer

    if tasks is None:
        tasks = get_evaluation_tasks(domain)

    print(f"Loading model: {model_name_or_path}")
    model = mteb.get_model(model_name_or_path)

    # Resolve task objects
    print(f"Running evaluation on {len(tasks)} tasks: {tasks}")
    task_objects = mteb.get_tasks(tasks=tasks)

    results = {}
    for task_obj in task_objects:
        task_name = task_obj.metadata.name if hasattr(task_obj, 'metadata') else str(task_obj)
        print(f"\nEvaluating: {task_name}")
        start_time = time.time()

        try:
            task_results = mteb.evaluate(
                model,
                tasks=[task_obj],
                output_folder=output_folder,
            )

            elapsed = time.time() - start_time
            print(f"  Completed in {elapsed:.1f}s")

            # Parse results
            if task_results:
                results[task_name] = task_results[0]
        except Exception as e:
            print(f"  Error evaluating {task_name}: {e}")
            results[task_name] = {"error": str(e)}

    return results


def extract_main_score(result) -> Optional[float]:
    """
    Extract the main score from an MTEB result object.

    For retrieval tasks, this is typically NDCG@10.
    """
    try:
        # MTEB result objects have different structures depending on version
        if hasattr(result, 'scores'):
            scores = result.scores
            if isinstance(scores, dict):
                # Look for test split
                for split in ['test', 'dev', 'validation']:
                    if split in scores:
                        split_scores = scores[split]
                        if isinstance(split_scores, list) and len(split_scores) > 0:
                            score_dict = split_scores[0]
                            # Try common metric names
                            for metric in ['ndcg_at_10', 'main_score', 'accuracy', 'cos_sim_spearman']:
                                if metric in score_dict:
                                    return score_dict[metric]
        # Try dict access
        if isinstance(result, dict):
            for key in ['ndcg_at_10', 'main_score', 'accuracy']:
                if key in result:
                    return result[key]
            # Nested structure
            for split in ['test', 'dev']:
                if split in result:
                    split_data = result[split]
                    if isinstance(split_data, dict):
                        for metric in ['ndcg_at_10', 'main_score']:
                            if metric in split_data:
                                return split_data[metric]
    except Exception as e:
        print(f"Error extracting score: {e}")

    return None


def load_results_from_folder(results_folder: str) -> dict:
    """Load saved MTEB results from an output folder."""
    results = {}
    results_path = Path(results_folder)

    if not results_path.exists():
        print(f"Results folder not found: {results_folder}")
        return results

    # Walk through the results directory
    for json_file in results_path.rglob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            task_name = json_file.stem
            results[task_name] = data
        except Exception as e:
            print(f"Error loading {json_file}: {e}")

    return results


# ---------------------------------------------------------------------------
# Comparison and Reporting
# ---------------------------------------------------------------------------

def compare_results(
    baseline_results: dict,
    finetuned_results: dict,
    task_names: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Compare baseline and fine-tuned model results.

    Args:
        baseline_results: Dict of task_name -> result for baseline model
        finetuned_results: Dict of task_name -> result for fine-tuned model
        task_names: Specific tasks to compare. If None, uses all available.

    Returns:
        DataFrame with comparison results
    """
    if task_names is None:
        task_names = sorted(set(list(baseline_results.keys()) + list(finetuned_results.keys())))

    rows = []
    for task in task_names:
        baseline_score = None
        finetuned_score = None

        if task in baseline_results:
            baseline_score = extract_main_score(baseline_results[task])
        if task in finetuned_results:
            finetuned_score = extract_main_score(finetuned_results[task])

        delta = None
        if baseline_score is not None and finetuned_score is not None:
            delta = finetuned_score - baseline_score

        rows.append({
            "Task": task,
            "Baseline": f"{baseline_score:.4f}" if baseline_score is not None else "N/A",
            "Fine-tuned": f"{finetuned_score:.4f}" if finetuned_score is not None else "N/A",
            "Delta": f"{delta:+.4f}" if delta is not None else "N/A",
            "Improved": "Yes" if delta is not None and delta > 0 else ("No" if delta is not None else "N/A"),
        })

    df = pd.DataFrame(rows)
    return df


def generate_results_table(
    baseline_results: dict,
    finetuned_results: dict,
    domain: str = "medical",
    model_name: str = "custom-domain-embed",
) -> str:
    """Generate a markdown results table for README."""
    tasks = get_evaluation_tasks(domain)
    df = compare_results(baseline_results, finetuned_results, tasks)

    lines = [
        f"## Results: {domain.title()} Domain Embedding Model",
        "",
        f"**Model**: {model_name}",
        "",
        "| Task | Baseline | Fine-tuned | Delta |",
        "|------|----------|------------|-------|",
    ]

    for _, row in df.iterrows():
        lines.append(f"| {row['Task']} | {row['Baseline']} | {row['Fine-tuned']} | {row['Delta']} |")

    lines.append("")

    # Summary statistics
    deltas = []
    for _, row in df.iterrows():
        if row["Delta"] != "N/A":
            deltas.append(float(row["Delta"]))

    if deltas:
        avg_delta = np.mean(deltas)
        max_delta = max(deltas)
        min_delta = min(deltas)
        improved_count = sum(1 for d in deltas if d > 0)

        lines.extend([
            f"**Summary**: {improved_count}/{len(deltas)} tasks improved",
            f"- Average delta: {avg_delta:+.4f}",
            f"- Best improvement: {max_delta:+.4f}",
            f"- Worst regression: {min_delta:+.4f}",
        ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HuggingFace Hub Submission
# ---------------------------------------------------------------------------

def generate_model_card(
    model_name: str,
    base_model: str,
    domain: str,
    results: dict,
    training_details: Optional[dict] = None,
) -> str:
    """
    Generate a model card (README.md) for HuggingFace Hub.

    Includes MTEB results metadata in YAML front matter.
    """
    # Build YAML metadata for MTEB leaderboard
    yaml_results = []
    for task_name, result in results.items():
        score = extract_main_score(result)
        if score is not None:
            yaml_results.append({
                "task": {"type": "Retrieval"},
                "dataset": {
                    "type": f"mteb/{task_name.lower()}",
                    "name": f"MTEB {task_name}",
                    "config": "default",
                    "split": "test",
                },
                "metrics": [
                    {"type": "ndcg_at_10", "value": round(score, 5)},
                ],
            })

    # YAML front matter
    import yaml
    yaml_block = yaml.dump({
        "tags": ["mteb", "sentence-transformers", domain, "retrieval", "embedding"],
        "model-index": [{
            "name": model_name,
            "results": yaml_results,
        }],
    }, default_flow_style=False, sort_keys=False)

    # Training details
    train_info = ""
    if training_details:
        train_info = f"""
## Training Details

- **Base Model**: {training_details.get('base_model', base_model)}
- **Domain**: {training_details.get('domain', domain)}
- **Training Data**: {training_details.get('num_examples', 'N/A')} synthetic query-document pairs
- **Hard Negatives**: {training_details.get('num_negatives', 'N/A')} per query (BM25 + embedding)
- **Loss**: InfoNCE with temperature {training_details.get('temperature', 0.02)}
- **Epochs**: {training_details.get('num_epochs', 'N/A')}
- **Batch Size**: {training_details.get('batch_size', 'N/A')} (effective: {training_details.get('effective_batch_size', 'N/A')})
- **Learning Rate**: {training_details.get('learning_rate', 'N/A')}
- **GPU**: {training_details.get('gpu', 'NVIDIA T4 (Google Colab)')}
"""

    card = f"""---
{yaml_block}---

# {model_name}

A {domain}-specialized text embedding model fine-tuned for retrieval tasks.

## Model Description

This model is fine-tuned from [{base_model}](https://huggingface.co/{base_model}) on {domain} domain data using:
- Synthetic query-document pair generation
- Hard negative mining (BM25 + embedding similarity)
- Contrastive learning with InfoNCE loss

The approach follows NVIDIA's NV-Embed recipe (ICLR 2025 Spotlight).

## Usage

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{model_name}")

queries = ["What are the symptoms of diabetes?"]
documents = ["Diabetes mellitus is a metabolic disease..."]

query_embeddings = model.encode(queries)
doc_embeddings = model.encode(documents)
```
{train_info}
## Citation

```bibtex
@misc{{vardhan2025{domain}embed,
  author = {{Manas Vardhan}},
  title = {{{model_name}: Domain-Specific Embedding Model}},
  year = {{2025}},
  publisher = {{HuggingFace}},
  url = {{https://huggingface.co/{model_name}}}
}}
```
"""
    return card


def push_model_to_hub(
    model_path: str,
    repo_name: str,
    model_card: str,
    token: Optional[str] = None,
) -> str:
    """
    Push a fine-tuned model to HuggingFace Hub.

    Args:
        model_path: Local path to the model
        repo_name: HuggingFace repo name (e.g., 'username/model-name')
        model_card: Model card content (README.md)
        token: HuggingFace token

    Returns:
        URL of the uploaded model
    """
    from huggingface_hub import HfApi, create_repo

    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("Set HF_TOKEN environment variable or pass token argument")

    api = HfApi(token=token)

    # Create repo if it does not exist
    try:
        create_repo(repo_name, token=token, exist_ok=True)
    except Exception as e:
        print(f"Note: {e}")

    # Write model card
    readme_path = os.path.join(model_path, "README.md")
    with open(readme_path, "w") as f:
        f.write(model_card)

    # Upload
    api.upload_folder(
        folder_path=model_path,
        repo_id=repo_name,
        token=token,
    )

    url = f"https://huggingface.co/{repo_name}"
    print(f"Model uploaded to: {url}")
    return url


# ---------------------------------------------------------------------------
# Quick Evaluation Helpers
# ---------------------------------------------------------------------------

def quick_eval_retrieval(
    model_name_or_path: str,
    task_name: str = "NFCorpus",
    output_folder: str = "./results",
) -> dict:
    """Run a quick evaluation on a single retrieval task."""
    return run_mteb_evaluation(
        model_name_or_path=model_name_or_path,
        tasks=[task_name],
        output_folder=output_folder,
    )


def benchmark_baseline_models(
    models: list[str],
    tasks: list[str],
    output_folder: str = "./results/baselines",
) -> pd.DataFrame:
    """
    Benchmark multiple baseline models on the same tasks.

    Useful for finding the best base model to fine-tune.
    """
    all_results = {}

    for model_name in models:
        print(f"\n{'='*60}")
        print(f"Benchmarking: {model_name}")
        print(f"{'='*60}")

        model_results = run_mteb_evaluation(
            model_name_or_path=model_name,
            tasks=tasks,
            output_folder=os.path.join(output_folder, model_name.replace("/", "_")),
        )
        all_results[model_name] = model_results

    # Build comparison table
    rows = []
    for task in tasks:
        row = {"Task": task}
        for model_name in models:
            score = None
            if task in all_results.get(model_name, {}):
                score = extract_main_score(all_results[model_name][task])
            short_name = model_name.split("/")[-1]
            row[short_name] = f"{score:.4f}" if score is not None else "N/A"
        rows.append(row)

    return pd.DataFrame(rows)
