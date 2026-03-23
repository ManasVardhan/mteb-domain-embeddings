"""
Data utilities for domain-specific embedding training.

Handles:
- Corpus loading from various medical/scientific sources
- Synthetic query-document pair generation via LLMs
- Hard negative mining using BM25 + embedding similarity
- Dataset formatting for contrastive training
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from datasets import Dataset, load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Corpus Loading
# ---------------------------------------------------------------------------

def load_pubmed_abstracts(
    num_samples: int = 50000,
    seed: int = 42,
    cache_dir: Optional[str] = None,
) -> list[dict]:
    """
    Load PubMed abstracts from HuggingFace datasets.

    Returns a list of dicts with keys: 'doc_id', 'title', 'text'.
    """
    print(f"Loading {num_samples} PubMed abstracts...")
    ds = load_dataset(
        "ccdv/pubmed-summarization",
        "document",
        split="train",
        cache_dir=cache_dir,
        trust_remote_code=True,
    )

    # Shuffle and take a subset
    ds = ds.shuffle(seed=seed).select(range(min(num_samples, len(ds))))

    documents = []
    for i, row in enumerate(tqdm(ds, desc="Processing abstracts")):
        text = row.get("article", row.get("text", ""))
        if len(text.split()) < 20:
            continue
        documents.append({
            "doc_id": f"pubmed_{i}",
            "title": "",
            "text": text[:2000],  # Truncate very long abstracts
        })

    print(f"Loaded {len(documents)} documents")
    return documents


def load_scidocs_corpus(cache_dir: Optional[str] = None) -> list[dict]:
    """Load scientific documents from the SCIDOCS-adjacent datasets."""
    print("Loading scientific document corpus...")
    try:
        ds = load_dataset(
            "mteb/scidocs",
            "corpus",
            split="corpus",
            cache_dir=cache_dir,
            trust_remote_code=True,
        )
        documents = []
        for i, row in enumerate(tqdm(ds, desc="Processing SCIDOCS corpus")):
            text = row.get("text", "")
            title = row.get("title", "")
            if len(text.split()) < 10:
                continue
            documents.append({
                "doc_id": f"scidocs_{i}",
                "title": title,
                "text": f"{title}. {text}" if title else text,
            })
        print(f"Loaded {len(documents)} scientific documents")
        return documents
    except Exception as e:
        print(f"Could not load SCIDOCS corpus: {e}")
        print("Falling back to PubMed abstracts...")
        return load_pubmed_abstracts(cache_dir=cache_dir)


def load_domain_corpus(
    domain: str = "medical",
    num_samples: int = 50000,
    cache_dir: Optional[str] = None,
) -> list[dict]:
    """
    Load a domain-specific corpus.

    Args:
        domain: One of 'medical', 'scientific', 'legal', 'code'
        num_samples: Number of documents to load
        cache_dir: HuggingFace cache directory

    Returns:
        List of document dicts with 'doc_id', 'title', 'text'
    """
    if domain == "medical":
        return load_pubmed_abstracts(num_samples=num_samples, cache_dir=cache_dir)
    elif domain == "scientific":
        return load_scidocs_corpus(cache_dir=cache_dir)
    elif domain == "legal":
        print("Loading legal corpus from pile-of-law subset...")
        try:
            ds = load_dataset(
                "pile-of-law/pile-of-law",
                "courtlistener_docket_entry_documents",
                split="train",
                streaming=True,
                cache_dir=cache_dir,
                trust_remote_code=True,
            )
            documents = []
            for i, row in enumerate(tqdm(ds, desc="Loading legal docs", total=num_samples)):
                if i >= num_samples:
                    break
                text = row.get("text", "")
                if len(text.split()) < 20:
                    continue
                documents.append({
                    "doc_id": f"legal_{i}",
                    "title": "",
                    "text": text[:2000],
                })
            print(f"Loaded {len(documents)} legal documents")
            return documents
        except Exception as e:
            print(f"Could not load legal corpus: {e}")
            return []
    elif domain == "code":
        print("Loading code documentation corpus...")
        try:
            ds = load_dataset(
                "code_search_net",
                "python",
                split="train",
                cache_dir=cache_dir,
                trust_remote_code=True,
            )
            ds = ds.shuffle(seed=42).select(range(min(num_samples, len(ds))))
            documents = []
            for i, row in enumerate(tqdm(ds, desc="Loading code docs")):
                docstring = row.get("func_documentation_string", "")
                code = row.get("func_code_string", "")
                if len(docstring.split()) < 5:
                    continue
                documents.append({
                    "doc_id": f"code_{i}",
                    "title": docstring[:200],
                    "text": f"{docstring}\n\n{code[:500]}",
                })
            print(f"Loaded {len(documents)} code documents")
            return documents
        except Exception as e:
            print(f"Could not load code corpus: {e}")
            return []
    else:
        raise ValueError(f"Unknown domain: {domain}. Use 'medical', 'scientific', 'legal', or 'code'.")


# ---------------------------------------------------------------------------
# Synthetic Query Generation
# ---------------------------------------------------------------------------

QUERY_GENERATION_PROMPTS = {
    "medical": (
        "You are a medical professional searching for information. "
        "Given the following medical passage, generate exactly {n} diverse search queries "
        "that a doctor, researcher, or patient might use to find this passage. "
        "Include a mix of: factual questions, symptom-based queries, treatment queries, "
        "and comparison questions. "
        "Return ONLY the queries, one per line, numbered 1 through {n}.\n\n"
        "Passage:\n{passage}\n\n"
        "Queries:"
    ),
    "scientific": (
        "You are a researcher searching for scientific literature. "
        "Given the following scientific passage, generate exactly {n} diverse search queries "
        "that a researcher might use to find this passage. "
        "Include a mix of: specific technical questions, broader topic queries, "
        "methodology questions, and result-oriented queries. "
        "Return ONLY the queries, one per line, numbered 1 through {n}.\n\n"
        "Passage:\n{passage}\n\n"
        "Queries:"
    ),
    "legal": (
        "You are a legal professional searching for case law or legal information. "
        "Given the following legal passage, generate exactly {n} diverse search queries "
        "that a lawyer or paralegal might use to find this passage. "
        "Return ONLY the queries, one per line, numbered 1 through {n}.\n\n"
        "Passage:\n{passage}\n\n"
        "Queries:"
    ),
    "code": (
        "You are a software developer searching for code documentation. "
        "Given the following code documentation, generate exactly {n} diverse search queries "
        "that a developer might use to find this code. "
        "Include: natural language descriptions, API-style queries, error messages, "
        "and how-to questions. "
        "Return ONLY the queries, one per line, numbered 1 through {n}.\n\n"
        "Documentation:\n{passage}\n\n"
        "Queries:"
    ),
}


def generate_queries_local(
    documents: list[dict],
    domain: str = "medical",
    queries_per_doc: int = 3,
    model_name: str = "google/gemma-2-2b-it",
    batch_size: int = 1,
    max_docs: Optional[int] = None,
    device: str = "cuda",
) -> list[dict]:
    """
    Generate synthetic queries using a local LLM on Colab GPU.

    Args:
        documents: List of document dicts
        domain: Domain for prompt selection
        queries_per_doc: Number of queries to generate per document
        model_name: HuggingFace model name for generation
        batch_size: Batch size for generation (keep at 1 for 2B models on T4)
        max_docs: Maximum number of documents to process
        device: Device to use

    Returns:
        List of dicts with 'query', 'positive_doc_id', 'positive_text'
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading generation model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()

    prompt_template = QUERY_GENERATION_PROMPTS.get(domain, QUERY_GENERATION_PROMPTS["medical"])
    docs_to_process = documents[:max_docs] if max_docs else documents
    pairs = []

    for doc in tqdm(docs_to_process, desc="Generating synthetic queries"):
        passage = doc["text"][:800]  # Limit passage length for context window
        prompt = prompt_template.format(n=queries_per_doc, passage=passage)

        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=200,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    num_return_sequences=1,
                )
            generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

            # Parse numbered queries from output
            queries = _parse_numbered_queries(generated, queries_per_doc)
            for query in queries:
                if len(query.split()) >= 3:  # Filter very short queries
                    pairs.append({
                        "query": query.strip(),
                        "positive_doc_id": doc["doc_id"],
                        "positive_text": doc["text"],
                    })
        except Exception as e:
            print(f"Error generating for doc {doc['doc_id']}: {e}")
            continue

    # Clean up GPU memory
    del model
    del tokenizer
    torch.cuda.empty_cache()

    print(f"Generated {len(pairs)} query-document pairs")
    return pairs


def generate_queries_openrouter(
    documents: list[dict],
    domain: str = "medical",
    queries_per_doc: int = 3,
    api_key: Optional[str] = None,
    model: str = "meta-llama/llama-3.1-8b-instruct",
    max_docs: Optional[int] = None,
    rate_limit_delay: float = 0.5,
) -> list[dict]:
    """
    Generate synthetic queries using OpenRouter API.

    Args:
        documents: List of document dicts
        domain: Domain for prompt selection
        queries_per_doc: Number of queries per document
        api_key: OpenRouter API key (or set OPENROUTER_API_KEY env var)
        model: Model identifier on OpenRouter
        max_docs: Maximum documents to process
        rate_limit_delay: Seconds between API calls

    Returns:
        List of query-document pair dicts
    """
    import requests

    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY environment variable or pass api_key argument")

    prompt_template = QUERY_GENERATION_PROMPTS.get(domain, QUERY_GENERATION_PROMPTS["medical"])
    docs_to_process = documents[:max_docs] if max_docs else documents
    pairs = []

    for doc in tqdm(docs_to_process, desc="Generating queries via OpenRouter"):
        passage = doc["text"][:800]
        prompt = prompt_template.format(n=queries_per_doc, passage=passage)

        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "max_tokens": 200,
                },
                timeout=30,
            )
            response.raise_for_status()
            generated = response.json()["choices"][0]["message"]["content"]

            queries = _parse_numbered_queries(generated, queries_per_doc)
            for query in queries:
                if len(query.split()) >= 3:
                    pairs.append({
                        "query": query.strip(),
                        "positive_doc_id": doc["doc_id"],
                        "positive_text": doc["text"],
                    })

            time.sleep(rate_limit_delay)

        except Exception as e:
            print(f"API error for doc {doc['doc_id']}: {e}")
            time.sleep(rate_limit_delay * 2)
            continue

    print(f"Generated {len(pairs)} query-document pairs")
    return pairs


def _parse_numbered_queries(text: str, expected_count: int) -> list[str]:
    """Parse numbered queries from LLM output."""
    lines = text.strip().split("\n")
    queries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Remove numbering like "1.", "1)", "1:", "- "
        for prefix in ["1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.", "10."]:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        for prefix in ["1)", "2)", "3)", "4)", "5)", "6)", "7)", "8)", "9)", "10)"]:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        if line.startswith("- "):
            line = line[2:].strip()
        if line.startswith("* "):
            line = line[2:].strip()
        # Remove quotes
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        if line:
            queries.append(line)

    return queries[:expected_count]


# ---------------------------------------------------------------------------
# Hard Negative Mining
# ---------------------------------------------------------------------------

def mine_hard_negatives_bm25(
    pairs: list[dict],
    documents: list[dict],
    num_negatives: int = 7,
    top_k_skip: int = 1,
    top_k_total: int = 50,
) -> list[dict]:
    """
    Mine hard negatives using BM25 lexical matching.

    For each query, retrieve top-K documents via BM25. The positive document
    is excluded, and documents ranked just below the positive are used as
    hard negatives (lexically similar but semantically different).

    Args:
        pairs: List of query-positive dicts
        documents: Full document corpus
        num_negatives: Number of hard negatives per query
        top_k_skip: Skip the top-N BM25 results (often too similar to positive)
        top_k_total: Total BM25 results to retrieve

    Returns:
        Pairs enriched with 'hard_negatives' field
    """
    print("Building BM25 index...")
    tokenized_corpus = [doc["text"].lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    doc_id_to_text = {doc["doc_id"]: doc["text"] for doc in documents}
    doc_id_to_idx = {doc["doc_id"]: i for i, doc in enumerate(documents)}

    enriched_pairs = []

    for pair in tqdm(pairs, desc="Mining BM25 hard negatives"):
        query_tokens = pair["query"].lower().split()
        scores = bm25.get_scores(query_tokens)

        # Get top-K indices, excluding the positive document
        positive_idx = doc_id_to_idx.get(pair["positive_doc_id"], -1)
        ranked_indices = np.argsort(scores)[::-1]

        hard_neg_texts = []
        for idx in ranked_indices:
            if idx == positive_idx:
                continue
            if len(hard_neg_texts) >= num_negatives:
                break
            hard_neg_texts.append(documents[idx]["text"])

        enriched_pairs.append({
            **pair,
            "hard_negatives": hard_neg_texts[:num_negatives],
        })

    print(f"Mined BM25 negatives for {len(enriched_pairs)} pairs")
    return enriched_pairs


def mine_hard_negatives_embedding(
    pairs: list[dict],
    documents: list[dict],
    model_name: str = "BAAI/bge-base-en-v1.5",
    num_negatives: int = 7,
    batch_size: int = 128,
    device: str = "cuda",
) -> list[dict]:
    """
    Mine hard negatives using embedding similarity.

    Uses the base (pre-fine-tune) model to encode all documents,
    then finds documents that are similar to the query but are not
    the positive document.

    Args:
        pairs: List of query-positive dicts
        documents: Full document corpus
        model_name: Embedding model for similarity search
        num_negatives: Number of hard negatives per query
        batch_size: Encoding batch size
        device: Device for encoding

    Returns:
        Pairs enriched with 'hard_negatives_emb' field
    """
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name, device=device)

    # Encode all documents
    print("Encoding document corpus...")
    doc_texts = [doc["text"][:512] for doc in documents]
    doc_embeddings = model.encode(
        doc_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    doc_id_to_idx = {doc["doc_id"]: i for i, doc in enumerate(documents)}

    # Encode queries
    print("Encoding queries...")
    query_texts = [pair["query"] for pair in pairs]
    query_embeddings = model.encode(
        query_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Find hard negatives via similarity
    print("Computing similarities and mining negatives...")
    enriched_pairs = []

    for i, pair in enumerate(tqdm(pairs, desc="Mining embedding hard negatives")):
        # Cosine similarity (already normalized)
        similarities = query_embeddings[i] @ doc_embeddings.T
        ranked_indices = np.argsort(similarities)[::-1]

        positive_idx = doc_id_to_idx.get(pair["positive_doc_id"], -1)

        hard_neg_texts = []
        for idx in ranked_indices:
            if idx == positive_idx:
                continue
            if len(hard_neg_texts) >= num_negatives:
                break
            hard_neg_texts.append(documents[idx]["text"])

        enriched_pairs.append({
            **pair,
            "hard_negatives_emb": hard_neg_texts[:num_negatives],
        })

    # Clean up
    del model
    torch.cuda.empty_cache()

    print(f"Mined embedding negatives for {len(enriched_pairs)} pairs")
    return enriched_pairs


def combine_hard_negatives(
    pairs_bm25: list[dict],
    pairs_emb: list[dict],
    num_negatives: int = 7,
) -> list[dict]:
    """
    Combine BM25 and embedding hard negatives, deduplicating.

    Takes alternating negatives from each source for diversity.

    Returns pairs with a single 'hard_negatives' field.
    """
    combined = []
    for p_bm25, p_emb in zip(pairs_bm25, pairs_emb):
        bm25_negs = p_bm25.get("hard_negatives", [])
        emb_negs = p_emb.get("hard_negatives_emb", [])

        # Interleave and deduplicate
        merged = []
        seen_texts = {p_bm25["positive_text"][:100]}  # Avoid positive
        for neg_b, neg_e in zip(bm25_negs, emb_negs):
            if neg_b[:100] not in seen_texts:
                merged.append(neg_b)
                seen_texts.add(neg_b[:100])
            if neg_e[:100] not in seen_texts:
                merged.append(neg_e)
                seen_texts.add(neg_e[:100])
            if len(merged) >= num_negatives:
                break

        # Fill remaining from whichever source has extras
        for neg in bm25_negs + emb_negs:
            if len(merged) >= num_negatives:
                break
            if neg[:100] not in seen_texts:
                merged.append(neg)
                seen_texts.add(neg[:100])

        combined.append({
            "query": p_bm25["query"],
            "positive_doc_id": p_bm25["positive_doc_id"],
            "positive_text": p_bm25["positive_text"],
            "hard_negatives": merged[:num_negatives],
        })

    return combined


# ---------------------------------------------------------------------------
# Dataset Formatting
# ---------------------------------------------------------------------------

def format_training_data(
    pairs: list[dict],
    output_path: str,
    format: str = "jsonl",
) -> str:
    """
    Format training pairs into the expected training format.

    Creates a JSONL file with fields:
    - query: str
    - positive: str
    - negatives: list[str]

    Args:
        pairs: Enriched query-document pairs with hard negatives
        output_path: Path to save the formatted data
        format: Output format ('jsonl' or 'hf_dataset')

    Returns:
        Path to the saved file
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if format == "jsonl":
        with open(output_path, "w") as f:
            for pair in pairs:
                record = {
                    "query": pair["query"],
                    "positive": pair["positive_text"],
                    "negatives": pair.get("hard_negatives", []),
                }
                f.write(json.dumps(record) + "\n")
        print(f"Saved {len(pairs)} training examples to {output_path}")
        return output_path

    elif format == "hf_dataset":
        records = {
            "query": [p["query"] for p in pairs],
            "positive": [p["positive_text"] for p in pairs],
            "negatives": [p.get("hard_negatives", []) for p in pairs],
        }
        ds = Dataset.from_dict(records)
        ds.save_to_disk(output_path)
        print(f"Saved {len(pairs)} training examples to {output_path}")
        return output_path

    else:
        raise ValueError(f"Unknown format: {format}")


def load_training_data(path: str) -> list[dict]:
    """Load training data from JSONL file."""
    pairs = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    print(f"Loaded {len(pairs)} training examples from {path}")
    return pairs


def train_val_split(
    pairs: list[dict],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split pairs into train and validation sets."""
    random.seed(seed)
    indices = list(range(len(pairs)))
    random.shuffle(indices)
    split_idx = int(len(pairs) * (1 - val_ratio))
    train_pairs = [pairs[i] for i in indices[:split_idx]]
    val_pairs = [pairs[i] for i in indices[split_idx:]]
    print(f"Split: {len(train_pairs)} train, {len(val_pairs)} validation")
    return train_pairs, val_pairs
