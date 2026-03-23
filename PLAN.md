# Execution Plan: Domain-Specific MTEB Embedding Model

## Goal

Top the MTEB leaderboard in a specific domain subcategory by fine-tuning a small embedding model with synthetic data and hard negatives, following NVIDIA's NV-Embed recipe.

---

## Phase 0: Domain Selection (Day 1-2)

### Strategy

Target MTEB subcategories where:
1. Current top scores leave room for improvement (not saturated at 0.95+)
2. Few domain-specialized submissions exist (mostly general models)
3. Domain-specific training data is freely available
4. The task type is Retrieval (most impactful, most visible on leaderboard)

### Candidate Domains and MTEB Tasks

#### Medical / Biomedical
- **NFCorpus** (BEIR) - Nutrition/medical retrieval. Typical SOTA: ~0.37 NDCG@10. Room for improvement.
- **TRECCOVID** (BEIR) - COVID-19 scientific literature retrieval. Typical SOTA: ~0.87 NDCG@10.
- **SciFact** (BEIR) - Scientific fact verification retrieval. Typical SOTA: ~0.75 NDCG@10.
- **MedicalQARetrieval** - Medical question answering.
- Free data: PubMed abstracts (via pubmed_qa, ms_marco medical subset), MedQA, BioASQ.

#### Legal
- **LegalBenchRetrieval** - Legal document retrieval.
- **LeCaRDv2** - Legal case retrieval.
- Free data: Case law from CourtListener, EUR-Lex, legal portion of The Pile.

#### Scientific
- **SCIDOCS** (BEIR) - Scientific document retrieval. Typical SOTA: ~0.22 NDCG@10. Strong opportunity.
- **SciFact** (BEIR) - Overlaps with medical.
- Free data: S2ORC (Semantic Scholar), arXiv abstracts, SPECTER dataset.

#### Code
- **CQADupstack** (BEIR) - StackOverflow subsets. Typical SOTA: ~0.44 NDCG@10.
- **StackOverflowQA** - Code Q&A retrieval.
- **CodeSearchNet** variants.
- Free data: The Stack, CodeSearchNet, StackOverflow data dump.

### Decision Framework (run in notebook 01)
- Pull actual current leaderboard scores for each task
- Calculate gap between #1 general model and theoretical ceiling
- Score each domain by: (gap_size * data_availability * few_specialized_competitors)
- Pick the winner

### Primary Recommendation: **Medical/Biomedical Retrieval**

Reasons:
1. NFCorpus scores are notably low (~0.37) even for top models -- lots of room
2. SCIDOCS is similarly low (~0.22) -- adjacent domain, can share training signal
3. PubMed provides millions of free, high-quality training documents
4. Medical retrieval has real-world impact (good for portfolio/paper)
5. Few models specifically target medical retrieval on MTEB
6. SciFact + TRECCOVID provide additional evaluation targets

### Backup: **Scientific Retrieval** (SCIDOCS + SciFact)

---

## Phase 1: Data Collection (Day 2-3)

### Medical Domain Corpus Sources

1. **PubMed Abstracts** (~35M abstracts)
   - Download via HuggingFace datasets: `ccdv/pubmed-summarization`
   - Or use NCBI E-utilities API for targeted subsets
   - Target: 100K-500K abstracts covering diverse medical topics

2. **MedQA / PubMedQA**
   - Existing medical QA datasets with query-document structure
   - Use directly as training signal

3. **BioASQ** (if accessible)
   - Biomedical semantic indexing and question answering

4. **MS MARCO Medical Subset**
   - Filter MS MARCO passages for medical content using keyword/classifier

### Data Preprocessing
- Clean and deduplicate abstracts
- Split into train/validation sets (90/10)
- Chunk long documents to fit model context window (512 tokens for bge-base)
- Build domain vocabulary for BM25 index

---

## Phase 2: Synthetic Data Generation (Day 3-5)

### NVIDIA Recipe: Synthetic Query Generation

Following the NV-Embed approach:

1. **Query Generation**: For each document chunk, generate 3-5 synthetic queries using an LLM
   - Prompt template: "Given this medical passage, generate a question that a doctor or researcher might ask that this passage answers."
   - Use diverse query types: factual, comparative, definitional, procedural

2. **LLM Options** (ranked by preference):
   - **Free on Colab**: google/gemma-2-2b-it (~5 tokens/sec on T4, free)
   - **OpenRouter**: meta-llama/llama-3.1-8b-instruct (~$0.05/1M tokens, ~$2 for 10K pairs)
   - **OpenRouter cheap**: mistralai/mistral-7b-instruct (~$0.03/1M tokens)

3. **Target**: 50K-100K synthetic (query, positive_doc) pairs

### Hard Negative Mining

Two-stage approach:

1. **BM25 Negatives**: For each query, retrieve top-50 documents via BM25. Documents ranked 10-50 are "hard" negatives (lexically similar but semantically different).

2. **Embedding Negatives**: Encode all documents with the BASE model (pre-fine-tune). For each query, find top-50 by cosine similarity. Documents ranked 5-50 from embedding search that are NOT the positive are hard negatives.

3. **Cross-pollination**: Combine BM25 and embedding negatives. Keep 5-10 hard negatives per query.

### Cost Estimate
- Gemma 2B on Colab T4: ~10K pairs/hour, free, ~5-10 hours total
- OpenRouter Llama 3.1 8B: ~$2-5 for 50K pairs, ~30 min
- Recommended: Use Colab local generation to keep costs at $0

---

## Phase 3: Training (Day 5-8)

### Base Model Selection

**Primary: BAAI/bge-base-en-v1.5** (109M params)
- Fits comfortably on T4 (15GB VRAM) with batch size 32-64
- Strong general baseline to improve upon
- Well-supported by sentence-transformers

**Stretch: nvidia/llama-nemotron-embed-1b-v2** (1B params)
- Requires Colab Pro (A100) or aggressive quantization + small batch
- Much higher ceiling if GPU is available
- Uses average pooling, query/passage prefixes

### Training Configuration

```
Loss: InfoNCE (contrastive) with temperature 0.02
Batch size: 32 (T4) or 64 (A100)
Hard negatives per sample: 5-7
Learning rate: 2e-5 with warmup (10% of steps)
Epochs: 3-5
Gradient accumulation: 4 steps (effective batch 128-256)
Mixed precision: fp16 (T4) or bf16 (A100)
Max sequence length: 512
```

### Two-Stage Training (NV-Embed approach)

**Stage 1: Retrieval-Focused Contrastive Training**
- Train on synthetic query-document pairs with hard negatives
- Use in-batch negatives + mined hard negatives
- 2-3 epochs

**Stage 2: Multi-Task Blend (optional, if time permits)**
- Blend in classification/clustering tasks from the medical domain
- Helps with non-retrieval MTEB tasks
- 1-2 epochs with lower learning rate

### Colab Session Management
- Checkpoint every 500 steps to Google Drive
- Save optimizer state for resumption
- Auto-detect session interruption and resume from last checkpoint
- Log training metrics to a simple CSV (no wandb dependency)

### Memory Optimization for T4
- Gradient checkpointing enabled
- FP16 mixed precision
- Gradient accumulation (4-8 steps)
- DataLoader with pin_memory and num_workers=2
- If needed: LoRA/QLoRA instead of full fine-tune (last resort)

---

## Phase 4: Evaluation (Day 8-10)

### MTEB Evaluation Suite

Run on these tasks (in order of priority):

**Primary targets (medical retrieval):**
1. NFCorpus - NDCG@10
2. SciFact - NDCG@10
3. TRECCOVID - NDCG@10

**Secondary targets (general scientific):**
4. SCIDOCS - NDCG@10
5. FiQA2018 - NDCG@10 (finance, adjacent domain)

**Sanity checks (should not regress badly):**
6. NQ - general retrieval baseline
7. MSMARCO - general retrieval baseline

### Evaluation Protocol
1. Run baseline model on all target tasks (before fine-tuning)
2. Run fine-tuned model on all target tasks
3. Calculate delta for each task
4. Generate results table with confidence intervals
5. Compare against current leaderboard top entries for each task

### Success Criteria
- Beat current best score on at least 1 target task
- Show meaningful improvement (+2% NDCG@10) on 2+ medical tasks
- No catastrophic regression on general tasks (less than -5%)

---

## Phase 5: Submission (Day 10-12)

### HuggingFace Hub Submission

1. Push fine-tuned model to HuggingFace Hub
   - Model card with training details, intended use, limitations
   - Include MTEB results metadata in model card YAML
   - Tag with `mteb`, `medical`, `retrieval`, `sentence-embeddings`

2. Submit to MTEB Leaderboard
   - Run full MTEB evaluation (or target benchmark subset)
   - Generate metadata file using `mteb_meta.py`
   - Add to model README.md

### Documentation
- Update results in this repo's README
- Write brief blog post / thread about the approach
- Open-source all training data and code

---

## Colab-Specific Considerations

### Session Limits
- Free Colab: ~12 hours max, T4 GPU (15GB VRAM), ~12GB RAM
- Colab Pro: ~24 hours, A100 (40GB VRAM), ~25GB RAM
- Colab Pro+: ~24 hours, guaranteed A100

### Checkpointing Strategy
```python
# Mount Google Drive at start of every notebook
from google.colab import drive
drive.mount('/content/drive')

# Project directory on Drive
PROJECT_DIR = '/content/drive/MyDrive/mteb-domain-embeddings'

# Checkpoint every N steps
CHECKPOINT_INTERVAL = 500

# Auto-resume: check for existing checkpoints on start
```

### Memory Management
- Clear CUDA cache between major operations
- Delete unused tensors explicitly
- Use `gc.collect()` and `torch.cuda.empty_cache()` liberally
- Monitor GPU memory with `nvidia-smi`

### Data Transfer
- Download datasets to Colab local disk (faster I/O)
- Copy processed data to Drive (persistence)
- Load training data from local disk, checkpoint to Drive

---

## Timeline Summary

| Day | Phase | Deliverable |
|-----|-------|-------------|
| 1-2 | Domain Selection | Notebook 01 complete, domain chosen |
| 2-3 | Data Collection | Raw corpus downloaded, preprocessed |
| 3-5 | Synthetic Data | 50K+ query-doc pairs, hard negatives mined |
| 5-8 | Training | Fine-tuned model, training curves |
| 8-10 | Evaluation | MTEB scores, comparison tables |
| 10-12 | Submission | Model on HF Hub, leaderboard entry |

---

## Risk Mitigation

| Risk | Mitigation |
|------|-----------|
| Colab session dies mid-training | Checkpoint every 500 steps to Drive |
| T4 OOM with batch size 32 | Reduce to 16 + gradient accumulation 8 |
| Synthetic data quality is low | Filter by perplexity, add manual spot-checks |
| No improvement over baseline | Try different hard negative ratios, adjust temperature |
| MTEB leaderboard changes | Pin specific task versions in evaluation |
| OpenRouter rate limits | Fall back to local Gemma 2B generation |
