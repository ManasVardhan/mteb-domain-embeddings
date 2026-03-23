"""
Training utilities for domain-specific embedding fine-tuning.

Handles:
- InfoNCE contrastive loss with hard negatives
- Custom training loop with checkpointing
- Colab session-aware training with auto-resume
- Memory-efficient training for T4 GPUs
"""

import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss with temperature scaling.

    Supports in-batch negatives and explicit hard negatives.
    This is the standard loss used in NV-Embed, SimCSE, and similar works.
    """

    def __init__(self, temperature: float = 0.02):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query_embeds: torch.Tensor,
        positive_embeds: torch.Tensor,
        negative_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            query_embeds: (batch_size, embed_dim) - normalized query embeddings
            positive_embeds: (batch_size, embed_dim) - normalized positive embeddings
            negative_embeds: (batch_size, num_negatives, embed_dim) - normalized hard negatives
                             If None, uses only in-batch negatives.

        Returns:
            Scalar loss value
        """
        batch_size = query_embeds.shape[0]

        # Positive scores: (batch_size,)
        pos_scores = torch.sum(query_embeds * positive_embeds, dim=-1) / self.temperature

        # In-batch negatives: (batch_size, batch_size)
        in_batch_scores = torch.mm(query_embeds, positive_embeds.t()) / self.temperature

        if negative_embeds is not None and negative_embeds.shape[1] > 0:
            # Hard negative scores: (batch_size, num_negatives)
            hard_neg_scores = torch.bmm(
                negative_embeds, query_embeds.unsqueeze(-1)
            ).squeeze(-1) / self.temperature

            # Combine: positive + in-batch negatives + hard negatives
            # For each query i, the positive is at position i in in_batch_scores
            # Concatenate hard negatives
            all_scores = torch.cat([in_batch_scores, hard_neg_scores], dim=1)
        else:
            all_scores = in_batch_scores

        # Labels: the positive is at position i for query i (diagonal of in_batch_scores)
        labels = torch.arange(batch_size, device=query_embeds.device)

        loss = F.cross_entropy(all_scores, labels)
        return loss


class MultipleNegativesRankingLoss(nn.Module):
    """
    Multiple Negatives Ranking Loss (MNRL) as used in sentence-transformers.

    Simplified version that works with in-batch negatives only.
    Equivalent to InfoNCE when no explicit negatives are provided.
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        query_embeds: torch.Tensor,
        positive_embeds: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.mm(query_embeds, positive_embeds.t()) / self.temperature
        labels = torch.arange(query_embeds.shape[0], device=query_embeds.device)
        return F.cross_entropy(scores, labels)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ContrastiveDataset(Dataset):
    """
    Dataset for contrastive training with hard negatives.

    Each sample contains:
    - query text
    - positive document text
    - list of hard negative document texts
    """

    def __init__(
        self,
        data: list[dict],
        tokenizer,
        max_length: int = 512,
        num_negatives: int = 5,
        query_prefix: str = "",
        doc_prefix: str = "",
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_negatives = num_negatives
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        query = self.query_prefix + item["query"]
        positive = self.doc_prefix + item["positive"]
        negatives = item.get("negatives", [])

        # Pad or truncate negatives to fixed count
        while len(negatives) < self.num_negatives:
            negatives.append("")
        negatives = negatives[:self.num_negatives]
        negatives = [self.doc_prefix + neg for neg in negatives]

        return {
            "query": query,
            "positive": positive,
            "negatives": negatives,
        }


def collate_fn_factory(tokenizer, max_length: int = 512):
    """Create a collate function that tokenizes batches."""

    def collate_fn(batch):
        queries = [item["query"] for item in batch]
        positives = [item["positive"] for item in batch]
        all_negatives = [neg for item in batch for neg in item["negatives"]]

        query_encodings = tokenizer(
            queries, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        positive_encodings = tokenizer(
            positives, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )

        # Only tokenize non-empty negatives
        if any(neg.strip() for neg in all_negatives):
            negative_encodings = tokenizer(
                all_negatives, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            )
        else:
            negative_encodings = None

        num_negatives = len(batch[0]["negatives"])

        return {
            "query_encodings": query_encodings,
            "positive_encodings": positive_encodings,
            "negative_encodings": negative_encodings,
            "num_negatives": num_negatives,
            "batch_size": len(batch),
        }

    return collate_fn


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ContrastiveTrainer:
    """
    Training loop for contrastive embedding fine-tuning.

    Features:
    - Automatic checkpointing to Google Drive
    - Session-aware resumption for Colab
    - Gradient accumulation for memory efficiency
    - Mixed precision (fp16/bf16) training
    - Simple CSV logging (no wandb dependency)
    """

    def __init__(
        self,
        model,
        tokenizer,
        train_data: list[dict],
        val_data: Optional[list[dict]] = None,
        loss_fn: Optional[nn.Module] = None,
        checkpoint_dir: str = "./checkpoints",
        log_file: str = "./training_log.csv",
        learning_rate: float = 2e-5,
        batch_size: int = 32,
        num_negatives: int = 5,
        max_length: int = 512,
        gradient_accumulation_steps: int = 4,
        warmup_ratio: float = 0.1,
        num_epochs: int = 3,
        fp16: bool = True,
        gradient_checkpointing: bool = True,
        checkpoint_interval: int = 500,
        query_prefix: str = "",
        doc_prefix: str = "",
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.loss_fn = loss_fn or InfoNCELoss(temperature=0.02)
        self.checkpoint_dir = checkpoint_dir
        self.log_file = log_file
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_ratio = warmup_ratio
        self.num_epochs = num_epochs
        self.fp16 = fp16
        self.checkpoint_interval = checkpoint_interval

        # Enable gradient checkpointing for memory savings
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        # Create dataset and dataloader
        self.train_dataset = ContrastiveDataset(
            train_data, tokenizer, max_length, num_negatives,
            query_prefix=query_prefix, doc_prefix=doc_prefix,
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn_factory(tokenizer, max_length),
            num_workers=2,
            pin_memory=True,
            drop_last=True,
        )

        self.val_data = val_data
        if val_data:
            self.val_dataset = ContrastiveDataset(
                val_data, tokenizer, max_length, num_negatives,
                query_prefix=query_prefix, doc_prefix=doc_prefix,
            )
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_fn_factory(tokenizer, max_length),
                num_workers=2,
                pin_memory=True,
            )

        # Optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.01
        )
        total_steps = len(self.train_loader) * num_epochs // gradient_accumulation_steps
        warmup_steps = int(total_steps * warmup_ratio)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, warmup_steps, total_steps
        )

        # Mixed precision
        self.scaler = torch.amp.GradScaler("cuda") if fp16 else None

        # Tracking
        self.global_step = 0
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.training_log = []

        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Initialize log file
        if not os.path.exists(log_file):
            with open(log_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "epoch", "train_loss", "val_loss", "learning_rate", "timestamp"])

    def _encode(self, encodings: dict) -> torch.Tensor:
        """Encode text and return normalized embeddings via mean pooling."""
        encodings = {k: v.to(self.device) for k, v in encodings.items()}
        outputs = self.model(**encodings)
        # Mean pooling
        token_embeddings = outputs.last_hidden_state
        attention_mask = encodings["attention_mask"]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )
        return F.normalize(embeddings, p=2, dim=1)

    def train(self):
        """Run the full training loop."""
        # Check for existing checkpoint to resume from
        self._try_resume()

        print(f"\nStarting training from epoch {self.start_epoch}, step {self.global_step}")
        print(f"  Epochs: {self.num_epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"  Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        print(f"  Total steps: {len(self.train_loader) * self.num_epochs}")
        print(f"  Checkpoint interval: {self.checkpoint_interval} steps")
        print(f"  FP16: {self.fp16}")
        print()

        self.model.train()

        for epoch in range(self.start_epoch, self.num_epochs):
            epoch_loss = 0.0
            num_batches = 0

            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{self.num_epochs}",
                total=len(self.train_loader),
            )

            for batch_idx, batch in enumerate(pbar):
                try:
                    loss = self._train_step(batch)
                    epoch_loss += loss
                    num_batches += 1

                    pbar.set_postfix({
                        "loss": f"{loss:.4f}",
                        "avg_loss": f"{epoch_loss / num_batches:.4f}",
                        "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                        "step": self.global_step,
                    })

                    # Log and checkpoint
                    if self.global_step % self.checkpoint_interval == 0 and self.global_step > 0:
                        val_loss = self._validate() if self.val_data else None
                        self._log_step(epoch, epoch_loss / num_batches, val_loss)
                        self._save_checkpoint(epoch)

                        if val_loss is not None and val_loss < self.best_val_loss:
                            self.best_val_loss = val_loss
                            self._save_checkpoint(epoch, is_best=True)

                        self.model.train()

                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"\nOOM at step {self.global_step}. Clearing cache and skipping batch.")
                        torch.cuda.empty_cache()
                        gc.collect()
                        continue
                    else:
                        raise

            # End of epoch
            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            val_loss = self._validate() if self.val_data else None
            self._log_step(epoch, avg_epoch_loss, val_loss)
            self._save_checkpoint(epoch)
            print(f"\nEpoch {epoch + 1} complete. Avg loss: {avg_epoch_loss:.4f}" +
                  (f", Val loss: {val_loss:.4f}" if val_loss else ""))

        print("\nTraining complete!")
        self._save_checkpoint(self.num_epochs - 1, is_best=False, final=True)
        return self.training_log

    def _train_step(self, batch: dict) -> float:
        """Execute a single training step."""
        autocast_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if self.fp16 else torch.amp.autocast("cuda", enabled=False)

        with autocast_ctx:
            query_embeds = self._encode(batch["query_encodings"])
            positive_embeds = self._encode(batch["positive_encodings"])

            negative_embeds = None
            if batch["negative_encodings"] is not None:
                neg_embeds_flat = self._encode(batch["negative_encodings"])
                bs = batch["batch_size"]
                num_neg = batch["num_negatives"]
                negative_embeds = neg_embeds_flat.view(bs, num_neg, -1)

            loss = self.loss_fn(query_embeds, positive_embeds, negative_embeds)
            loss = loss / self.gradient_accumulation_steps

        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        if (self.global_step + 1) % self.gradient_accumulation_steps == 0:
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad()

        self.global_step += 1
        return loss.item() * self.gradient_accumulation_steps

    @torch.no_grad()
    def _validate(self) -> float:
        """Run validation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validating", leave=False):
            autocast_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if self.fp16 else torch.amp.autocast("cuda", enabled=False)
            with autocast_ctx:
                query_embeds = self._encode(batch["query_encodings"])
                positive_embeds = self._encode(batch["positive_encodings"])

                negative_embeds = None
                if batch["negative_encodings"] is not None:
                    neg_embeds_flat = self._encode(batch["negative_encodings"])
                    bs = batch["batch_size"]
                    num_neg = batch["num_negatives"]
                    negative_embeds = neg_embeds_flat.view(bs, num_neg, -1)

                loss = self.loss_fn(query_embeds, positive_embeds, negative_embeds)

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def _save_checkpoint(self, epoch: int, is_best: bool = False, final: bool = False):
        """Save model checkpoint to disk."""
        if final:
            save_path = os.path.join(self.checkpoint_dir, "final_model")
        elif is_best:
            save_path = os.path.join(self.checkpoint_dir, "best_model")
        else:
            save_path = os.path.join(self.checkpoint_dir, f"checkpoint_step_{self.global_step}")

        os.makedirs(save_path, exist_ok=True)

        # Save model and tokenizer
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

        # Save training state for resumption
        state = {
            "global_step": self.global_step,
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        if self.scaler:
            state["scaler_state_dict"] = self.scaler.state_dict()

        torch.save(state, os.path.join(save_path, "training_state.pt"))
        print(f"  Checkpoint saved to {save_path}")

    def _try_resume(self):
        """Try to resume from the latest checkpoint."""
        # Look for checkpoints
        if not os.path.exists(self.checkpoint_dir):
            return

        checkpoint_dirs = sorted(
            [d for d in os.listdir(self.checkpoint_dir)
             if d.startswith("checkpoint_step_")],
            key=lambda x: int(x.split("_")[-1]),
        )

        if not checkpoint_dirs:
            return

        latest = os.path.join(self.checkpoint_dir, checkpoint_dirs[-1])
        state_path = os.path.join(latest, "training_state.pt")

        if not os.path.exists(state_path):
            return

        print(f"Resuming from checkpoint: {latest}")
        state = torch.load(state_path, map_location=self.device, weights_only=False)
        self.global_step = state["global_step"]
        self.start_epoch = state["epoch"]
        self.best_val_loss = state.get("best_val_loss", float("inf"))
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        if self.scaler and "scaler_state_dict" in state:
            self.scaler.load_state_dict(state["scaler_state_dict"])

        # Load model weights
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(latest, trust_remote_code=True).to(self.device)
        print(f"  Resumed at step {self.global_step}, epoch {self.start_epoch}")

    def _log_step(self, epoch: int, train_loss: float, val_loss: Optional[float]):
        """Log training metrics to CSV."""
        lr = self.scheduler.get_last_lr()[0]
        row = {
            "step": self.global_step,
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}" if val_loss is not None else "",
            "learning_rate": f"{lr:.2e}",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.training_log.append(row)

        with open(self.log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "epoch", "train_loss", "val_loss", "learning_rate", "timestamp"])
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Sentence-Transformers Trainer (alternative, simpler approach)
# ---------------------------------------------------------------------------

def train_with_sentence_transformers(
    model_name: str,
    train_data: list[dict],
    val_data: Optional[list[dict]] = None,
    output_dir: str = "./models/fine_tuned",
    num_epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.1,
    temperature: float = 0.02,
    max_length: int = 512,
    checkpoint_dir: Optional[str] = None,
) -> str:
    """
    Fine-tune an embedding model using the sentence-transformers library.

    This is the simpler alternative to the custom ContrastiveTrainer.
    Uses MultipleNegativesRankingLoss from sentence-transformers.

    Args:
        model_name: Base model name or path
        train_data: Training data as list of dicts with 'query', 'positive', 'negatives'
        val_data: Optional validation data
        output_dir: Where to save the fine-tuned model
        num_epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
        warmup_ratio: Warmup ratio
        temperature: Temperature for loss function
        max_length: Max sequence length
        checkpoint_dir: Where to save checkpoints

    Returns:
        Path to the saved model
    """
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from sentence_transformers.evaluation import InformationRetrievalEvaluator
    from torch.utils.data import DataLoader as STDataLoader

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    model.max_seq_length = max_length

    # Format training examples
    train_examples = []
    for item in train_data:
        # InputExample with query and positive
        texts = [item["query"], item["positive"]]
        # Add hard negatives
        for neg in item.get("negatives", []):
            if neg.strip():
                texts.append(neg)
        train_examples.append(InputExample(texts=texts))

    train_dataloader = STDataLoader(
        train_examples, shuffle=True, batch_size=batch_size
    )

    # Loss function
    train_loss = losses.MultipleNegativesRankingLoss(
        model=model,
        scale=1.0 / temperature,
    )

    # Calculate warmup steps
    total_steps = len(train_dataloader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)

    # Train
    print(f"Training for {num_epochs} epochs, {len(train_dataloader)} steps/epoch")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        output_path=output_dir,
        checkpoint_path=checkpoint_dir,
        checkpoint_save_steps=500,
        checkpoint_save_total_limit=3,
        show_progress_bar=True,
        optimizer_params={"lr": learning_rate},
        use_amp=True,
    )

    print(f"Model saved to {output_dir}")
    return output_dir


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Create a linear warmup + decay learning rate scheduler."""
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps))
        )

    return LambdaLR(optimizer, lr_lambda)


def count_parameters(model) -> dict:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "total_millions": f"{total / 1e6:.1f}M",
        "trainable_millions": f"{trainable / 1e6:.1f}M",
    }


def estimate_memory_usage(
    model_params_millions: float,
    batch_size: int,
    seq_length: int,
    num_negatives: int,
    fp16: bool = True,
) -> dict:
    """Estimate GPU memory usage for training."""
    bytes_per_param = 2 if fp16 else 4
    model_memory_gb = model_params_millions * 1e6 * bytes_per_param / 1e9

    # Optimizer states (Adam: 2x model size for momentum + variance)
    optimizer_memory_gb = model_memory_gb * 2

    # Activations (rough estimate)
    # Each token produces hidden_dim floats, across all layers
    hidden_dim = 768  # approximate
    num_layers = 12   # approximate
    tokens_per_batch = batch_size * seq_length * (2 + num_negatives)
    activation_memory_gb = tokens_per_batch * hidden_dim * num_layers * bytes_per_param / 1e9

    total_gb = model_memory_gb + optimizer_memory_gb + activation_memory_gb

    return {
        "model_gb": f"{model_memory_gb:.1f}",
        "optimizer_gb": f"{optimizer_memory_gb:.1f}",
        "activation_gb": f"{activation_memory_gb:.1f}",
        "total_estimated_gb": f"{total_gb:.1f}",
        "fits_t4_15gb": total_gb < 14,
        "fits_a100_40gb": total_gb < 38,
    }
