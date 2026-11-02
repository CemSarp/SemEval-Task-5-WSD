"""Inference-only copy of the notebook's model (cells 37 and 39) plus a loader for the trained weights.

The input template, marker handling and QuadPoolRegressor must stay identical to the notebook,
otherwise the checkpoint's parameter names or the learned behaviour no longer line up.
"""

import inspect
import re
from contextlib import nullcontext
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "microsoft/deberta-v3-large"
MAX_LENGTH = 144
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.1, "target_modules": ["query_proj", "key_proj", "value_proj", "dense"]}
MARKER_SEEDS = {"[PRE]": "context", "[HOM]": '"', "[END]": "finally"}


# ---------------------------------------------------------------- input template (notebook §5.1)
def mark_homonym(sentence, homonym):
    """Wrap the homonym in [HOM]; returns (text, 'exact' | 'fuzzy' | 'none')."""
    marked, hits = re.subn(rf"\b({re.escape(homonym)})\b", r"[HOM] \1 [HOM]", sentence, flags=re.IGNORECASE)
    if hits:
        return marked, "exact"
    words = re.findall(r"[\w'-]+", sentence)

    def ratio(word):
        return SequenceMatcher(None, word.lower(), homonym.lower()).ratio()

    best = max(words, key=ratio, default=None)
    if best is not None and ratio(best) >= 0.6:
        return re.sub(rf"\b({re.escape(best)})\b", r"[HOM] \1 [HOM]", sentence, count=1), "fuzzy"
    return sentence, "none"


def format_narrative(precontext, marked_sentence, ending):
    return " ".join(part for part in ("[PRE]", precontext, marked_sentence, "[END]", ending) if part)


def format_sense(word, gloss, example=""):
    text = f"{word}: {gloss}"
    if example and example.lower() != "nan":
        text += f". Example: {example}"
    return text


def build_inputs(precontext, sentence, ending, homonym, meaning, example=""):
    """One AmbiStory row -> (narrative, sense, how the homonym was marked)."""
    marked, how = mark_homonym(sentence.strip(), homonym.strip())
    narrative = format_narrative(precontext.strip(), marked, ending.strip())
    return narrative, format_sense(homonym.strip(), meaning.strip(), example.strip()), how


def calibrate_setup_means(predictions, setup_ids):
    """The notebook's label-free calibration: shift each setup so all setups share the global mean."""
    predictions = np.clip(np.asarray(predictions, dtype=np.float64), 1.0, 5.0)
    _, inverse = np.unique(setup_ids, return_inverse=True)
    setup_means = np.bincount(inverse, weights=predictions) / np.bincount(inverse)
    return np.clip(predictions - setup_means[inverse] + predictions.mean(), 1.0, 5.0)


# ---------------------------------------------------------------- model (notebook §5.3)
class QuadPoolRegressor(nn.Module):
    """Predict plausibility from global and narrative-boundary representations."""

    def __init__(self, encoder, lora_config):
        super().__init__()
        hidden_size = encoder.config.hidden_size
        self.encoder = get_peft_model(encoder, lora_config)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 4, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )
        self.pooling_mode = "quad"

    @staticmethod
    def _pool(hidden_states, mask, cls_fallback):
        weights = mask.unsqueeze(-1)
        pooled = (hidden_states * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return torch.where(mask.sum(dim=1, keepdim=True).eq(0), cls_fallback, pooled)

    def forward(self, input_ids, attention_mask, pre_mask, hom_mask, end_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state.float()
        cls = hidden[:, 0]
        if self.pooling_mode == "quad":
            features = torch.cat(
                [cls, self._pool(hidden, pre_mask, cls), self._pool(hidden, hom_mask, cls), self._pool(hidden, end_mask, cls)],
                dim=-1,
            )
        else:
            features = torch.cat([cls, cls, cls, cls], dim=-1)
        return self.head(features).squeeze(-1)


def pick_device(preference="auto"):
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PlausibilityModel:
    """Loads the base encoder, rebuilds the LoRA/QuadPool model and applies the checkpoint's EMA weights."""

    def __init__(self, weights_path, device="auto", progress=lambda message: None):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"weights not found: {self.weights_path}")
        self.device = pick_device(device)

        progress("Loading tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.tokenizer.add_tokens(list(MARKER_SEEDS), special_tokens=True)
        self.pre_id, self.hom_id, self.end_id = self.tokenizer.convert_tokens_to_ids(list(MARKER_SEEDS))

        progress("Loading DeBERTa-v3-large (first run downloads ~0.9 GB)")
        encoder = AutoModel.from_pretrained(MODEL_NAME).float()
        if len(self.tokenizer) > encoder.get_input_embeddings().num_embeddings:
            encoder.resize_token_embeddings(len(self.tokenizer))
        self._seed_marker_embeddings(encoder)
        kwargs = {"task_type": TaskType.FEATURE_EXTRACTION, "bias": "none", **LORA}
        if "trainable_token_indices" not in inspect.signature(LoraConfig).parameters:
            raise RuntimeError("peft >= 0.15 is required (the checkpoint has trainable marker embeddings)")
        kwargs["trainable_token_indices"] = [self.pre_id, self.hom_id, self.end_id]

        progress("Applying LoRA adapters and trained weights")
        self.model = QuadPoolRegressor(encoder, LoraConfig(**kwargs))
        payload = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        snapshot = payload["tensors"]["snapshot"]
        self._load_ema(snapshot["ema"])
        self.model.to(self.device).eval()
        self.meta = {"checkpoint": self.weights_path.name, "device": self.device.type, "tensors": len(snapshot["ema"])}
        progress("Ready")

    @torch.no_grad()
    def _seed_marker_embeddings(self, encoder):
        weight = encoder.get_input_embeddings().weight
        for marker, seed_text in MARKER_SEEDS.items():
            seed_ids = self.tokenizer(seed_text, add_special_tokens=False)["input_ids"]
            if seed_ids:
                weight[self.tokenizer.convert_tokens_to_ids(marker)] = weight[seed_ids].mean(dim=0)

    @torch.no_grad()
    def _load_ema(self, ema_state):
        parameters = dict(self.model.named_parameters())
        unknown = sorted(set(ema_state) - set(parameters))
        missing = sorted(name for name, p in parameters.items() if p.requires_grad and name not in ema_state)
        if unknown or missing:
            raise KeyError(f"checkpoint does not match the model: unknown={unknown[:3]} missing={missing[:3]}")
        for name, value in ema_state.items():
            parameters[name].copy_(value)

    def _autocast(self):
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    @torch.inference_mode()
    def score(self, narratives, senses, batch_size=12):
        """Raw EMA scores clipped to 1-5, in input order."""
        scores = []
        for start in range(0, len(narratives), batch_size):
            encoded = self.tokenizer(
                narratives[start : start + batch_size], senses[start : start + batch_size],
                truncation="longest_first", padding=True, max_length=MAX_LENGTH, return_tensors="pt",
            )
            ids = encoded["input_ids"]
            batch = {
                "input_ids": ids,
                "attention_mask": encoded["attention_mask"],
                "pre_mask": ids.eq(self.pre_id).float(),
                "hom_mask": ids.eq(self.hom_id).float(),
                "end_mask": ids.eq(self.end_id).float(),
            }
            batch = {name: value.to(self.device) for name, value in batch.items()}
            with self._autocast():
                scores.append(self.model(**batch).float().cpu())
        return np.clip(torch.cat(scores).numpy().astype(np.float64), 1.0, 5.0)

    def token_count(self, narrative, sense):
        return len(self.tokenizer(narrative, sense)["input_ids"])
