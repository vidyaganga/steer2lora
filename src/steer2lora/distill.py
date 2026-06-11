"""LoRA distillation via AdamW.

Nanda et al. 2026: fine-tuning on system-prompted outputs causes the student
to learn the steering vector mediating that behavior via AdamW's per-parameter
learning rates amplifying consistent gradient signals.

AdamW is REQUIRED — SGD will not reproduce this effect.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm


def run_distillation(
    model,
    tokenizer,
    trajectories,
    output_dir: str,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    num_steps: int = 500,
    batch_size: int = 1,
    grad_accum_steps: int = 8,
    max_seq_len: int = 512,
    checkpoint_every: int = 100,
    device: str = "cuda",
    verbose: bool = True,
) -> str:
    """Fine-tune with LoRA on steered trajectories. Returns path to saved adapter."""
    from peft import LoraConfig, TaskType, get_peft_model

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=_get_target_modules(model),
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # AdamW required — see Nanda et al. 2026
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_steps, eta_min=learning_rate * 0.1
    )

    dataset = _build_dataset(trajectories, tokenizer, max_seq_len)
    if not dataset:
        raise ValueError("Empty dataset after tokenization.")

    model.train()
    global_step = 0
    optimizer.zero_grad()
    losses = []

    pbar = tqdm(total=num_steps, desc="Distilling", disable=not verbose)

    while global_step < num_steps:
        idx = global_step % len(dataset)
        input_ids, labels = dataset[idx]
        input_ids = input_ids.unsqueeze(0).to(device)
        labels = labels.unsqueeze(0).to(device)

        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss / grad_accum_steps
        loss.backward()
        losses.append(loss.item() * grad_accum_steps)

        if (global_step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        global_step += 1
        pbar.update(1)

        if global_step % 50 == 0:
            avg_loss = sum(losses[-50:]) / len(losses[-50:])
            pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

        if global_step % checkpoint_every == 0:
            ckpt_path = output_path / f"checkpoint-{global_step}"
            model.save_pretrained(ckpt_path)
            if verbose:
                print(f"\nCheckpoint saved: {ckpt_path}")

        torch.cuda.empty_cache()

    pbar.close()

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    meta = {
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "num_steps": num_steps,
        "final_loss": sum(losses[-10:]) / max(len(losses[-10:]), 1),
        "n_trajectories": len(trajectories),
    }
    (output_path / "distill_meta.json").write_text(json.dumps(meta, indent=2))

    if verbose:
        print(f"Adapter saved to {output_path}")

    return str(output_path)


def _build_dataset(
    trajectories,
    tokenizer,
    max_seq_len: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Tokenize trajectories into (input_ids, labels) pairs.

    Labels mask the prompt tokens with -100 so loss is only on response tokens.
    """
    import random

    dataset = []
    random.shuffle(trajectories)

    for traj in trajectories:
        full_text = traj.prompt + traj.response
        prompt_ids = tokenizer.encode(traj.prompt, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]

        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        labels = labels[:max_seq_len]
        full_ids = full_ids[:len(labels)]

        if len(full_ids) <= prompt_len:
            continue

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        label_ids = torch.tensor(labels, dtype=torch.long)
        dataset.append((input_ids, label_ids))

    return dataset


def _get_target_modules(model) -> list[str]:
    """Infer LoRA target module names from model architecture."""
    target_names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            last = name.split(".")[-1]
            # Standard attention + MLP projections
            if any(
                key in last
                for key in ["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj",
                            "query", "key", "value", "dense",
                            "query_key_value", "c_attn", "c_proj",
                            "fc1", "fc2"]
            ):
                target_names.add(last)

    if not target_names:
        # Fallback: target all Linear layers
        return ["q_proj", "v_proj"]

    return sorted(target_names)
