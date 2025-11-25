import os
import json
from dataclasses import dataclass
from typing import Dict, List
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


@dataclass
class RewardConfig:
    model_name: str = "distilgpt2"
    preference_dataset: str = "allenai/llama-3.1-tulu-3-8b-preference-mixture"
    output_dir: str = "/content/drive/MyDrive/A-RLHF/models/reward_model"
    max_length: int = 512
    batch_size: int = 4
    num_epochs: int = 3
    lr: float = 5e-5
    max_samples: int = 50000  # limit data for faster training


class RewardDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer, max_length):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        ex = self.data[idx]
        prompt = ex["prompt"]
        chosen = ex["chosen"]
        rejected = ex["rejected"]
        
        # data format might be a list
        if isinstance(chosen, list):
            chosen = self._messages_to_text(chosen)
        if isinstance(rejected, list):
            rejected = self._messages_to_text(rejected)
            

        chosen_text = f"Prompt: {prompt}\nResponse: {chosen}"
        chosen_enc = self.tokenizer(
            chosen_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        rejected_text = f"Prompt: {prompt}\nResponse: {rejected}"
        rejected_enc = self.tokenizer(
            rejected_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        return {
            "chosen_input_ids": chosen_enc["input_ids"].squeeze(0),
            "chosen_attention_mask": chosen_enc["attention_mask"].squeeze(0),
            "rejected_input_ids": rejected_enc["input_ids"].squeeze(0),
            "rejected_attention_mask": rejected_enc["attention_mask"].squeeze(0),
        }

    def _messages_to_text(self, messages):
        if isinstance(messages, str):
            return messages
        
        text_parts = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role and content:
                text_parts.append(f"{role.capitalize()}: {content}")
        
        return "\n\n".join(text_parts) if text_parts else ""


class DataCollator:
    
    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        
        # Each item in batch is a dict of tensors (already same shape because padding="max_length")
        # But we need tensors
        chosen_input_ids = torch.stack([item["chosen_input_ids"] for item in batch])
        chosen_attention_mask = torch.stack([item["chosen_attention_mask"] for item in batch])
        rejected_input_ids = torch.stack([item["rejected_input_ids"] for item in batch])
        rejected_attention_mask = torch.stack([item["rejected_attention_mask"] for item in batch])

        return {
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": chosen_attention_mask,
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": rejected_attention_mask,
        }


class RewardModelTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        chosen_ids = inputs['chosen_input_ids']
        rejected_ids = inputs['rejected_input_ids']
        chosen_mask = inputs['chosen_attention_mask']
        rejected_mask = inputs['rejected_attention_mask']
        
        chosen_rewards = model(
            input_ids=chosen_ids,
            attention_mask=chosen_mask
        ).logits.squeeze(-1)
        
        rejected_rewards = model(
            input_ids=rejected_ids,
            attention_mask=rejected_mask
        ).logits.squeeze(-1)
        
        # Pairwise ranking loss since we want chosen > rejected
        # Another way could be just binary cross entropy but this works better
        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
        
        with torch.no_grad():
            accuracy = (chosen_rewards > rejected_rewards).float().mean()
        
        return (loss, {"accuracy": accuracy}) if return_outputs else loss


def load_preference_data(dataset_name: str, max_samples: int = None):

    dataset = load_dataset(dataset_name, split="train")
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    data = []
    for ex in dataset:
        data.append({
            "prompt": ex.get("prompt", ""),
            "chosen": ex.get("chosen", []),
            "rejected": ex.get("rejected", [])
        })
    
    return data


def main():
    cfg = RewardConfig()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pref_data = load_preference_data(cfg.preference_dataset, cfg.max_samples)
    
    dataset = RewardDataset(pref_data, tokenizer, cfg.max_length)
    
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=1
    )
   
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.lr,
        logging_steps=100,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,  # Important! Don't auto-remove our custom columns
        report_to="none",
    )
   
    trainer = RewardModelTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=DataCollator(),
    )
   
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"Saved reward model to {cfg.output_dir}")


if __name__ == "__main__":
    main()