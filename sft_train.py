import os
from dataclasses import dataclass
from typing import Dict, List
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)


@dataclass
class SFTConfig:
    model_name: str = "distilgpt2"
    dataset_name: str = "allenai/tulu-3-sft-personas-instruction-following"
    output_dir: str = "/content/drive/MyDrive/A-RLHF/models/sft"
    max_length: int = 512
    batch_size: int = 4
    num_epochs: int = 3
    lr: float = 5e-5
    warmup_steps: int = 100
    save_steps: int = 500
    logging_steps: int = 100


def format_example(example):
    
    messages = example.get("messages", [])
    
    conversation_parts = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        
        if role == "user":
            conversation_parts.append(f"User: {content}")
        elif role == "assistant":
            conversation_parts.append(f"Assistant: {content}")
        elif role == "system":
            conversation_parts.append(f"System: {content}")
    
    text = "\n\n".join(conversation_parts)
    
    return {"text": text}


def main():
    cfg = SFTConfig()
    
    
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dataset = load_dataset(cfg.dataset_name, split="train")
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
  
    def tokenize_function(examples: Dict[str, List[str]]):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=cfg.max_length,
            padding=False,  # Dynamic padding handled by data collator
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing"
    )
    
    
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.lr,
        warmup_steps=cfg.warmup_steps,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_strategy="steps",
        fp16=torch.cuda.is_available(),
        gradient_accumulation_steps=1,
        dataloader_num_workers=4,
        remove_unused_columns=True,
        report_to="none",
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"Saved SFT model to {cfg.output_dir}")


if __name__ == "__main__":
    main()