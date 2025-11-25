import os
import random
import json
from dataclasses import dataclass
from typing import List
from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)


@dataclass
class PPOConfig:
    sft_dir: str = "/content/drive/MyDrive/A-RLHF/models/sft"
    reward_dir: str = "/content/drive/MyDrive/A-RLHF/models/reward_model"
    save_dir: str = "/content/drive/MyDrive/A-RLHF/models/rlhf_policy"
    preference_dataset: str = "allenai/llama-3.1-tulu-3-8b-preference-mixture"
    prompt_max_len: int = 128
    max_new_tokens: int = 64
    batch_size: int = 4
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    kl_coef: float = 0.1
    gamma: float = 0.99  # Discount factor for returns
    lr: float = 1e-5
    train_steps: int = 50
    max_prompts: int = None  # Limit number of prompts for faster training


class GPT2PolicyWithValue(nn.Module):
   
    def __init__(self, model_name_or_path: str):
        super().__init__()
        self.lm = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        hidden_size = self.lm.config.n_embd
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        logits = outputs.logits
        last_hidden = outputs.hidden_states[-1]
        values = self.value_head(last_hidden).squeeze(-1)
        return logits, values


def load_prompts_from_preference_dataset(dataset_name: str, max_prompts: int = None) -> List[str]:
   
    dataset = load_dataset(dataset_name, split="train")
    
    # Extract unique prompts
    prompts = []
    seen = set()
    for ex in dataset:
        prompt = ex.get("prompt", "")
        if prompt and prompt not in seen:
            prompts.append(prompt)
            seen.add(prompt)
            
            if max_prompts and len(prompts) >= max_prompts:
                break
    
    return prompts


def sample_prompts(prompts: List[str], batch_size: int) -> List[str]:
    return random.sample(prompts, k=min(batch_size, len(prompts)))


@torch.no_grad()
def rollout(cfg: PPOConfig, policy, ref_policy, reward_model, tokenizer, prompts: List[str]):

    texts = sample_prompts(prompts, cfg.batch_size)
    enc = tokenizer(
        texts,
        padding="max_length",
        max_length=cfg.prompt_max_len,
        truncation=True,
        return_tensors="pt",
    )

    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    B = input_ids.size(0)

    all_logprobs = []
    all_ref_logprobs = []
    all_values = []
    actions_per_step = []

    for _ in range(cfg.max_new_tokens):
        logits, values = policy(input_ids, attention_mask=attention_mask) # policy here is llm model
        logits_step = logits[:, -1, :] # current predicted token [B, tokens, d_embed]
        values_step = values[:, -1] # current predicted value [B, tokens]

        dist = Categorical(logits=logits_step)
        actions = dist.sample()  # Sample action from current policy
        logprobs = dist.log_prob(actions)

        ref_logits = ref_policy(input_ids=input_ids, attention_mask=attention_mask)
        ref_logits_step = ref_logits.logits[:, -1, :] # current predicted token by ref model

        ref_dist = Categorical(logits=ref_logits_step)
        ref_logprobs = ref_dist.log_prob(actions)

        all_logprobs.append(logprobs)
        all_ref_logprobs.append(ref_logprobs)
        all_values.append(values_step)
        actions_per_step.append(actions)

        
        actions_unsq = actions.unsqueeze(-1) 
        input_ids = torch.cat([input_ids, actions_unsq], dim=1) # Append action to current sequence
        new_attn = torch.ones(B, 1, device=device, dtype=attention_mask.dtype)
        attention_mask = torch.cat([attention_mask, new_attn], dim=1)

    responses = torch.stack(actions_per_step, dim=1)
    logprobs = torch.stack(all_logprobs, dim=1)
    ref_logprobs = torch.stack(all_ref_logprobs, dim=1)
    values = torch.stack(all_values, dim=1)

    full_seq = input_ids
    full_mask = attention_mask

    rew_outputs = reward_model(
        input_ids=full_seq,
        attention_mask=full_mask,
    )
    final_rewards = rew_outputs.logits.squeeze(-1)  # [B]

    
    rewards_per_token = torch.zeros(B, cfg.max_new_tokens, device=device)
    rewards_per_token[:, -1] = final_rewards # Apply reward only to final token
    kl_penalty = cfg.kl_coef * (logprobs - ref_logprobs)
    adjusted_rewards = rewards_per_token - kl_penalty

    batch = {
        "prompts": enc["input_ids"].to(device),
        "responses": responses,
        "logprobs": logprobs,
        "ref_logprobs": ref_logprobs,
        "values": values,
        "rewards": adjusted_rewards,
    }
    return batch


def compute_returns_and_advantages(rewards, values, gamma=0.99):
    
    B, T = rewards.shape
    returns = torch.zeros_like(rewards)

    running_return = torch.zeros(B, device=rewards.device)
    for t in reversed(range(T)):
        running_return = rewards[:, t] + gamma * running_return  # returns backwards using Bellman equation
        returns[:, t] = running_return

    advantages = returns - values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return returns, advantages


def ppo_update(cfg: PPOConfig, policy, optimizer, batch, tokenizer):
    
    old_logprobs = batch["logprobs"].detach()
    advantages = batch["advantages"].detach()
    returns = batch["returns"].detach()  # for value loss
    prompts = batch["prompts"]
    responses = batch["responses"]

    B, T = responses.shape
    P = prompts.shape[1]

    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0

    for epoch in range(cfg.ppo_epochs):
       
        prompts_mask = (prompts != tokenizer.pad_token_id).long()
        resp_mask = torch.ones_like(responses)
        attention_mask = torch.cat([prompts_mask, resp_mask], dim=1)

        input_ids = torch.cat([prompts, responses], dim=1)

        logits, values_full = policy(input_ids, attention_mask=attention_mask)
        logits_resp = logits[:, P:P+T, :]  # logits for response tokens
        values_resp = values_full[:, P:P+T]  # values for response tokens

        dist = Categorical(logits=logits_resp)
        logprobs_new = dist.log_prob(responses)

        ratio = (logprobs_new - old_logprobs).exp()
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages
        policy_loss = -torch.mean(torch.min(unclipped, clipped))
        value_loss = F.mse_loss(values_resp, returns)

        loss = policy_loss + 0.5 * value_loss # KL already incorporated in rewards

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        total_policy_loss += policy_loss.item()
        total_value_loss += value_loss.item()

    return (
        total_loss / cfg.ppo_epochs,
        total_policy_loss / cfg.ppo_epochs,
        total_value_loss / cfg.ppo_epochs,
    )


def main():
    cfg = PPOConfig()

    tokenizer = AutoTokenizer.from_pretrained(cfg.sft_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = GPT2PolicyWithValue(cfg.sft_dir, local_files_only=True).to(device)
    ref_policy = AutoModelForCausalLM.from_pretrained(cfg.sft_dir, local_files_only=True).to(device)
    reward_model = AutoModelForSequenceClassification.from_pretrained(cfg.reward_dir, local_files_only=True).to(device)

    ref_policy.eval() # Freeze reference policy
    reward_model.eval() # Freeze rreward model
    for p in ref_policy.parameters():
        p.requires_grad = False
    for p in reward_model.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    prompts_list = load_prompts_from_preference_dataset(
        cfg.preference_dataset, 
        cfg.max_prompts
    )

    for step in range(cfg.train_steps):
        batch = rollout(cfg, policy, ref_policy, reward_model, tokenizer, prompts_list)
        returns, advantages = compute_returns_and_advantages(
            batch["rewards"],
            batch["values"],
            gamma=cfg.gamma
        )
        batch["returns"] = returns
        batch["advantages"] = advantages

        loss, policy_loss, value_loss = ppo_update(cfg, policy, optimizer, batch, tokenizer)
        if step % 5 == 0:
            avg_reward = batch["rewards"].sum(dim=1).mean().item()
            print(f"step {step:03d} | loss {loss:.4f} | policy_loss {policy_loss:.4f} | "
                  f"value_loss {value_loss:.4f} | avg_reward {avg_reward:.4f}")

    os.makedirs(cfg.save_dir, exist_ok=True)
    policy.lm.save_pretrained(cfg.save_dir)
    tokenizer.save_pretrained(cfg.save_dir)
    print(f"Saved policy to {cfg.save_dir}")


if __name__ == "__main__":
    main()