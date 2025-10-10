import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import transformer_engine.pytorch as te
from transformer_engine.common import recipe
from datasets import load_dataset
from transformers import GPT2Tokenizer
from tqdm import tqdm
import math


# Model configuration for ~200M parameters
class GPTConfig:
    def __init__(self):
        self.vocab_size = 50257  # GPT-2 tokenizer vocab size
        self.n_layer = 12
        self.n_head = 12
        self.n_embd = 768
        self.block_size = 1024
        self.dropout = 0.1
        self.bias = True


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # Use Transformer Engine Linear layers for FP8
        self.c_attn = te.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = te.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Causal mask
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Causal self-attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = torch.nn.functional.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Use Transformer Engine Linear layers for FP8
        self.c_fc = te.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = te.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = te.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = te.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=te.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        print(f"Number of parameters: {self.get_num_params() / 1e6:.2f}M")

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, te.Linear)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        )
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss


def collate_fn(batch, tokenizer):
    """Custom collate function to convert dataset items to tensors"""
    input_ids = [torch.tensor(item["input_ids"], dtype=torch.long) for item in batch]

    # Find max length in batch (should already be <= block_size + 1 from tokenization)
    max_len = max(len(ids) for ids in input_ids)

    # Ensure max_len doesn't exceed block_size + 1
    max_len = min(max_len, tokenizer.model_max_length)

    # Pad sequences
    padded_ids = []
    for ids in input_ids:
        # Truncate if needed
        if len(ids) > max_len:
            ids = ids[:max_len]
        # Pad if needed
        if len(ids) < max_len:
            padding = torch.full(
                (max_len - len(ids),), tokenizer.pad_token_id, dtype=torch.long
            )
            ids = torch.cat([ids, padding])
        padded_ids.append(ids)

    # Create x (input) and y (target) by shifting
    x = torch.stack([ids[:-1] for ids in padded_ids])
    y = torch.stack([ids[1:] for ids in padded_ids])

    # Pad x and y to make sequence length divisible by 8 for FP8
    seq_len = x.shape[1]
    if seq_len % 8 != 0:
        pad_len = ((seq_len + 7) // 8) * 8 - seq_len
        x = torch.nn.functional.pad(x, (0, pad_len), value=tokenizer.pad_token_id)
        y = torch.nn.functional.pad(
            y, (0, pad_len), value=-1
        )  # Use -1 for ignore_index

    return x, y


def train():
    # Hyperparameters
    batch_size = 4
    learning_rate = 3e-4
    max_iters = 100000
    eval_interval = 1000
    eval_iters = 200
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    torch.manual_seed(42)

    # Initialize tokenizer
    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # Set pad token to eos token

    # Initialize model
    config = GPTConfig()
    model = GPT(config).to(device).to(dtype)

    # Load dataset
    train_dataset = load_dataset(
        "csv", data_files="wikipedia.csv", split="train", streaming=True
    )

    # Tokenize and prepare
    def prepare_dataset(examples):
        tokens = tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.block_size,
            padding=False,
        )
        return tokens

    train_dataset = train_dataset.map(
        prepare_dataset, batched=True, remove_columns=["text"]
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=lambda batch: collate_fn(batch, tokenizer),
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.1
    )

    # FP4 recipe for Transformer Engine
    fp4_format = recipe.Format.E2M1
    fp4_recipe = recipe.NVFP4BlockScaling(fp4_format=fp4_format)

    # Training loop with tqdm
    print("Starting training...")
    model.train()
    data_iter = iter(train_loader)

    # Create progress bar
    pbar = tqdm(range(max_iters), desc="Training", ncols=120)

    # Keep track of running loss for smoother display
    running_loss = 0.0
    log_interval = 100

    with te.fp8_autocast(enabled=True, fp8_recipe=fp4_recipe):
        for iter_num in pbar:
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            x, y = x.to(device), y.to(device)  # Keep x as long for embedding layer

            # Forward pass
            logits, loss = model(x, y)

            # Backward pass
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            # Update running loss
            running_loss += loss.item()

            # Update progress bar
            if (iter_num + 1) % log_interval == 0:
                avg_loss = running_loss / log_interval
                pbar.set_postfix(
                    {"loss": f"{avg_loss:.4f}", "lr": f"{learning_rate:.2e}"}
                )
                running_loss = 0.0

            # Evaluation
            if (iter_num + 1) % eval_interval == 0:
                model.eval()
                eval_losses = []

                # Evaluation progress bar
                eval_pbar = tqdm(
                    range(eval_iters), desc="Evaluating", leave=False, ncols=100
                )
                with torch.no_grad():
                    for _ in eval_pbar:
                        try:
                            x_eval, y_eval = next(data_iter)
                        except StopIteration:
                            data_iter = iter(train_loader)
                            x_eval, y_eval = next(data_iter)
                        x_eval, y_eval = x_eval.to(device), y_eval.to(device)
                        _, loss_eval = model(x_eval, y_eval)
                        eval_losses.append(loss_eval.item())
                        eval_pbar.set_postfix({"eval_loss": f"{loss_eval.item():.4f}"})

                avg_eval_loss = sum(eval_losses) / len(eval_losses)
                tqdm.write(f"Iter {iter_num + 1}: Eval loss: {avg_eval_loss:.4f}")
                model.train()

            # Save checkpoint
            if (iter_num + 1) % 5000 == 0:
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iter_num": iter_num + 1,
                    "config": config,
                }
                torch.save(checkpoint, f"checkpoint_{iter_num + 1}.pt")
                tqdm.write(f"✓ Saved checkpoint at iter {iter_num + 1}")

    pbar.close()
    print("Training completed!")


if __name__ == "__main__":
    train()
