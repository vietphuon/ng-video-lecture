"""Let's build GPT — progressive code-along milestones by Fang Nguyen."""

def _part_1_milestone():

    # === Part A: Data: tokenizer, split and batches (0:07:53) ===
    # --- Step A1: The vocabulary: every character in the text ---
    # Setup context from lecture:
    # text = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n"
    # your code: chars and vocab_size
    chars = sorted(list(set(text)))
    vocab_size = len(chars)

    # --- Step A2: encode and decode ---
    # your code: stoi, itos, encode and decode
    stoi = {c:idx for idx, c in enumerate(chars)}
    itos = {idx:c for c, idx in stoi.items()}

    print(stoi, '\n', itos)
    def encode(x: str)->list:
        out = []
        for c in x:
            out.append(stoi[c])
        return out

    print(encode('hear'))
    def decode(x: list)->str:
        out = []
        for c in x:
            out.append(itos[c])
        return "".join(out)

    print(decode([15, 13, 10, 23]))

    # FP
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join([itos[i] for i in l])


    # --- Step A3: The whole text as a tensor, split 90/10 ---
    # your code: data, n, train_data and val_data
    data = torch.tensor(encode(text))
    n = len(data)
    train_data  = data[:n*9//10]
    val_data = data[n*9//10:]

    # --- Step A4: get_batch: random chunks, targets shifted by one ---
    def get_batch(split, batch_size, block_size, device):
        data = train_data if split == "train" else val_data
        # your code: ix, the random start points, then x and y
        nbatch = len(data) // batch_size
        ix = torch.randint(len(data) - block_size, (batch_size,))
        print(ix, ix.shape)
        # print(torch.stack(ix), torch.stack(ix).shape)
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1:i+1+block_size] for i in ix])
        print(x.shape, x, '\n', y.shape, y)
        x, y = x.to(device), y.to(device)
        return x, y


def _part_2_milestone():

    # === Part B: The bigram model (0:22:11) ===
    # --- Step B1: Bigram: each token reads its logits off a table ---
    class BigramLanguageModel(nn.Module):

        def __init__(self, vocab_size):
            super().__init__()
            # your code: the lookup table, vocab_size x vocab_size
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets=None):
            # idx and targets are both (B,T) tensor of integers
            # your code: logits, read off the table
            logits = self.token_embedding_table(idx)
            print(idx.shape, logits.shape)
            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                logits = logits.view(B * T, C)
                targets = targets.view(B * T)
                loss = F.cross_entropy(logits, targets)
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, loss = self(idx)
                logits = logits[:, -1, :]  # focus only on the last time step: (B, C)
                probs = F.softmax(logits, dim=-1)  # (B, C)
                idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
                idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
            return idx

    # --- Step B2: The loss: reshape to (B*T, C) for cross_entropy ---
    class BigramLanguageModel(nn.Module):

        def __init__(self, vocab_size):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets=None):
            # idx and targets are both (B,T) tensor of integers
            logits = self.token_embedding_table(idx)  # (B,T,C)
            if targets is None:
                loss = None
            else:
                # your code: reshape for cross_entropy, then the loss
                print(logits.shape, targets.shape)
                B, T, C = logits.shape
                logits = logits.view(B*T, C)
                targets = targets.view(B*T)
                loss = F.cross_entropy(logits, targets)
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, loss = self(idx)
                logits = logits[:, -1, :]  # focus only on the last time step: (B, C)
                probs = F.softmax(logits, dim=-1)  # (B, C)
                idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
                idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
            return idx

    # --- Step B3: generate: add one sampled token at a time ---
    class BigramLanguageModel(nn.Module):

        def __init__(self, vocab_size):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets=None):
            # idx and targets are both (B,T) tensor of integers
            logits = self.token_embedding_table(idx)  # (B,T,C)
            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                logits = logits.view(B * T, C)
                targets = targets.view(B * T)
                loss = F.cross_entropy(logits, targets)
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                # your code: predict, keep the last step, softmax, sample, append
                # idx_cond = idx[:, -block_size:] # (B, T)
                logits, _ = self(idx) # (B, T, C)
                last_time_step = logits[:, -1, :] # (B, C)
                temperature = 1.0
                probs = F.softmax(last_time_step / temperature, dim=-1)
                next_idx = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, next_idx), dim=1)
            return idx

    # --- Step B4: Train the bigram model with AdamW and estimate_loss ---
    batch_size = 32
    block_size = 8
    max_iters = 3000
    eval_interval = 300
    learning_rate = 1e-2
    eval_iters = 200
    if _CA_SELFTEST_STEPS:
        max_iters = min(max_iters, _CA_SELFTEST_STEPS)
        eval_interval = max(1, max_iters // 2)
        eval_iters = 4

    @torch.no_grad()
    def estimate_loss(model):
        out = {}
        # your code: switch to eval(), average eval_iters losses for train and val, switch back to train()
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split, batch_size, block_size, device)
                logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()

        return out

    torch.manual_seed(1337)
    m = BigramLanguageModel(vocab_size).to(device)
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    before_txt = decode(m.generate(ctx, max_new_tokens=120)[0].tolist())

    # your code: create AdamW optimizer and run the training loop (emit _ca_tick at eval_interval)
    optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(m)
            _ca_tick(step, max_iters, losses["train"], losses["val"])
        xb, yb = get_batch("train", batch_size, block_size, device)
        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    after_txt = decode(m.generate(ctx, max_new_tokens=240)[0].tolist())
    _ca_sample(before_txt, after_txt)


def _part_3_milestone():

    # === Part C: The trick in self-attention (0:42:13) ===
    # --- Step C1: Version 1: average the past with two loops ---
    # Setup context from lecture:
    # import torch
    # import torch.nn as nn
    # from torch.nn import functional as F
    # 
    # torch.manual_seed(1337)
    # B, T, C = 4, 8, 2  # batch, time, channels
    # x = torch.randn(B, T, C)
    xbow = torch.zeros((B, T, C))
    for b in range(B):
        for t in range(T):
            # your code: xbow[b, t], the mean of x[b] up to and including t
            print(xbow[b, t].shape, x[b].shape, x[b][:t].shape)
            print(x[b][:t], x[0, 0])
            xbow[b, t] = x[b][:t+1].mean(dim=0, keepdim=False)

    # --- Step C2: Version 2: the same averages with one matmul ---
    # your code: wei, the averaging matrix, then xbow2
    wei = torch.tril(torch.ones(T, T))
    wei /= wei.sum(dim=1, keepdim=True)
    print(wei.shape, x.shape)
    xbow2 = wei @ x # (8, 8) @ (4, 8, 2) =bc= (4, 8, 8) @ (4, 8, 2) = (4, 8, 2)
    print(xbow2)

    # --- Step C3: Version 3: masked_fill and softmax ---
    # your code: wei from zeros, mask the future with -inf, softmax, then xbow3
    # naive mean x_i / x_j.sum() vs softmax e**x_i / (e**x_j).sum()
    # mean up to and incl t vs softmax up to and incl t
    wei = torch.zeros((T, T))
    tril = torch.tril(torch.ones(T, T))
    wei = wei.masked_fill(tril == 0, float("-inf"))
    wei = F.softmax(wei, dim=-1)
    xbow3 = wei @ x

    # --- Step C4: Version 4: affinities from queries and keys ---
    # your code: k and q for every token, then wei, the dot product of each query with each key
    # k, q, v (,32)->(,16); weight (16, 32) pytorch, forward will matmul transpose weight!!!
    #; x (4, 8, 32)
    # exp: q(x) = x @ q.weight.T = (4, 8, 32) @ (32, 16) = (4, 8, 32) @ (1, 32, 16) 
    # = (4, 8, 32) @ (4, 32, 16) = (4, 8, 16). Same for k, v (4, 8, 16)
    wei = query(x) @ key(x).mT # (x, 8, 8) = (4, 8, 16) @ (4, 16, 8); transpose T fixed batch dim(s)
    tril = torch.tril(torch.ones(T, T)) # (8, 8)
    wei = wei.masked_fill(tril == 0, float("-inf")) # -> wei = (x, 8, 8)
    wei = F.softmax(wei, dim=-1)

    v = value(x) # (4, 8, 16)
    out = wei @ v # (w1, w2 , 4) @ (4, 8, 16)


