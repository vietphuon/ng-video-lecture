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


def _part_4_milestone():

    # === Part D: Position embeddings and one head (0:58:27) ===
    # --- Step D1: Token embeddings plus position embeddings ---
    # Setup context from lecture:
    # import torch
    # import torch.nn as nn
    # from torch.nn import functional as F
    # 
    # # a tiny config, so each run is fast; tokens are random ids, not Shakespeare
    # vocab_size = 65
    # batch_size = 4
    # block_size = 8
    # n_embd = 32
    # torch.manual_seed(1337)
    # xb = torch.randint(vocab_size, (batch_size, block_size))
    # yb = torch.randint(vocab_size, (batch_size, block_size))
    class BigramLanguageModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # (65, 32)
            self.position_embedding_table = nn.Embedding(block_size, n_embd) # (8, 32)
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape # (4, 5) and idx[i, j] an int in [0, 65)
            # your code: tok_emb, pos_emb and x, their sum
            tok_emb = self.token_embedding_table(idx) # (4, 5, 32)
            print(idx.shape, tok_emb.shape) 
            pos_emb = self.position_embedding_table(torch.arange(T))
            print(torch.arange(T), pos_emb.shape)
            x = tok_emb + pos_emb
            # print(pos_emb.shape, x.shape)
            logits = self.lm_head(x)  # (B,T,vocab_size)
            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
            return logits, loss

    # --- Step D2: Head: key, query, value and the tril buffer ---
    class Head(nn.Module):
        """ one head of self-attention """

        def __init__(self, head_size):
            super().__init__()
            # your code: key, query and value layers, and the tril buffer
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.key = nn.Linear(n_embd, head_size, bias=False) # (, n_embd) -> (, head_size)
            self.value = nn.Linear(n_embd, head_size, bias=False)

            tril = torch.tril(torch.ones(block_size, block_size))
            self.register_buffer("tril", tril)

        def forward(self, x):
            B, T, C = x.shape
            k = self.key(x)  # (B,T,hs)
            q = self.query(x)  # (B,T,hs)
            # compute attention scores ("affinities"), scaled by 1/sqrt(head_size)
            wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
            wei = F.softmax(wei, dim=-1)  # (B, T, T)
            # perform the weighted aggregation of the values
            v = self.value(x)  # (B,T,hs)
            out = wei @ v  # (B, T, hs)
            return out

    # --- Step D3: Head forward: scaled scores, mask, softmax ---
    class Head(nn.Module):
        """ one head of self-attention """

        def __init__(self, head_size):
            super().__init__()
            self.key = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        def forward(self, x):
            B, T, C = x.shape
            # your code: k, q, then wei: scaled scores, masked, softmax
            # perform the weighted aggregation of the values
            q = self.query(x)
            k = self.key(x) # (B,T,hs)
            wei = q @ k.transpose(-1, -2) * (q.shape[-1])**-0.5 # (B,T,hs) @ (B,hs,T) = (B,T,T)
            masked = self.tril[:T, :T] == 0
            wei.masked_fill_(masked, float("-inf"))
            wei = F.softmax(wei, dim=-1)
            v = self.value(x)  # (B,T,hs)
            out = wei @ v  # (B, T, hs)
            return out

    # --- Step D4: Train the 1-head self-attention model and beat bigram ---
    # Editable training knobs (Karpathy video defaults)
    batch_size = 32
    block_size = 8
    max_iters = 5000
    eval_interval = 500
    learning_rate = 1e-3
    n_embd = 32

    class SingleHeadLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            # your code: wire one Head of size n_embd into self.sa_head
            self.sa_head = Head(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            # your code: pass x through self.sa_head before lm_head
            x = self.sa_head(x)
            logits = self.lm_head(x)
            loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -block_size:])
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
            return idx

    torch.manual_seed(1337)
    m, before_txt, after_txt = run_train_loop(SingleHeadLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)


def _part_5_milestone():

    # === Part E: Multi-head attention (1:21:59) ===
    # --- Step E1: MultiHeadAttention: heads side by side ---
    class MultiHeadAttention(nn.Module):
        """ multiple heads of self-attention in parallel """

        def __init__(self, num_heads, head_size):
            super().__init__()
            # your code: self.heads, num_heads heads in a ModuleList
            self.heads = nn.ModuleList(Head(head_size) for _ in range(num_heads))
            print(self.heads)

        def forward(self, x):
            # your code: run every head and join the outputs on the channel dimension
            print(x.shape, (self.heads[0](x)).shape)
            outs = [head(x) for head in self.heads]
            out = torch.cat(outs, dim=-1)
            print(outs[0].shape, out.shape)
            return out

    # --- Step E2: Train 4-head MultiHeadAttention and compare ---
    # Editable training knobs
    batch_size = 32
    block_size = 8
    max_iters = 5000
    eval_interval = 500
    learning_rate = 1e-3
    n_embd = 32
    n_head = 4

    class MultiHeadLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # (, ) -> (, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd) # (, ) -> (, n_embd)
            # your code: replace single head with MultiHeadAttention(n_head, n_embd // n_head)
            self.sa_heads = MultiHeadAttention(n_head, n_embd // n_head) # -> (, n_embd // n_head * n_head)
            self.lm_head = nn.Linear(n_embd, vocab_size) # (, n_embd) -> (, vocab_sisze)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            x = self.sa_heads(x)
            logits = self.lm_head(x)
            loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -block_size:])
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
            return idx

    torch.manual_seed(1337)
    m, before_txt, after_txt = run_train_loop(MultiHeadLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)


def _part_6_milestone():

    # === Part F: Feed-forward (1:24:25) ===
    # --- Step F1: FeedFoward: a Linear and a ReLU per token ---
    # Setup context from lecture:
    # import torch
    # import torch.nn as nn
    # from torch.nn import functional as F
    # 
    # # a tiny config, so each run is fast; tokens are random ids, not Shakespeare
    # vocab_size = 65
    # batch_size = 4
    # block_size = 8
    # n_embd = 32
    # torch.manual_seed(1337)
    # xb = torch.randint(vocab_size, (batch_size, block_size))
    # yb = torch.randint(vocab_size, (batch_size, block_size))
    class FeedFoward(nn.Module):
        """ a simple linear layer followed by a non-linearity """

        def __init__(self, n_embd):
            super().__init__()
            self.net = nn.Sequential(
                # your code: a Linear from n_embd to n_embd, then a ReLU
                nn.Linear(n_embd, n_embd),
                nn.ReLU()
            )

        def forward(self, x):
            return self.net(x)

    # --- Step F2: Train Multi-Head + Feed-Forward and compare ---
    # Editable training knobs
    batch_size = 32
    block_size = 8
    max_iters = 5000
    eval_interval = 500
    learning_rate = 1e-3
    n_embd = 32
    n_head = 4

    class AttnFfwdLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.sa_heads = MultiHeadAttention(n_head, n_embd // n_head)
            # your code: attach FeedFoward(n_embd) as self.ffwd
            self.ffwd = FeedFoward(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            x = self.sa_heads(x)
            # your code: run self.ffwd(x) right after attention
            x = self.ffwd(x)
            logits = self.lm_head(x)
            loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -block_size:])
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
            return idx

    torch.manual_seed(1337)
    m, before_txt, after_txt = run_train_loop(AttnFfwdLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)


def _part_7_milestone():

    # === Part G: Blocks with residual connections (1:26:49) ===
    # --- Step G1: Block: attention then feed-forward, with residuals ---
    class Block(nn.Module):
        """ Transformer block: communication followed by computation """

        def __init__(self, n_embd, n_head):
            super().__init__()
            # your code: head_size, self.sa and self.ffwd
            head_size = n_embd // n_head
            self.sa = MultiHeadAttention(n_head, head_size)
            self.ffwd = FeedFoward(n_embd)

        def forward(self, x):
            # your code: attention, then feed-forward, each added back to x
            x = self.sa(x) + x
            x = self.ffwd(x) + x
            return x

    # --- Step G2: Train 3 Residual Blocks and see the big jump ---
    # Editable training knobs
    batch_size = 32
    block_size = 8
    max_iters = 5000
    eval_interval = 500
    learning_rate = 1e-3
    n_embd = 32
    n_head = 4
    n_layer = 3

    class ResidualBlocksLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            # your code: stack n_layer residual Blocks in nn.Sequential
            self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            x = self.blocks(x)
            logits = self.lm_head(x)
            loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -block_size:])
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
            return idx

    torch.manual_seed(1337)
    m, before_txt, after_txt = run_train_loop(ResidualBlocksLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)


def _part_8_milestone():

    # === Part H: LayerNorm (1:32:52) ===
    # --- Step H1: LayerNorm1d: normalize each row, not each column ---
    # Setup context from lecture:
    # import torch
    # import torch.nn.functional as F
    class LayerNorm1d:  # (used to be BatchNorm1d)

        def __init__(self, dim, eps=1e-5, momentum=0.1):
            self.eps = eps
            self.gamma = torch.ones(dim)
            self.beta = torch.zeros(dim)

        def __call__(self, x):
            # calculate the forward pass
            print(x.shape)
            x = self.gamma * x + self.beta
            # your code: xmean and xvar, now over each row
            xmean = x.mean(dim=-1, keepdim=True)
            xvar = x.var(dim=-1, keepdim=True)
            xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # normalize to unit variance
            self.out = self.gamma * xhat + self.beta
            return self.out

        def parameters(self):
            return [self.gamma, self.beta]

    # --- Step H2: Pre-norm: a LayerNorm before each sublayer ---
    class Block(nn.Module):
        """ Transformer block: communication followed by computation """

        def __init__(self, n_embd, n_head):
            super().__init__()
            head_size = n_embd // n_head
            self.sa = MultiHeadAttention(n_head, head_size)
            self.ffwd = FeedFoward(n_embd)
            # your code: two LayerNorms, ln1 and ln2
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)

        def forward(self, x):
            # your code: the two residual steps, each with a LayerNorm first
            print(x.shape)
            x = self.sa(self.ln1(x)) + x
            x = self.ffwd(self.ln2(x)) + x
            print(x.shape)
            return x

    # --- Step H3: Train Pre-Norm LayerNorm Blocks and compare ---
    # Editable training knobs
    batch_size = 32
    block_size = 8
    max_iters = 5000
    eval_interval = 500
    learning_rate = 1e-3
    n_embd = 32
    n_head = 4
    n_layer = 3

    class PreNormLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
            # your code: add the final LayerNorm self.ln_f
            self.ln_f = nn.LayerNorm(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            x = self.blocks(x)
            # your code: apply self.ln_f right before lm_head
            x = self.ln_f(x)
            logits = self.lm_head(x)
            loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -block_size:])
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
            return idx

    torch.manual_seed(1337)
    m, before_txt, after_txt = run_train_loop(PreNormLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)


def _part_9_milestone():

    # === Part I: The full GPT (1:37:50) ===
    # --- Step I1: n_layer Blocks and a final LayerNorm ---
    class GPTLanguageModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            # your code: self.blocks, n_layer Blocks in a row, and self.ln_f
            self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape

            # idx and targets are both (B,T) tensor of integers
            tok_emb = self.token_embedding_table(idx)  # (B,T,C)
            pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
            x = tok_emb + pos_emb  # (B,T,C)
            x = self.blocks(x)  # (B,T,C)
            x = self.ln_f(x)  # (B,T,C)
            logits = self.lm_head(x)  # (B,T,vocab_size)

            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                logits = logits.view(B * T, C)
                targets = targets.view(B * T)
                loss = F.cross_entropy(logits, targets)

            return logits, loss

    # --- Step I2: The full model's forward pass ---
    class GPTLanguageModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)  # final layer norm
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape

            # idx and targets are both (B,T) tensor of integers
            # your code: embeddings, blocks, final norm, logits
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            x = self.blocks(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)

            if targets is None:
                loss = None
            else:
                B, T, C = logits.shape
                logits = logits.view(B * T, C)
                targets = targets.view(B * T)
                loss = F.cross_entropy(logits, targets)

            return logits, loss

    # --- Step I3: generate: crop context to block_size ---
    class GPTLanguageModel(nn.Module):

        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)  # final layer norm
            self.lm_head = nn.Linear(n_embd, vocab_size)

        def forward(self, idx, targets=None):
            B, T = idx.shape

            # idx and targets are both (B,T) tensor of integers
            tok_emb = self.token_embedding_table(idx)  # (B,T,C)
            pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
            x = tok_emb + pos_emb  # (B,T,C)
            x = self.blocks(x)  # (B,T,C)
            x = self.ln_f(x)  # (B,T,C)
            logits = self.lm_head(x)  # (B,T,vocab_size)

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
                # your code: crop idx to the last block_size tokens and run self
                logits, _ = self(idx[:, -block_size:])
                logits = logits[:, -1, :]  # (B, C)
                probs = F.softmax(logits, dim=-1)  # (B, C)
                idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
                idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
            return idx

    # --- Step I4: Dropout in Head, MultiHeadAttention, and FeedFoward ---
    class Head(nn.Module):
        """ one head of self-attention """

        def __init__(self, head_size):
            super().__init__()
            self.key = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
            # your code: self.dropout on attention weights
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            B, T, C = x.shape
            k = self.key(x)
            q = self.query(x)
            wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
            wei = F.softmax(wei, dim=-1)
            # your code: apply dropout to wei
            wei = self.dropout(wei)
            v = self.value(x)
            out = wei @ v
            return out


    class MultiHeadAttention(nn.Module):
        """ multiple heads of self-attention in parallel """

        def __init__(self, num_heads, head_size):
            super().__init__()
            self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
            self.proj = nn.Linear(n_embd, n_embd)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            out = torch.cat([h(x) for h in self.heads], dim=-1)
            # your code: project out and apply dropout
            out = self.proj(out)
            out = self.dropout(out)
            return out


    class FeedFoward(nn.Module):
        """ a simple linear layer followed by a non-linearity """

        def __init__(self, n_embd):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.ReLU(),
                nn.Linear(4 * n_embd, n_embd),
                # your code: dropout at the end of FeedFoward
                nn.Dropout(dropout)
            )

        def forward(self, x):
            return self.net(x)

    # --- Step I5: Train the scaled GPT on M1 and compare the full ladder ---
    # Editable scaled GPT config (tuned for 8 GB M1 Air, ~8 min full run)
    batch_size = 32
    block_size = 128
    max_iters = 2000
    eval_interval = 250
    learning_rate = 3e-4
    # your code: set scaled model knobs (n_embd=256, n_head=4, n_layer=4, dropout=0.2)
    n_embd=256
    n_head=4
    n_layer=4
    dropout=0.2
    torch.manual_seed(1337)
    model = _build_scaled_gpt(n_embd, n_head, n_layer, block_size, dropout)
    m, before_txt, after_txt = run_train_loop(model, max_iters, eval_interval, learning_rate, batch_size, block_size, eval_iters=50)

    # --- Step I6: Train Karpathy's exact 10.7M GPT on Colab GPU ---
    # Karpathy's exact Video 7 GPU config (~10.7M params, ~2-4 min on Colab L4)
    eval_interval = 500
    learning_rate = 3e-4
    # your code: set Karpathy full GPU knobs (batch_size=64, block_size=256, max_iters=5000, n_embd=384, n_head=6, n_layer=6, dropout=0.2)
    batch_size = 64
    block_size = 256
    max_iters = 5000
    n_embd = 384
    n_head = 6
    n_layer = 6
    dropout = 0.2
    torch.manual_seed(1337)
    model = _build_scaled_gpt(n_embd, n_head, n_layer, block_size, dropout)
    m, before_txt, after_txt = run_train_loop(model, max_iters, eval_interval, learning_rate, batch_size, block_size, eval_iters=200)


