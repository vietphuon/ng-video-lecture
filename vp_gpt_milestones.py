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


