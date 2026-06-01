import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm

#Réplicabilité
torch.manual_seed(1337)
torch.set_float32_matmul_precision('high')

#Global parameters
batch_size = 64
context_size = 256
n_emb = 384
n_head = 6
n_layer = 6
dropout = 0.2
learning_rate = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Dataset():

    def __init__(self, file:str, context_size, batch_size, device):
        self.context_size = context_size
        self.batch_size = batch_size
        self.device = device

        with open(file, 'r', encoding='utf-8') as f:
            self.data = f.read()

        self.train = None
        self.test = None
        self.val = None

        self.vocab = sorted(list(set(self.data)))
        self.vocab_size = len(self.vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {v: k for k, v in self.stoi.items()}
        self.token = torch.tensor(self.encode(self.data), dtype=torch.long)

    def encode(self, text:str):
        return [self.stoi[c] for c in text]

    def decode(self, token:list):
        return ''.join([self.itos[i] for i in token])

    def split(self, s_train:float):
        """
        Split the tokenized dataset
        n_train : percentage of data we will take for train data (i.e val and test: (1 - n_train)//2)
        """
        assert s_train <= 1.0 and s_train > 0.0, "s_train is a float between 0.0 and 1.0"
        s_val = (1.0 - s_train) / 2
        s_test = 1.0 - s_train - s_val
        n_train = int(len(self.token) * s_train)
        n_test = int(len(self.token) * s_test)
        self.train = self.token[:n_train]
        self.test = self.token[n_train:n_train + n_test]
        self.val = self.token[n_train + n_test:]

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.train if split == 'train' else self.val
        ix = torch.randint(len(data) - self.context_size, (self.batch_size,))
        x = torch.stack([data[i:i+self.context_size] for i in ix])
        y = torch.stack([data[i+1:i+self.context_size+1] for i in ix])
        return x, y


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_emb, head_size, bias=False)
        self.query = nn.Linear(n_emb, head_size, bias=False)
        self.value = nn.Linear(n_emb, head_size, bias=False)

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        return F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout if self.training else 0.0,
            is_causal=True
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, nb_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(nb_head)])
        self.projection = nn.Linear(n_emb, n_emb)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.projection(out))


class FeedForward(nn.Module):
    def __init__(self, n_emb):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_emb, 4*n_emb),
            nn.GELU(),
            nn.Linear(4*n_emb, n_emb),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_emb, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_emb // n_head)
        self.ffd = FeedForward(n_emb)
        self.ln1 = nn.LayerNorm(n_emb)
        self.ln2 = nn.LayerNorm(n_emb)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffd(self.ln2(x))
        return x


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size, context_size):
        super().__init__()
        self.context_size = context_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_emb)
        self.position_embedding_table = nn.Embedding(context_size, n_emb)
        self.blocks = nn.Sequential(
            *[Block(n_emb, n_head) for _ in range(n_layer)],
            nn.LayerNorm(n_emb)
        )
        self.lm_head = nn.Linear(n_emb, vocab_size)
        self.lm_head.weight = self.token_embedding_table.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.context_size:])
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def train(model:nn.Module, epoch:int, optimizer:torch.optim.Optimizer,
          dataset:Dataset, device:torch.device,
          scheduler:torch.optim.lr_scheduler.LRScheduler=None) -> tuple:
    lossi = []
    eval_interval = 500

    for step in tqdm(range(epoch)):
        if step % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                xv, yv = dataset.get_batch('val')
                xv, yv = xv.to(device), yv.to(device)
                _, val_loss = model(xv, yv)
            tqdm.write(f"step {step}: val_loss={val_loss.item():.4f}")
            model.train()

        xt, yt = dataset.get_batch('train')
        xt, yt = xt.to(device), yt.to(device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xt, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        lossi.append(loss.item())

    return lossi, lossi[-1]


@torch.no_grad()
def generate(nb_caracters:int, model:nn.Module, device:torch.device, dataset:Dataset) -> str:
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    result = dataset.decode(model.generate(idx, nb_caracters)[0].tolist())
    model.train()
    return result


def main():
    data = Dataset("input.txt", context_size, batch_size, device)
    data.split(0.60)

    model = BigramLanguageModel(data.vocab_size, context_size)
    print(sum(p.nelement() for p in model.parameters()))
    model.to(device)
    model = torch.compile(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5000)

    _, final_loss = train(model, epoch=10000, optimizer=optimizer, dataset=data,
                          device=device, scheduler=scheduler)
    print(f"loss finale: {final_loss:.4f}")
    print(generate(1000, model, device, data))


if __name__ == '__main__':
    main()
