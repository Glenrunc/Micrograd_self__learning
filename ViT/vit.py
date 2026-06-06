import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# ViT-Base 
HIDDEN_SIZE_D = 768 
LAYER_SIZE = 12 
HIDDEN_SIZE_MLP = 3072
HEAD_SIZE = 12
PATCH_SIZE = 14
BATCH_SIZE = 8
NUMBER_CLASS = 1000

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(HIDDEN_SIZE_D, head_size, bias=False)
        self.query = nn.Linear(HIDDEN_SIZE_D, head_size, bias=False)
        self.value = nn.Linear(HIDDEN_SIZE_D, head_size, bias=False)

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        return F.scaled_dot_product_attention(
            q, k, v,
            is_causal=False
        )
    
class MultiHeadAttention(nn.Module):
    def __init__(self, nb_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(nb_head)])
        self.projection = nn.Linear(HIDDEN_SIZE_D, HIDDEN_SIZE_D)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.projection(out)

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

class FeedForward(nn.Module):
    def __init__(self,n_emb):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_emb,HIDDEN_SIZE_MLP),
            nn.GELU(),
            nn.Linear(HIDDEN_SIZE_MLP,n_emb),
        )
    def forward(self,x):
        return(self.net(x))
    

class VIT(nn.Module):
    def __init__(self, img_size=224, in_channels=3):
        super().__init__()
        num_patches = (img_size // PATCH_SIZE) ** 2

        # project each patch (flattened pixels) to embedding dim
        self.patch_embed = nn.Conv2d(
            in_channels, HIDDEN_SIZE_D,
            kernel_size=PATCH_SIZE, stride=PATCH_SIZE
        )

        # learnable [CLS] token prepended to patch sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, HIDDEN_SIZE_D))

        # learnable position embedding for CLS + all patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, HIDDEN_SIZE_D))

        self.blocks = nn.Sequential(*[Block(HIDDEN_SIZE_D, HEAD_SIZE) for _ in range(LAYER_SIZE)])
        self.ln = nn.LayerNorm(HIDDEN_SIZE_D)
        self.head = nn.Linear(HIDDEN_SIZE_D, NUMBER_CLASS)

    def forward(self, x):
        B = x.shape[0]

        # (B, D, H/P, W/P) -> (B, num_patches, D)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)

        # prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = x + self.pos_embed
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False)
        x = self.ln(x)

        # classify using CLS token output
        return self.head(x[:, 0])
    
if __name__ == "__main__":
    vit = VIT()
    print(f'Nombre de paramètre de ViT Base -> {sum( p.nelement() for p in vit.parameters())/1_000_000:.0f}M')