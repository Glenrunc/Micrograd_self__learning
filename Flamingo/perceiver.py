import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, num_emb):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_emb, 4 * num_emb),
            nn.GELU(),
            nn.Linear(4 * num_emb, num_emb),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    def __init__(self, num_emb, num_heads):
        super().__init__()
        assert num_emb % num_heads == 0
        self.num_heads = num_heads
        self.head_size = num_emb // num_heads  # 1024 // 16 = 64 (Flamingo paper)

        # Q from latents, K/V from visual features — different sources
        self.query = nn.Linear(num_emb, num_emb, bias=False)
        self.key   = nn.Linear(num_emb, num_emb, bias=False)
        self.value = nn.Linear(num_emb, num_emb, bias=False)
        self.out_proj = nn.Linear(num_emb, num_emb, bias=False)

    def forward(self, latents, visual):
        B, R, D = latents.shape
        S = visual.shape[1]

        q = self.query(latents)  # (B, R, D)
        k = self.key(visual)     # (B, S, D)
        v = self.value(visual)   # (B, S, D)

        # split into heads
        q = q.view(B, R, self.num_heads, self.head_size).transpose(1, 2)  # (B, H, R, hs)
        k = k.view(B, S, self.num_heads, self.head_size).transpose(1, 2)  # (B, H, S, hs)
        v = v.view(B, S, self.num_heads, self.head_size).transpose(1, 2)  # (B, H, S, hs)

        x = F.scaled_dot_product_attention(q, k, v, is_causal=False)  # (B, H, R, hs)
        x = x.transpose(1, 2).contiguous().view(B, R, D)              # (B, R, D)
        return self.out_proj(x)


class PerceiverResampler(nn.Module):
    """
    The perceiver resampler allows for an unfix size input
    data to sum up this information to n token (64 for flamingo paper)
    """
    def __init__(self, num_layers, num_latent_vectors, num_emb, num_heads, max_T):
        super().__init__()
        self.time_embedding = nn.Embedding(max_T, num_emb)
        self.latents = nn.Parameter(torch.randn(num_latent_vectors, num_emb))

        self.layers = nn.ModuleList([
            nn.ModuleList([
                CrossAttention(num_emb, num_heads),
                nn.LayerNorm(num_emb),
                FeedForward(num_emb),
                nn.LayerNorm(num_emb),
            ])
            for _ in range(num_layers)
        ])

    def forward(self, xf):
        B, T, _, _ = xf.shape

        t_idx = torch.arange(T, device=xf.device)
        t_emb = self.time_embedding(t_idx).unsqueeze(1)  # (T, 1, num_emb)
        xf = (xf + t_emb).flatten(1, 2)                  # (B, T*S, num_emb)

        #Expand is not a copy in memory, all "clone" is pointing on the same data
        latents = self.latents.unsqueeze(0).expand(B, -1, -1)  # (B, 64, num_emb)

        for cross_attn, norm1, ff, norm2 in self.layers:
            latents = latents + cross_attn(norm1(latents), xf)
            latents = latents + ff(norm2(latents))

        return latents  # (B, 64, num_emb)


if __name__ == "__main__":
    # Flamingo paper config: d=1024, heads=16, layers=6, latents=64
    model = PerceiverResampler(
        num_layers=6,
        num_latent_vectors=64,
        num_emb=1024,
        num_heads=16,
        max_T=16,
    )
    xf = torch.randn(2, 4, 196, 1024)  # (B, T, S, d) — 4 frames, 196 patches
    out = model(xf)
    print(out.shape)  # (2, 64, 1024)
