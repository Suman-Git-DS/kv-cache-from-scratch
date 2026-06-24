import torch
import torch.nn as nn
from attention import scaled_dot_product_attention
from kv_cache import KVCache

torch.manual_seed(42)
d_model = 4

W_Q = nn.Linear(d_model, d_model, bias=False)
W_K = nn.Linear(d_model, d_model, bias=False)
W_V = nn.Linear(d_model, d_model, bias=False)

tokens = {
    "Ram": torch.randn(d_model),
    "is": torch.randn(d_model),
    "a": torch.randn(d_model),
    "good": torch.randn(d_model),
    "boy": torch.randn(d_model),
}

cache = KVCache()

for word, x in tokens.items():
    x = x.unsqueeze(0)

    Q = W_Q(x)
    K = W_K(x)
    V = W_V(x)

    cache.append(K, V)
    K_all, V_all = cache.get()

    output, weights = scaled_dot_product_attention(Q, K_all, V_all)

    print(f"\nWord: {word}")
    print("Cache size:", len(cache))
    print("Output:", output.detach().numpy())
