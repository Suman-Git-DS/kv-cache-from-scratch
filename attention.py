import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V):
    scores = Q @ K.T
    weights = F.softmax(scores, dim=-1)
    output = weights @ V
    return output, weights
