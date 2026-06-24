import torch

class KVCache:
    def __init__(self):
        self.K = []
        self.V = []

    def append(self, K_t, V_t):
        self.K.append(K_t)
        self.V.append(V_t)

    def get(self):
        K_all = torch.cat(self.K, dim=0)
        V_all = torch.cat(self.V, dim=0)
        return K_all, V_all

    def __len__(self):
        return len(self.K)
