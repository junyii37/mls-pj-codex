import torch

# Small reference convolutions are faster and more predictable on one CPU thread.
torch.set_num_threads(1)
