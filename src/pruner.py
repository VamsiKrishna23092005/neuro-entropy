import torch
import numpy as np

def calculate_layer_entropy(activations):
    """
    activations: Tensor of shape (batch, channels, h, w)
    Returns: Entropy per channel
    """
    # Handle flattening for 2D FC layers
    if len(activations.shape) == 2:
        b, c = activations.shape
        h, w = 1, 1
        activations = activations.view(b, c, h, w)
        
    # 1. Flatten spatial dimensions and normalize to a distribution
    # We use a Softmax over the spatial dimensions to treat it as a probability map
    b, c, h, w = activations.shape
    act_flat = activations.view(b, c, -1) 
    probs = torch.softmax(act_flat, dim=-1)
    
    # 2. Shannon Entropy: -sum(p * log(p))
    # We add a small epsilon to avoid log(0)
    entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)
    
    # 3. Average across the batch
    return torch.mean(entropy, dim=0) 
