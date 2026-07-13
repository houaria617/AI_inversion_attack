import torch

def total_variation_loss(x):
    """Total variation loss for image smoothness."""
    return torch.mean(torch.abs(x[:,:,:-1] - x[:,:,1:])) + \
           torch.mean(torch.abs(x[:,:,:,:-1] - x[:,:,:,1:]))

def symmetry_loss(x):
    """Horizontal symmetry loss (face symmetry)."""
    flipped = torch.flip(x, [3])
    return torch.mean(torch.abs(x - flipped))

def l2_loss(x):
    """L2 norm of tensor."""
    return torch.norm(x)