import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Layer Normalization operation.
    Applies normalization over a mini-batch of inputs.
    
    Mathematical formula: y = (x - E[x]) / sqrt(Var[x] + eps) * gamma + beta
    where E[x] is the mean, Var[x] is the variance, eps is a small constant for numerical stability,
    gamma is the weight parameter, and beta is the bias parameter.
    """
    def __init__(self, normalized_shape: list, eps: float = 1e-5, elementwise_affine: bool = True):
        """
        Initializes the LayerNorm model.

        Args:
            normalized_shape (list): Input shape from an expected input of size.
            eps (float, optional): A value added to the denominator for numerical stability. Defaults to 1e-5.
            elementwise_affine (bool, optional): A boolean value that when set to True, 
                this module has learnable per-element affine parameters. Defaults to True.
        """
        super(Model, self).__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Layer Normalization to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape [32, 128, 768].

        Returns:
            torch.Tensor: Normalized tensor with the same shape as input.
        """
        return self.layer_norm(x)

def get_inputs():
    """
    Generate random input tensors for the LayerNorm operator.
    
    Returns:
        list: A list containing the input tensor of shape [32, 128, 768] with dtype float32.
    """
    x = torch.rand(32, 128, 768, dtype=torch.float32)
    return [x]

def get_init_inputs():
    """
    Return initialization parameters for the LayerNorm model.
    
    Returns:
        list: A list containing [normalized_shape, eps, elementwise_affine].
    """
    return [[768], 1e-5, True]
