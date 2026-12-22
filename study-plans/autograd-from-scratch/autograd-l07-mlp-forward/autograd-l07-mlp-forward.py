import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    L = len(weights)

    h = inputs[:]
    out = []

    for l in range(L):
        h = torch.tanh(weights[l] @ h + biases[l])
        out.append(h)

    return h, out

    
