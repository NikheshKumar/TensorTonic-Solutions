import torch
import torch.nn.functional as F

def unet_skip(x: list, weights: dict) -> dict:
    """
    Returns encoder, bottleneck, decoder, and output as nested lists.
    """
    x = torch.tensor(x, dtype=torch.float64)
    params = {}
    for name, layer in weights.items():
        params[name] = {k: torch.as_tensor(v, dtype=torch.float64)
                        for k, v in layer.items()}

    def conv_operation(z, name):
        p = params[name]
        W, b = p["weight"], p["bias"]
        s = W.shape[-1]
        return F.conv2d(z, W, b, padding=s // 2)

    def conv_transpose_operation(z, name):
        p = params[name]
        W, b = p["weight"], p["bias"]
        return F.conv_transpose2d(z, W, b, stride=2)

    def stacking_operation(z1,z2, dim):
        return torch.cat([z1,z2], dim=dim)

    encoder_block = F.relu(conv_operation(x, "enc1"))
    encoder_block = F.relu(conv_operation(encoder_block, "enc2"))

    pooling_block = F.max_pool2d(encoder_block, kernel_size=2, stride=2)

    bottleneck_block = F.relu(conv_operation(pooling_block, "bridge1"))
    bottleneck_block = F.relu(conv_operation(bottleneck_block, "bridge2"))

    upsampling = conv_transpose_operation(bottleneck_block, "up")

    stack_block = stacking_operation(upsampling, encoder_block, dim=1)

    decoder_block = F.relu(conv_operation(stack_block, "dec1"))
    decoder_block = F.relu(conv_operation(decoder_block, "dec2"))

    res = conv_operation(decoder_block, "out")

    return {"encoder":encoder_block.tolist(), "bottleneck":bottleneck_block.tolist(), "decoder":decoder_block.tolist(), "output":res.tolist()}
    
    