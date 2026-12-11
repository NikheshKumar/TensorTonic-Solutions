import torch

def assistant_only_sft_mask(
    input_ids: torch.Tensor, role_ids: torch.Tensor,
    attention_mask: torch.Tensor, assistant_role: int = 1,
) -> dict:
    """
    Returns a dict: labels (input token dtype), loss_mask (Boolean tensor).
    """
    B, L = input_ids.shape
    d = input_ids.device
    
    labels = torch.full_like(input_ids, fill_value=-100, dtype=input_ids.dtype, device=d)

    loss_mask = torch.zeros((B, L), dtype=torch.bool, device=d)

    src_attended = attention_mask[:, :-1].bool()

    target_attended = attention_mask[:, 1:].bool()

    target_nature = (role_ids[:, 1:] == assistant_role).bool()

    shifted_input = input_ids[:, 1:]

    valid_token= src_attended & target_attended & target_nature

    labels[:, :-1] = torch.where(valid_token, shifted_input, -100)

    loss_mask[:, :-1] = valid_token

    return {"labels":labels, "loss_mask":loss_mask}

    
