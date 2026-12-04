import torch


def precision_recall_f1(predicted: torch.Tensor, truth: torch.Tensor) -> dict:
    """
    Returns {"precision", "recall", "f1"} for frame-by-frame speech decisions, as Python floats.
    """
    tp = (predicted==1) & (truth==1)
    fp = (predicted==1) & (truth==0)
    tn = (predicted==0) & (truth==0)
    fn = (predicted==0) & (truth==1)

    eps = 1e-12

    precision = float(torch.sum(tp) / (torch.sum(tp) + torch.sum(fp))) if torch.sum(tp) + torch.sum(fp) > eps else 0.0
    recall = float(torch.sum(tp) / (torch.sum(tp) + torch.sum(fn))) if torch.sum(tp) + torch.sum(fn) > eps else 0.0
    f1 = 2*precision*recall / (precision + recall) if precision+recall > eps else 0.0

    return {"precision":precision, "recall":recall, "f1":f1}
