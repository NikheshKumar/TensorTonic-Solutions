def nms(boxes: list, scores: list, iou_threshold: float) -> list:
    """
    Returns a list of retained indices.
    """
    # Write code here
    if not boxes or not scores:
        return []
    idx_sorted = sorted(range(len(scores)), key=lambda i:scores[i], reverse=True)
    
    new = [boxes[i] for i in idx_sorted]

    def area(A):
        return max(0, A[2]-A[0]) * max(0, A[3]-A[1])

    def iou(A, B):
        area_A = area(A)
        area_B = area(B)
        x_net = min(A[2], B[2]) - max(A[0], B[0])
        y_net = min(A[3], B[3]) - max(A[1], B[1])
        intersection = max(0, x_net) * max(0, y_net)
        return intersection / (area_A + area_B - intersection) if (area_A + area_B != intersection) else 0.0

    order_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    keep = []

    for i in order_idx:
        suppressed = False
        for k in keep:
            if iou(boxes[i], boxes[k]) >= iou_threshold:
                suppressed = True

        if not suppressed:
            keep.append(i)


    return keep