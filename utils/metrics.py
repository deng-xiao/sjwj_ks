import numpy as np


def calculate_iou(box1, box2):
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)

    inter_width = max(0, inter_x_max - inter_x_min)
    inter_height = max(0, inter_y_max - inter_y_min)
    inter_area = inter_width * inter_height

    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)

    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def compute_ap(recall, precision):
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])

    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])

    return ap


def calculate_map(detections, ground_truths, iou_threshold=0.5):
    if len(detections) == 0 or len(ground_truths) == 0:
        return 0.0

    detections = sorted(detections, key=lambda x: x['score'], reverse=True)
    
    tp = []
    fp = []
    
    gt_matched = set()
    
    for det in detections:
        det_box = det['bbox']
        det_class = det['class']
        
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(ground_truths):
            if gt_idx in gt_matched:
                continue
            if gt['class'] != det_class:
                continue
            
            iou = calculate_iou(det_box, gt['bbox'])
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_gt_idx >= 0:
            tp.append(1)
            fp.append(0)
            gt_matched.add(best_gt_idx)
        else:
            tp.append(0)
            fp.append(1)
    
    tp = np.array(tp)
    fp = np.array(fp)
    
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    eps = np.finfo(np.float64).eps
    recall = tp_cumsum / (len(ground_truths) + eps)
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + eps)
    
    ap = compute_ap(recall, precision)
    
    return ap


def calculate_confusion_matrix(predictions, labels):
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    tp = np.sum((predictions == 1) & (labels == 1))
    tn = np.sum((predictions == 0) & (labels == 0))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    return np.array([[tn, fp], [fn, tp]])


def calculate_accuracy(predictions, labels):
    predictions = np.array(predictions)
    labels = np.array(labels)
    return np.mean(predictions == labels)


def calculate_precision(predictions, labels):
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    
    if tp + fp == 0:
        return 0.0
    
    return tp / (tp + fp)


def calculate_recall(predictions, labels):
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    tp = np.sum((predictions == 1) & (labels == 1))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    if tp + fn == 0:
        return 0.0
    
    return tp / (tp + fn)


def calculate_f1_score(predictions, labels):
    precision = calculate_precision(predictions, labels)
    recall = calculate_recall(predictions, labels)
    
    if precision + recall == 0:
        return 0.0
    
    return 2 * precision * recall / (precision + recall)


def calculate_pr_curve(predictions, labels, confidences):
    sorted_indices = sorted(range(len(confidences)), key=lambda i: confidences[i], reverse=True)
    
    predictions_sorted = [predictions[i] for i in sorted_indices]
    labels_sorted = [labels[i] for i in sorted_indices]
    
    tp = []
    fp = []
    fn = []
    
    total_positives = sum(1 for l in labels if l == 1)
    
    for i in range(len(predictions_sorted)):
        tp_count = sum(1 for j in range(i + 1) if predictions_sorted[j] == 1 and labels_sorted[j] == 1)
        fp_count = sum(1 for j in range(i + 1) if predictions_sorted[j] == 1 and labels_sorted[j] == 0)
        fn_count = total_positives - tp_count
        
        tp.append(tp_count)
        fp.append(fp_count)
        fn.append(fn_count)
    
    precision = []
    recall = []
    
    for i in range(len(tp)):
        if tp[i] + fp[i] > 0:
            precision.append(tp[i] / (tp[i] + fp[i]))
        else:
            precision.append(0.0)
        
        if total_positives > 0:
            recall.append(tp[i] / total_positives)
        else:
            recall.append(0.0)
    
    return np.array(precision), np.array(recall)


def calculate_classification_report(predictions, labels):
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    tp = np.sum((predictions == 1) & (labels == 1))
    tn = np.sum((predictions == 0) & (labels == 0))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision_0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    precision_1 = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_0 = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    recall_1 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_0 = 2 * precision_0 * recall_0 / (precision_0 + recall_0) if (precision_0 + recall_0) > 0 else 0.0
    f1_1 = 2 * precision_1 * recall_1 / (precision_1 + recall_1) if (precision_1 + recall_1) > 0 else 0.0
    
    return {
        'accuracy': float(accuracy),
        'class_0': {
            'precision': float(precision_0),
            'recall': float(recall_0),
            'f1_score': float(f1_0),
            'support': int(np.sum(labels == 0))
        },
        'class_1': {
            'precision': float(precision_1),
            'recall': float(recall_1),
            'f1_score': float(f1_1),
            'support': int(np.sum(labels == 1))
        },
        'macro_avg': {
            'precision': float((precision_0 + precision_1) / 2),
            'recall': float((recall_0 + recall_1) / 2),
            'f1_score': float((f1_0 + f1_1) / 2),
            'support': int(len(labels))
        }
    }