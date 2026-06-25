import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_loss_curve(history, save_path=None):
    plt.figure(figsize=(10, 6))
    plt.plot(history['loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curve')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(cm, classes, save_path=None):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    
    fmt = 'd'
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], fmt),
                 ha='center', va='center',
                 color='white' if cm[i, j] > thresh else 'black')
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_precision_recall_curve(precision, recall, save_path=None):
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, 'b-', linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True)
    
    ap = np.trapezoid(precision, recall)
    plt.text(0.6, 0.8, f'mAP = {ap:.4f}', fontsize=12)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def _draw_dashed_rect(image: np.ndarray, pt1: tuple, pt2: tuple,
                      color: tuple, thickness: int = 2, dash_len: int = 15,
                      gap_len: int = 8) -> None:
    """在图像上绘制虚线矩形框"""
    x1, y1 = pt1
    x2, y2 = pt2
    # 上边
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(image, (x, y1), (min(x + dash_len, x2), y1), color, thickness)
    # 下边
    for x in range(x1, x2, dash_len + gap_len):
        cv2.line(image, (x, y2), (min(x + dash_len, x2), y2), color, thickness)
    # 左边
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(image, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)
    # 右边
    for y in range(y1, y2, dash_len + gap_len):
        cv2.line(image, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)


def draw_bbox(image: np.ndarray, bboxes: list, labels: list, confidences: list) -> np.ndarray:
    image = image.copy()

    for bbox, label, conf in zip(bboxes, labels, confidences):
        x1, y1, x2, y2 = map(int, bbox)

        # sklearn 全图分类 → 虚线框 + 橙色系
        is_full_image = isinstance(label, str) and label.startswith('全图分类')
        if is_full_image:
            color = (0, 165, 255)  # 橙色
            _draw_dashed_rect(image, (x1, y1), (x2, y2), color, thickness=3)
        else:
            color = (0, 255, 0) if label == 'mask' else (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        text = f'{label}: {conf:.2f}'
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        text_x = x1
        text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20

        cv2.rectangle(image, (text_x, text_y - text_size[1] - 5),
                      (text_x + text_size[0], text_y + 5), color, -1)
        cv2.putText(image, text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return image


def visualize_results(image_path, detections, save_path=None):
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    bboxes = detections.get('boxes', [])
    classes = detections.get('classes', [])
    scores = detections.get('scores', [])
    class_names = detections.get('class_names', ['no_mask', 'mask'])
    
    labels = [class_names[c] for c in classes]
    
    image_with_boxes = draw_bbox(image, bboxes, labels, scores)
    
    if save_path:
        cv2.imwrite(save_path, image_with_boxes)
    
    return image_with_boxes


def plot_class_distribution(labels, class_names, save_path=None):
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(8, 6))
    colors = ['#e74c3c', '#2ecc71']
    bars = plt.bar([class_names[i] for i in unique], counts, color=colors[:len(unique)])
    
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{count}\n({count/len(labels)*100:.1f}%)',
                 ha='center', va='bottom')
    
    plt.xlabel('类别')
    plt.ylabel('数量')
    plt.title('测试集类别分布')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_metrics_bar(metrics, save_path=None):
    labels = ['准确率', '精确率', '召回率', 'F1-Score']
    values = [metrics.get('accuracy', 0), metrics.get('precision', 0), 
              metrics.get('recall', 0), metrics.get('f1_score', 0)]
    
    plt.figure(figsize=(10, 6))
    colors = ['#3498db', '#e67e22', '#9b59b6', '#1abc9c']
    bars = plt.bar(labels, values, color=colors)
    
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{value:.4f}', ha='center', va='bottom')
    
    plt.ylim(0, 1.1)
    plt.xlabel('指标')
    plt.ylabel('分数')
    plt.title('模型评估指标')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_html_report(report, save_dir, images=None):
    report_path = os.path.join(save_dir, 'evaluation_report.html')
    
    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>模型评估报告</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; background: #f5f7fa; padding: 20px; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); overflow: hidden; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; }}
        .header h1 {{ font-size: 28px; margin-bottom: 10px; }}
        .header p {{ opacity: 0.9; }}
        .section {{ padding: 25px; border-bottom: 1px solid #eee; }}
        .section:last-child {{ border-bottom: none; }}
        .section-title {{ color: #333; font-size: 20px; margin-bottom: 20px; padding-bottom: 10px; border-bottom: 2px solid #667eea; }}
        .metrics-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }}
        .metric-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; text-align: center; }}
        .metric-card .label {{ color: #666; font-size: 14px; margin-bottom: 8px; }}
        .metric-card .value {{ font-size: 28px; font-weight: bold; color: #667eea; }}
        .confusion-matrix {{ display: inline-block; margin: 20px 0; }}
        .confusion-matrix table {{ border-collapse: collapse; }}
        .confusion-matrix th, .confusion-matrix td {{ border: 1px solid #ddd; padding: 15px 20px; text-align: center; }}
        .confusion-matrix th {{ background: #f5f7fa; font-weight: bold; }}
        .confusion-matrix .tp {{ background: #d4edda; color: #155724; }}
        .confusion-matrix .tn {{ background: #d1ecf1; color: #0c5460; }}
        .confusion-matrix .fp {{ background: #fff3cd; color: #856404; }}
        .confusion-matrix .fn {{ background: #f8d7da; color: #721c24; }}
        .image-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; }}
        .image-item {{ text-align: center; }}
        .image-item img {{ max-width: 100%; height: auto; border-radius: 5px; }}
        .image-item .caption {{ font-size: 12px; color: #666; margin-top: 5px; }}
        .chart-container {{ text-align: center; margin: 20px 0; }}
        .chart-container img {{ max-width: 100%; height: auto; border-radius: 5px; }}
        .classification-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        .classification-table th, .classification-table td {{ border: 1px solid #ddd; padding: 12px; text-align: center; }}
        .classification-table th {{ background: #f5f7fa; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>口罩佩戴检测系统 - 模型评估报告</h1>
            <p>测试样本数: {report.get('total_samples', 0)} | 检测目标数: {report.get('total_detections', 0)}</p>
        </div>
        
        <div class="section">
            <h2 class="section-title">综合指标</h2>
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="label">准确率</div>
                    <div class="value">{report.get('accuracy', 0):.4f}</div>
                </div>
                <div class="metric-card">
                    <div class="label">精确率</div>
                    <div class="value">{report.get('precision', 0):.4f}</div>
                </div>
                <div class="metric-card">
                    <div class="label">召回率</div>
                    <div class="value">{report.get('recall', 0):.4f}</div>
                </div>
                <div class="metric-card">
                    <div class="label">F1-Score</div>
                    <div class="value">{report.get('f1_score', 0):.4f}</div>
                </div>
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">混淆矩阵</h2>
            <div class="confusion-matrix">
                <table>
                    <tr><th></th><th colspan="2">预测值</th></tr>
                    <tr>
                        <th rowspan="2">真实值</th>
                        <th>no_mask</th>
                        <th>mask</th>
                    </tr>
                    <tr>
                        <td><strong>no_mask</strong></td>
                        <td class="tn">{report.get('confusion_matrix', [[0,0],[0,0]])[0][0]}</td>
                        <td class="fp">{report.get('confusion_matrix', [[0,0],[0,0]])[0][1]}</td>
                    </tr>
                    <tr>
                        <td><strong>mask</strong></td>
                        <td class="fn">{report.get('confusion_matrix', [[0,0],[0,0]])[1][0]}</td>
                        <td class="tp">{report.get('confusion_matrix', [[0,0],[0,0]])[1][1]}</td>
                    </tr>
                </table>
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">可视化图表</h2>
            <div class="chart-container">
                <img src="confusion_matrix.png" alt="混淆矩阵">
            </div>
            <div class="chart-container">
                <img src="metrics_bar.png" alt="指标柱状图">
            </div>
            <div class="chart-container">
                <img src="precision_recall_curve.png" alt="PR曲线">
            </div>
            <div class="chart-container">
                <img src="class_distribution.png" alt="类别分布">
            </div>
        </div>
    </div>
</body>
</html>"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return report_path