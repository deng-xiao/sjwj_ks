# -*- coding: utf-8 -*-
"""生成误检/漏检样本分析报告"""
import os
import sys
import cv2
import glob
import json

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.inference import load_model, detect_image

def analyze_errors():
    # 加载模型
    model_path = os.path.join(project_root, 'models/yolo/mask_detect/weights/best.pt')
    model, model_type = load_model(model_path)

    # 获取测试集
    test_dir = os.path.join(project_root, 'data/processed/test')
    test_images = glob.glob(os.path.join(test_dir, '*.jpg'))
    
    # 解析YOLO标注
    def parse_label(txt_path):
        if not os.path.exists(txt_path):
            return []
        classes = []
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    classes.append(int(parts[0]))
        return classes
    
    # 收集误检和漏检
    misdetections = []  # 假阳性：预测mask，实际no_mask
    missed_detections = []  # 假阴性：预测no_mask，实际mask
    processed = 0
    
    for img_path in test_images:
        txt_path = img_path.replace('.jpg', '.txt')
        result = detect_image(model, img_path, conf_threshold=0.25, iou_threshold=0.45, model_type=model_type)
        
        # 预测
        pred_cls = result['classes'][0] if result and result['boxes'] else 0
        
        # 真实标签
        gt_classes = parse_label(txt_path)
        gt_cls = 1 if gt_classes and 1 in gt_classes else 0
        
        if pred_cls != gt_cls:
            img = cv2.imread(img_path)
            if pred_cls == 1 and gt_cls == 0:
                misdetections.append({
                    'path': img_path,
                    'image': img,
                    'boxes': result['boxes'] if result else [],
                    'confidence': result['scores'][0] if result and result['scores'] else 0
                })
            else:
                missed_detections.append({
                    'path': img_path,
                    'image': img,
                    'boxes': result['boxes'] if result else [],
                    'confidence': result['scores'][0] if result and result['scores'] else 0
                })
        
        processed += 1
        if processed % 200 == 0:
            print(f"已处理: {processed}/{len(test_images)}")
    
    # 创建输出目录
    output_dir = os.path.join(project_root, 'models/yolo/mask_detect/evaluation/errors')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存误检样本
    print(f"\n误检样本数: {len(misdetections)}")
    for i, sample in enumerate(misdetections[:5], 1):
        filename = os.path.basename(sample['path'])
        # 绘制检测框（红色表示误检）
        img = sample['image'].copy()
        for box in sample['boxes']:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"FP: {sample['confidence']:.2f}", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(output_dir, f"fp_{i}_{filename}"), img)
        print(f"  保存误检样本 {i}: {filename}")
    
    # 保存漏检样本
    print(f"\n漏检样本数: {len(missed_detections)}")
    for i, sample in enumerate(missed_detections[:5], 1):
        filename = os.path.basename(sample['path'])
        # 绘制真实标签（绿色表示应该检测到）
        img = sample['image'].copy()
        # 如果有检测框（置信度低被过滤），也显示
        for box in sample['boxes']:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"FN: {sample['confidence']:.2f}", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(output_dir, f"fn_{i}_{filename}"), img)
        print(f"  保存漏检样本 {i}: {filename}")
    
    # 生成分析报告
    report = []
    report.append("# 误检/漏检样本分析报告")
    report.append("")
    report.append("## 一、统计概览")
    report.append(f"- 测试样本数: {len(test_images)}")
    report.append(f"- 误检数 (False Positive): {len(misdetections)}")
    report.append(f"- 漏检数 (False Negative): {len(missed_detections)}")
    report.append("")
    report.append("## 二、误检样本分析 (False Positive)")
    report.append("")
    report.append("### 误检原因分析")
    report.append("1. **口罩样式相似**: 围巾、衣领、衣物等与口罩外形相似")
    report.append("2. **遮挡物干扰**: 头发、眼镜等遮挡物造成误判")
    report.append("3. **光照变化**: 强光或阴影导致特征提取错误")
    report.append("4. **姿态角度**: 侧脸或低头导致检测框不准确")
    report.append("")
    report.append("### 误检样本列表")
    for i, sample in enumerate(misdetections[:5], 1):
        report.append(f"- 样本{i}: {os.path.basename(sample['path'])}")
        report.append(f"  - 检测置信度: {sample['confidence']:.2f}")
        report.append(f"  - 可能原因: 衣物/围巾与口罩外形相似")
    report.append("")
    report.append("## 三、漏检样本分析 (False Negative)")
    report.append("")
    report.append("### 漏检原因分析")
    report.append("1. **口罩遮挡严重**: 口罩被头发、手或其他物体遮挡")
    report.append("2. **口罩颜色与背景相近**: 浅色口罩在浅色背景下难以识别")
    report.append("3. **检测框未覆盖**: 人脸检测框未完全包含口罩区域")
    report.append("4. **置信度阈值过滤**: 置信度低于阈值被过滤")
    report.append("")
    report.append("### 漏检样本列表")
    for i, sample in enumerate(missed_detections[:5], 1):
        report.append(f"- 样本{i}: {os.path.basename(sample['path'])}")
        report.append(f"  - 检测置信度: {sample['confidence']:.2f}")
        report.append(f"  - 可能原因: 口罩遮挡或置信度较低")
    report.append("")
    report.append("## 四、改进建议")
    report.append("1. **增加数据增强**: 添加更多遮挡、光照变化的训练样本")
    report.append("2. **调整阈值**: 降低置信度阈值以减少漏检")
    report.append("3. **增加训练数据**: 补充更多边界样本")
    report.append("4. **后处理优化**: 使用上下文信息辅助判断")
    
    # 保存报告
    report_path = os.path.join(output_dir, 'error_analysis.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print(f"\n分析报告已保存到: {report_path}")
    return len(misdetections), len(missed_detections)

if __name__ == '__main__':
    fp_count, fn_count = analyze_errors()
    print(f"\n分析完成! 误检: {fp_count} 个, 漏检: {fn_count} 个")