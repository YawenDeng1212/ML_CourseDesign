"""
图像特征分析工具 - 用于指导数据增强策略
分析训练集和测试集的图像特征分布
"""
import os
import json
from PIL import Image
import numpy as np
from collections import defaultdict

def analyze_image(img_path):
    """分析单张图像的特征"""
    # 统一转为 RGB，避免 RGBA/CMYK 导致通道数不一致
    img = Image.open(img_path).convert("RGB")
    img_array = np.array(img)
    
    width, height = img.size
    aspect_ratio = width / height
    
    # 计算亮度 (转灰度)
    gray = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]
    
    brightness_mean = np.mean(gray)
    brightness_std = np.std(gray)
    
    # 计算颜色通道统计 (RGB)
    r_mean, g_mean, b_mean = np.mean(img_array, axis=(0,1))
    r_std, g_std, b_std = np.std(img_array, axis=(0,1))
    
    # 绿色优势程度 (植物特征)
    green_dominance = g_mean - (r_mean + b_mean) / 2
    
    return {
        'width': width,
        'height': height,
        'aspect_ratio': aspect_ratio,
        'brightness_mean': float(brightness_mean),
        'brightness_std': float(brightness_std),
        'r_mean': float(r_mean),
        'g_mean': float(g_mean),
        'b_mean': float(b_mean),
        'r_std': float(r_std),
        'g_std': float(g_std),
        'b_std': float(b_std),
        'green_dominance': float(green_dominance)
    }

def analyze_dataset(base_dir, is_train=True, sample_per_class=30):
    """分析数据集"""
    stats = defaultdict(list)
    
    if is_train:
        # 训练集: 每个类别采样
        classes = ['Black-grass', 'Common wheat', 'Loose Silky-bent', 'Scentless Mayweed', 'Sugar beet']
        for cls in classes:
            cls_dir = os.path.join(base_dir, cls)
            files = [f for f in os.listdir(cls_dir) if f.endswith('.png')][:sample_per_class]
            
            for fname in files:
                img_path = os.path.join(cls_dir, fname)
                try:
                    features = analyze_image(img_path)
                    for key, val in features.items():
                        stats[key].append(val)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
    else:
        # 测试集: 直接采样
        files = [f for f in os.listdir(base_dir) if f.endswith('.png')][:sample_per_class * 5]
        for fname in files:
            img_path = os.path.join(base_dir, fname)
            try:
                features = analyze_image(img_path)
                for key, val in features.items():
                    stats[key].append(val)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
    
    # 计算统计量
    summary = {}
    for key, values in stats.items():
        summary[key] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values))
        }
    
    return summary

def main():
    train_dir = r'E:\MLtask_2\neu-plant-seedling-classification-num2-2025\dataset-for-task2\train'
    test_dir = r'E:\MLtask_2\neu-plant-seedling-classification-num2-2025\dataset-for-task2\test'
    
    print("=" * 60)
    print("图像特征分析报告")
    print("=" * 60)
    
    print("\n[1] 训练集分析 (每类采样30张)...")
    train_stats = analyze_dataset(train_dir, is_train=True, sample_per_class=30)
    
    print("\n[2] 测试集分析 (采样150张)...")
    test_stats = analyze_dataset(test_dir, is_train=False, sample_per_class=30)
    
    # 保存结果
    results = {
        'train': train_stats,
        'test': test_stats
    }
    
    output_file = r'E:\MLtask_2\image_analysis_report.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存到: {output_file}")
    
    # 打印关键统计
    print("\n" + "=" * 60)
    print("关键统计对比 (Train vs Test)")
    print("=" * 60)
    
    metrics = ['width', 'height', 'aspect_ratio', 'brightness_mean', 'green_dominance']
    
    for metric in metrics:
        train_val = train_stats[metric]
        test_val = test_stats[metric]
        print(f"\n【{metric}】")
        print(f"  Train: {train_val['mean']:.2f} ± {train_val['std']:.2f}  [{train_val['min']:.0f}, {train_val['max']:.0f}]")
        print(f"  Test:  {test_val['mean']:.2f} ± {test_val['std']:.2f}  [{test_val['min']:.0f}, {test_val['max']:.0f}]")
        
        # 分布差异判断
        mean_diff = abs(train_val['mean'] - test_val['mean'])
        std_ratio = test_val['std'] / train_val['std'] if train_val['std'] > 0 else 1.0
        print(f"  差异: 均值差 {mean_diff:.2f}, 方差比 {std_ratio:.2f}")
    
    # 数据增强建议
    print("\n" + "=" * 60)
    print("数据增强策略建议")
    print("=" * 60)
    
    # 尺寸分析
    train_size_std = (train_stats['width']['std'] + train_stats['height']['std']) / 2
    test_size_std = (test_stats['width']['std'] + test_stats['height']['std']) / 2
    
    if test_size_std > train_size_std * 1.2:
        print("\n[尺寸变换] 测试集尺寸方差更大 -> 建议使用多尺度训练 (RandomResizedCrop scale=(0.7, 1.0))")
    else:
        print("\n[尺寸变换] 分布接近 -> 保守策略 (RandomResizedCrop scale=(0.85, 1.0))")
    
    # 纵横比分析
    train_ar_std = train_stats['aspect_ratio']['std']
    test_ar_std = test_stats['aspect_ratio']['std']
    
    if max(train_ar_std, test_ar_std) > 0.1:
        print("\n[几何变换] 纵横比变化大 -> 允许轻度旋转 (±6°) 和透视变换")
    else:
        print("\n[几何变换] 纵横比稳定 -> 最小旋转 (±4°), 无透视变换")
    
    # 亮度分析
    train_bright_std = train_stats['brightness_std']['mean']
    test_bright_std = test_stats['brightness_std']['mean']
    
    if abs(train_bright_std - test_bright_std) > 10:
        print(f"\n[亮度增强] 对比度差异明显 ({train_bright_std:.1f} vs {test_bright_std:.1f}) -> ColorJitter(brightness=0.3, contrast=0.3)")
    else:
        print(f"\n[亮度增强] 对比度接近 -> ColorJitter(brightness=0.2, contrast=0.2)")
    
    # 颜色分析
    train_green_dom = train_stats['green_dominance']['mean']
    test_green_dom = test_stats['green_dominance']['mean']
    
    if abs(train_green_dom - test_green_dom) > 5:
        print(f"\n[颜色增强] 绿色优势差异大 -> ColorJitter(saturation=0.3, hue=0.05)")
    else:
        print(f"\n[颜色增强] 颜色分布一致 -> ColorJitter(saturation=0.2, hue=0.02)")
    
    print("\n" + "=" * 60)
    print("推荐增强组合 (Conservative):")
    print("=" * 60)
    print("""
transforms.RandomResizedCrop(320, scale=(0.85, 1.0)),
transforms.RandomHorizontalFlip(p=0.5),
transforms.RandomRotation(degrees=4),
transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.1)
    """)
    
    print("\n分析完成!")

if __name__ == '__main__':
    main()
