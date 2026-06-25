"""准备YOLO数据集"""
import shutil
from pathlib import Path
import random

random.seed(42)

raw_dir = Path('data/raw')
processed_dir = Path('data/processed')

# 清空并重建
for subdir in ['train', 'val', 'test']:
    dir_path = processed_dir / subdir
    if dir_path.exists():
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True)

# 获取所有图片
images = sorted(raw_dir.glob('*.jpg'))
print(f'总共 {len(images)} 张图片')

# 打乱并划分
random.shuffle(images)
train_count = int(len(images) * 0.7)
val_count = int(len(images) * 0.15)

train_images = images[:train_count]
val_images = images[train_count:train_count + val_count]
test_images = images[train_count + val_count:]

print(f'训练集: {len(train_images)} 张')
print(f'验证集: {len(val_images)} 张')
print(f'测试集: {len(test_images)} 张')

# 复制函数
def copy_images(image_list, dest_dir):
    for img in image_list:
        txt = img.with_suffix('.txt')
        shutil.copy(img, dest_dir / img.name)
        if txt.exists():
            shutil.copy(txt, dest_dir / txt.name)
    print(f'{dest_dir.name}: 完成 {len(image_list)} 张')

# 复制数据集
print('开始复制...')
copy_images(train_images, processed_dir / 'train')
copy_images(val_images, processed_dir / 'val')
copy_images(test_images, processed_dir / 'test')

# 验证
train_count = len(list((processed_dir / 'train').glob('*.jpg')))
val_count = len(list((processed_dir / 'val').glob('*.jpg')))
test_count = len(list((processed_dir / 'test').glob('*.jpg')))

print(f'\n最终统计:')
print(f'训练集: {train_count} 张')
print(f'验证集: {val_count} 张')
print(f'测试集: {test_count} 张')
print('数据集准备完成!')
