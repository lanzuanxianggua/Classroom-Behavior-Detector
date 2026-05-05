from ultralytics.models import YOLO
import os
# 在代码中指定中文字体
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

if __name__ == '__main__':
    model = YOLO('yolo11n.pt')
    model.train(
        data='./data.yaml',
        epochs=300,                         # 训练总轮数
        patience=50,
        val=True,
        # conf=0.01,                           # 提高置信度阈值(默认0.001)，会降低召回率
        augment=True,                       # 启用数据增强
        cos_lr=True,
        lr0=0.0001,                          # 初始学习率，控制训练收敛速度
        lrf=0.01,                           # 最终学习率（相对于初始学习率的比例）
        momentum=0.937,                     # SGD优化器动量 动量参数，有助于跳出局部最优
        weight_decay=0.001,                # 权重衰减系数（正则化项），防止模型过拟合
        dropout=0.1,
        warmup_epochs=10,                   # 学习率预热轮数，避免训练初期不稳定
        warmup_momentum=0.8,                # 热身阶段动量值
        warmup_bias_lr=0.1,                 # 热身阶段偏置学习率
        # 数据增强参数
        mosaic=1.0,
        mixup=0.6,
        iou=0.3,
        copy_paste=0.5,
        box=7.5,                            # 边框损失权重
        cls=1.0,                            # 分类损失权重
        dfl=1.5,                            # 分布焦点损失权重
        batch=16,                            # 每次迭代处理的样本数量
        device='0',                         # 使用的设备 ('cpu' 或 GPU ID)
        imgsz=640,                          # 输入图像尺寸
        workers=8,                          # 数据加载时使用的进程数
        cache=True,                        # 是否缓存图像到内存中
        amp=True,                           # 是否启用自动混合精度训练
        project='runs/train',
        name='exp'
    )
