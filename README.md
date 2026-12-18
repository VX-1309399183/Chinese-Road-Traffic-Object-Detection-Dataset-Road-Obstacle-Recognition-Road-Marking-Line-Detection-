@[toc]
# 中国道路交通目标检测数据集

本项目提供了一套面向国内城市道路场景的计算机视觉目标检测数据集，适配YOLO系列模型训练，可直接用于智能驾驶环境感知、交通参与者与道路标线识别任务。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cd369569dbe64393b6627c88cbb18924.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4066b7f424894e8f8a25a9d4a222f5d8.png)

## 📊 数据集概览

| 项目 | 说明 |
| :--- | :--- |
| **数据类别** | 25 类：机动车（轿车/卡车/巴士）、各类交通标线（车道线/停止线/斑马线/导向线等）、交通标识相关元素 |
| **数据规模** | 2780+ 张图像 |
| **数据格式** | YOLO 目标检测格式 |
| **核心应用价值** | 为智能驾驶、自动驾驶感知系统提供国内道路环境下车辆、车道线、交通标线的训练数据支撑，可用于车道保持、自动泊车、交通场景理解等任务 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/64d8afed796946ada2c48091cf400c34.png)

## 📌 数据说明

- **数据类别**：覆盖国内道路核心交通元素，包含3类机动车（轿车、卡车、巴士）、多种车道线/交通标线（公交专用道、交叉线、导流线、导向线、左转/右转/掉头/减速标线、停止线、斑马线、虚实线等），完整匹配国内城市道路场景。
- **数据规模**：图像数量为2780+张，能够满足目标检测模型的训练、验证与测试需求。
- **数据格式**：采用标准YOLO目标检测格式，每张图像对应同名标注文件，包含类别ID与归一化边界框坐标，开箱即用。

---

## 🚀 YOLOv26 目标检测训练与推理流程

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bc0ab2d33709413d99bbe68e44bd3119.png)
### 1. 数据集结构
```
china_traffic_dataset/
├── train/
│   ├── images/   # 训练集图像
│   └── labels/   # 训练集标注文件
├── val/
│   ├── images/   # 验证集图像
│   └── labels/   # 验证集标注文件
└── china_traffic.yaml  # 数据集配置文件
```

### 2. 配置文件 `china_traffic.yaml`（中文类别名）
```yaml
# 数据集根目录
path: ./china_traffic_dataset
# 训练集、验证集路径
train: train/images
val: val/images
# 类别数量与名称
nc: 25
names:
  0: 轿车
  1: 卡车
  2: 巴士
  3: （占位/背景类，根据实际标注调整）
  4: 公交专用道
  5: 交叉线
  6: 导流线
  7: 左导向线
  8: 左转线
  9: 车道线（lor）
  10: 禁止跨越线
  11: 导向线(r)
  12: 右导向线
  13: 右转线
  14: 导流线(rop)
  15: 左转待转线
  16: 减速线
  17: 右转待转线
  18: 停止线
  19: 直行线
  20: 掉头线
  21: 虚拟线
  22: 左虚拟线
  23: 双黄线
  24: 斑马线
```

### 3. 训练代码（带中文注释）
```python
from ultralytics import YOLO

# 加载预训练的YOLOv26模型权重
model = YOLO("yolov26n.pt")

# 启动模型训练
model.train(
    data="china_traffic.yaml", # 数据集配置文件路径
    epochs=100,                # 训练总轮数
    imgsz=640,                 # 输入图像尺寸
    batch=8,                   # 批次大小
    device="cuda"              # 使用GPU训练
)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6456ce6349b14702a5541d58330b660c.png)

### 4. 推理代码（带中文注释）
```python
from ultralytics import YOLO

# 加载训练好的模型权重
model = YOLO("runs/detect/train/weights/best.pt")

# 对单张图像进行检测推理
results = model("test_image.jpg", save=True)

# 打印检测结果信息
for result in results:
    print("检测到的目标类别：", result.boxes.cls)
    print("检测框坐标：", result.boxes.xyxy)
```

---

# 关键词：#中国道路交通检测 #目标检测 #智能驾驶感知 #车辆识别 #车道线检测 #交通标线识别 #左转线检测 #右转线检测 #斑马线识别 #YOLOv26 #计算机视觉数据集
