如何使用深度学习框架目标检测算法yolov8训练樱桃小目标检测数据集,识别真实场景中的樱桃目标检测
@[toc]
文章文字及代码仅供参考。
樱桃小目标检测数据集 1类 txt格式
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c0395ae211424cffbaaff217e7b78630.png)



数据集描述
：
① ​4804张樱桃图片，单类别标注
② ​txt格式标注，兼容YOLO等框架
③ ​科学划分：训练集（3266张）、验证集（933张）、测试集（468张）

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dce28c42ed9f432b812435777a8df4e5.png)


​标注格式：txt
​类别标签：
0: cherry（樱桃）
​数据来源：真实樱桃种植环境采集

从安装依赖、准备数据集、训练模型到构建 GUI 应用程序，并附上完整代码。我们将以 YOLOv8 为例

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3b804a910b00494cb062f1e62dea2d01.png)

## **一、安装依赖**

### 1. 安装 Python 和相关库
确保已安装 Python（推荐版本 3.8+），并安装以下依赖：

```bash
pip install torch torchvision ultralytics opencv-python matplotlib pyqt5
```

- `torch` 和 `torchvision`：深度学习框架。
- `ultralytics`：YOLOv8 的官方库。
- `opencv-python`：用于图像处理。
- `matplotlib`：用于可视化。
- `pyqt5`：用于构建 GUI 应用程序。

---

## **二、准备数据集**

### 1. 数据集目录结构
将樱桃小目标检测数据集按照以下格式组织：

```
cherry-dataset/
├── images/
│   ├── train/          # 训练集图片
│   ├── val/            # 验证集图片
│   └── test/           # 测试集图片
├── labels/
│   ├── train/          # 训练集标注文件（txt 格式）
│   ├── val/            # 验证集标注文件（txt 格式）
│   └── test/           # 测试集标注文件（txt 格式）
└── data.yaml           # 数据集配置文件
```

### 2. 创建 `data.yaml`
在 `cherry-dataset/` 目录下创建 `data.yaml` 文件，内容如下：

```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 1                   # 类别数量
names: ['cherry']       # 类别名称
```

---

## **三、训练模型**

### 1. 克隆 YOLOv8 项目
YOLOv8 的官方库是 `ultralytics`，直接通过以下命令安装：

```bash
pip install ultralytics
```

### 2. 开始训练
运行以下代码开始训练模型：

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 使用 YOLOv8 Nano 模型

# 训练模型
results = model.train(
    data='path/to/cherry-dataset/data.yaml',  # 数据集配置文件路径
    epochs=50,                                # 训练轮数
    imgsz=640,                                # 输入图片尺寸
    batch=16,                                 # 批量大小
    device='cuda' if torch.cuda.is_available() else 'cpu'  # 使用 GPU 或 CPU
)

# 保存训练结果
model.export(format='onnx')  # 导出为 ONNX 格式（可选）
```

---

## **四、评估模型**

### 1. 测试模型性能
运行以下代码进行模型评估：

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 测试模型
metrics = model.val(data='path/to/cherry-dataset/data.yaml')
print(f"mAP50: {metrics.box.map50}")  # 输出 mAP50 指标
```

---

## **五、构建 GUI 应用程序**

### 1. 创建 PyQt5 GUI
以下是一个简单的 GUI 示例，用于加载模型并检测图片中的樱桃目标。

```python
import sys
import cv2
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
from ultralytics import YOLO

class CherryDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO('runs/detect/train/weights/best.pt')  # 加载训练好的模型

    def initUI(self):
        self.setWindowTitle("樱桃目标检测")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel(self)
        self.label.setText("选择图片以检测樱桃目标")
        self.label.setAlignment(Qt.AlignCenter)

        self.button = QPushButton("选择图片", self)
        self.button.clicked.connect(self.load_image)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def load_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_path:
            image = cv2.imread(file_path)
            results = self.model(image)  # 进行目标检测
            annotated_image = results[0].plot()  # 绘制检测结果

            # 将 OpenCV 图像转换为 PyQt 图像
            height, width, channel = annotated_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(annotated_image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.label.setPixmap(QPixmap.fromImage(q_img))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = CherryDetectorApp()
    window.show()
    sys.exit(app.exec_())
```

---

## **六、运行应用程序**

1. 将上述代码保存为 `app.py`。
2. 确保已安装所有依赖库。
3. 在终端中运行以下命令启动 GUI 应用程序：

```bash
python app.py
```

---

## **七、总结**

以上是从安装依赖、准备数据集、训练模型到构建 GUI 应用程序的完整流程。可以根据实际需求调整参数，例如训练轮数、输入图片尺寸等。如果需要更复杂的 GUI 功能，可以进一步扩展 PyQt5 的界面设计。



