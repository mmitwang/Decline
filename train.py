from ultralytics import YOLO

if __name__ == '__main__':
        # 加载模型
        model = YOLO("yolo11n.pt")  # 使用预训练模型
        # 训练模型
        results = model.train(
        data="datasets/dataset/data.yaml",  # 数据集配置文件
        epochs=200,  # 训练轮数
        imgsz=640,  # 输入图片大小[640,480]
        batch=0.5,  # 批量大小
        device="0",  # 使用 GPU（"0" 表示第一个 GPU，"cpu" 表示 CPU）
        workers=4
        #augment=True,  # 启用数据增强
        #lr0=0.05,  # 初始学习率
        #lrf=0.1,  # 最终学习率（lr0 * lrf）
    )