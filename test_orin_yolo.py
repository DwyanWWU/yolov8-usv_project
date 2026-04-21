import torch
from ultralytics import YOLO
import time
import cv2
import numpy as np

def test_inference():
    # 1. 检查 CUDA 环境（Orin Nano 的灵魂）
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"📡 当前推理设备: {device}")
    if device == 'cuda':
        print(f"🚀 显卡型号: {torch.cuda.get_device_name(0)}")

    # 2. 加载模型
    # 注意：请确保您已经把 best.pt 拖进了 weights 文件夹
    model_path = '/home/nvidia/usv_project/weighs/best.pt' 
    try:
        print(f"📦 正在加载模型: {model_path}...")
        model = YOLO(model_path)
    except Exception as e:
        print(f"❌ 加载失败，改用官方 yolov8n.pt 进行压力测试...")
        model = YOLO('yolov8n.pt')

    # 3. 创建一个模拟画面 (模拟 640x640 的随机图像)
    # 这样即使您手头没有图片，也能测试算力
    dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # 4. 预热 (GPU 第一次运行通常较慢，需要预热)
    print("🔥 正在预热引擎...")
    model.predict(dummy_input, device=device, verbose=False)

    # 5. 正式性能测试
    print("⏱️ 开始性能测试 (连续运行 10 次取平均值)...")
    t_start = time.time()
    
    for i in range(10):
        results = model.predict(dummy_input, device=device, verbose=False)
        
    t_end = time.time()
    avg_time = (t_end - t_start) / 10 * 1000 # 转换为毫秒

    print("-" * 30)
    print(f"✅ 测试完成！")
    print(f"📊 平均推理耗时: {avg_time:.2f} ms")
    print(f"📈 理论 FPS: {1000/avg_time:.1f}")
    print("-" * 30)

if __name__ == "__main__":
    test_inference()