import jetson_inference
import jetson_utils
import numpy as np

# 1. 加载网络模型（Orin Nano 第一次加载可能需要 1-2 分钟，耐心等待刷屏）
print("正在加载模型...")
yolo_net = jetson_inference.detectNet("ssd-mobilenet-v2") 
depth_net = jetson_inference.depthNet("monodepth2")

# 2. 设置输入和输出
video_name = "365218727-1-208.mp4"
input_stream = jetson_utils.videoSource(video_name)
# 我们把处理后的结果保存为 result.mp4，方便你在 SSH 下下载查看
output_stream = jetson_utils.videoOutput("result.mp4")

print(f"开始处理视频: {video_name}...")

while True:
    # 3. 捕获画面
    frame = input_stream.Capture()
    if not frame:
        print("\n视频处理完毕！")
        break

    # 4. 预测深度图 (返回的是 cudaImage 对象)
    depth_field = depth_net.Process(frame)
    
    # 5. 物体检测
    detections = yolo_net.Detect(frame)

    # 核心：将深度图转为 Numpy 数组，这样我们才能用坐标取数值
    # 注意：depthNet 默认输出的是相对深度（0.0 到 255.0 之间的数值）
    depth_numpy = jetson_utils.cudaToNumpy(depth_field)

    # 6. 遍历检测到的垃圾
    for det in detections:
        # 拿到框的中心点像素坐标
        cx, cy = int(det.Center[0]), int(det.Center[1])
        
        # 防止坐标越界的小技巧
        cx = min(max(cx, 0), depth_numpy.shape[1] - 1)
        cy = min(max(cy, 0), depth_numpy.shape[0] - 1)

        # 获取该点深度值
        raw_val = depth_numpy[cy, cx]
        
        # 这里的系数需要你以后拿着卷尺在岸边实测一下
        # 现在假设：数值越大，距离越远
        dist_estimate = raw_val * 0.1 

        # 在终端打印数据，让你看到它在动
        print(f"检测到: {yolo_net.GetClassDesc(det.ClassID)} | 像素深度值: {raw_val:.2f} | 预估距离: {dist_estimate:.2f}m")

    # 7. 将处理后的画面（带框的）写入结果视频
    output_stream.Render(frame)

print("全部完成！请在左侧目录刷新查看 result.mp4")