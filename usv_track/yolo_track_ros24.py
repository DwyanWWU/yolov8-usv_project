import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data

# ====== 全局共享柜子 ======
data_lock = threading.Lock()
latest_color_frame = None
latest_depth_frame = None

# ================= 1. ROS 2 接收节点 =================
class YoloTrackerNode(Node):
    def __init__(self):
        super().__init__('yolo_tracker_node')
        self.bridge = CvBridge()
        
        # 使用 sensor_data 保证实时性
        self.color_sub = self.create_subscription(
            Image, '/camera/color/image_raw', self.color_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(
            Image, '/camera/depth/image_raw', self.depth_callback, qos_profile_sensor_data)

    def color_callback(self, msg):
        global latest_color_frame
        try:
            cv_color = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            with data_lock:
                latest_color_frame = cv_color.copy()
        except Exception:
            pass

    def depth_callback(self, msg):
        global latest_depth_frame
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            with data_lock:
                latest_depth_frame = cv_depth.copy()
        except Exception:
            pass

# ================= 2. 独立推理与 RTSP 推流线程 =================
def processing_thread():
    global latest_color_frame, latest_depth_frame
    
    # 💡 建议：执行 yolo export model=yolov8n.pt format=engine 后改用 .engine 文件
    print("🚀 正在加载 YOLO 模型...")
    model = YOLO('yolov8n.pt') 
    print("✅ YOLO 模型加载完毕！")

    # --- RTSP GStreamer 推流管道配置 ---
    # 推送到本地 MediaMTX 的 /live 路径，使用 x264 编码
    rtsp_url = "rtsp://127.0.0.1:8554/live"
    fps = 20
    width, height = 640, 480
    
    # zerolatency: 零延迟模式, bitrate: 2000kbps 保证清晰度
    # 修改后的推流管道（删掉了干扰项，并开启了 Jetson 硬件加速）
    # 请将 gst_pipeline 替换为这一段最稳的 Orin 原生管道
 # 修改后的 Orin Nano 专用硬件加速管道
    gst_pipeline = (
        f"appsrc ! videoconvert ! "
        f"video/x-raw, format=I420 ! " # 强制转换为硬件编码器支持的 I420 格式
        f"nvv4l2h264enc bitrate=2000000 control-rate=1 preset-level=1 ! " # 关键：调用 nv 硬件加速
        f"rtph264pay config-interval=1 ! "
        f"rtspclientsink location={rtsp_url} protocols=tcp" # 强制走 TCP 保证稳定
    )
    
    out = cv2.VideoWriter(gst_pipeline, cv2.CAP_GSTREAMER, 0, fps, (width, height))
    if not out.isOpened():
        print("❌ 错误：无法打开 GStreamer 管道。请检查是否安装了 mediamtx。")
        return

    # 追踪逻辑变量
    locked_target_id = None 
    lost_target_counter = 0
    MAX_LOST_FRAMES = 30  # 核心专利点：容错时间窗

    print(f"📡 RTSP 服务已开启，请在笔记本 VLC 访问板子IP:8554/live")

    while True:
        with data_lock:
            if latest_color_frame is None or latest_depth_frame is None:
                time.sleep(0.01)
                continue
            color_img = latest_color_frame.copy()
            depth_img = latest_depth_frame.copy()

        # YOLO 追踪
        results = model.track(color_img, device='cuda', imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False)
        annotated_frame = color_img.copy()
        
        current_targets = []
        for r in results:
            if r.boxes is not None and r.boxes.id is not None:
                for box, track_id in zip(r.boxes, r.boxes.id):
                    tid = int(track_id.item())
                    cls_id = int(box.cls[0].item())
                    x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy()
                    
                    cx, cy = int((x_min + x_max) / 2), int((y_min + y_max) / 2)
                    
                    # 深度映射
                    depth_h, depth_w = depth_img.shape
                    d_cy = min(cy * depth_h // color_img.shape[0], depth_h - 1)
                    d_cx = min(cx * depth_w // color_img.shape[1], depth_w - 1)
                    
                    try:
                        distance_mm = depth_img[d_cy, d_cx]
                        distance_cm = distance_mm / 10.0 if distance_mm > 0 else 0
                    except:
                        distance_cm = 0

                    if distance_cm > 0:
                        current_targets.append({
                            'id': tid, 'distance': distance_cm,
                            'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                            'center': (cx, cy), 'class_name': model.names[cls_id]
                        })

        # --- 高黏性追踪逻辑 (专利核心) ---
        target_to_draw = next((t for t in current_targets if t['id'] == locked_target_id), None)
        
        if target_to_draw:
            lost_target_counter = 0
        else:
            if locked_target_id is not None:
                lost_target_counter += 1
            
            if locked_target_id is None or lost_target_counter > MAX_LOST_FRAMES:
                if current_targets:
                    target_to_draw = min(current_targets, key=lambda x: x['distance'])
                    locked_target_id = target_to_draw['id']
                    lost_target_counter = 0
                else:
                    locked_target_id = None

        # 绘制画面
        if target_to_draw:
            x_min, y_min, x_max, y_max = target_to_draw['bbox']
            dist = target_to_draw['distance']
            angle = ((target_to_draw['center'][0] - 320) / 640.0) * 60.0
            
            cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"ID:{locked_target_id} {dist:.1f}cm", (x_min, y_min-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(annotated_frame, f"ANG: {angle:.1f}deg", (x_min, y_min+20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

        # 写入 RTSP 管道
        # 注意：此处不再需要 JPEG 编码，VideoWriter 会处理
        push_frame = cv2.resize(annotated_frame, (width, height))
        out.write(push_frame)

        # 限制处理帧率
        time.sleep(1.0 / fps)

def ros_spin_thread():
    rclpy.init()
    node = YoloTrackerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    # 1. 启动 ROS 子线程
    threading.Thread(target=ros_spin_thread, daemon=True).start()
    
    # 2. 启动计算与推流主线程
    # 不再需要 Flask 的主线程
    processing_thread()