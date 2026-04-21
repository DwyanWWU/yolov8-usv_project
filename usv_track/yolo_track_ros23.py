import cv2
import numpy as np
import threading
import time
from flask import Flask, Response
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data

app = Flask(__name__)

# ====== 全局共享柜子 ======
data_lock = threading.Lock()
latest_color_frame = None
latest_depth_frame = None

# 用于推流给网页的最终画面 (JPEG字节流)
output_jpeg_bytes = None
jpeg_lock = threading.Lock()

# ================= 1. ROS 2 接收节点 =================
class YoloTrackerNode(Node):
    def __init__(self):
        super().__init__('yolo_tracker_node')
        self.bridge = CvBridge()
        
        self.color_sub = self.create_subscription(Image, '/camera/color/image_raw', self.color_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(Image, '/camera/depth/image_raw', self.depth_callback, qos_profile_sensor_data)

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

# ================= 2. 独立推理线程 (包工头：防死锁核心) =================
def processing_thread():
    global output_jpeg_bytes
    
    # 🚨 核心修复：YOLO 必须在它自己工作的线程里初始化！
    print("🚀 正在加载 YOLO 模型到 GPU (首次启动可能需要 10~30 秒，请耐心等待)...")
    #model = YOLO('/home/nvidia/usv_project/weights/best.pt')
    model = YOLO('yolov8n.pt')
    print("✅ YOLO 模型加载完毕，开始处理画面！")
    
    locked_target_id = None 

    print("✅ YOLO 模型加载完毕，开始处理画面！")
    
    locked_target_id = None 
    # --- 新增耐心计数器 ---
    lost_target_counter = 0
    MAX_LOST_FRAMES = 30  # 容忍丢失的帧数，可以根据实际情况调大或调小
    
    while True:
        with data_lock:
            if latest_color_frame is None or latest_depth_frame is None:
                time.sleep(0.06)
                continue
            color_img = latest_color_frame.copy()
            depth_img = latest_depth_frame.copy()

        # 开始 YOLO 追踪
        results = model.track(color_img, device='cuda', imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False)
        annotated_frame = color_img.copy()
        
        for r in results:
            if r.boxes is None or r.boxes.id is None:
                locked_target_id = None
                continue
            
            current_targets = []
            
            for box, track_id in zip(r.boxes, r.boxes.id):
                tid = int(track_id.item())
                cls_id = int(box.cls[0].item())
                x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy()
                
                cx = int((x_min + x_max) / 2)
                cy = int((y_min + y_max) / 2)
                
                depth_h, depth_w = depth_img.shape
                d_cy = min(cy * depth_h // color_img.shape[0], depth_h - 1)
                d_cx = min(cx * depth_w // color_img.shape[1], depth_w - 1)
                
                try:
                    distance_mm = depth_img[d_cy, d_cx]
                except:
                    distance_mm = 0

                if distance_mm > 0:
                    distance_cm = distance_mm / 10.0 
                    current_targets.append({
                        'id': tid, 'distance': distance_cm,
                        'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                        'center': (cx, cy), 'class_name': model.names[cls_id]
                    })

            # 1. 先尝试在当前画面中寻找已被锁定的老目标
            target_to_draw = next((t for t in current_targets if t['id'] == locked_target_id), None)
            
            if target_to_draw is not None:
                # 如果找到了老目标，重置耐心计数器
                lost_target_counter = 0
            else:
                # 如果当前帧没看到老目标
                if locked_target_id is not None:
                    lost_target_counter += 1 # 耐心值消耗 +1
                
                # 2. 判断是否耗尽了耐心，或者一开始就没目标
                if locked_target_id is None or lost_target_counter > MAX_LOST_FRAMES:
                    if current_targets:
                        # 耐心耗尽，重新寻找当前画面里最近的新目标
                        target_to_draw = min(current_targets, key=lambda x: x['distance'])
                        locked_target_id = target_to_draw['id'] 
                        lost_target_counter = 0
                        print(f"🔄 切换新目标 -> ID: {locked_target_id}")
                    else:
                        # 画面里什么都没有，彻底清空
                        locked_target_id = None
                        lost_target_counter = 0

            if target_to_draw:
                x_min, y_min, x_max, y_max = target_to_draw['bbox']
                cx_img, cy_img = target_to_draw['center']
                dist = target_to_draw['distance']
                cls_name = target_to_draw['class_name']
                # --- 新增：计算角度 ---
                # 假设画面宽640，Astra Pro 水平视野角约 60度
                offset_x = cx_img - 320
                angle_deg = (offset_x / 640.0) * 60.0


                cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
                cv2.circle(annotated_frame, (cx_img, cy_img), 5, (0, 0, 255), -1)
                cv2.putText(annotated_frame, f"[{cls_name.upper()}] ID:{target_to_draw['id']}", (x_min, y_min - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"TRUE DIST: {dist:.1f} cm", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                # --- 新增：显示角度 ---
                cv2.putText(annotated_frame, f"ANG: {angle_deg:.1f} deg", (x_min, y_min + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

        # 压缩图片并放进“共享柜子”
        small_frame = cv2.resize(annotated_frame, (0, 0), fx=0.4, fy=0.4)
        ret, buffer = cv2.imencode('.jpg', small_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        
        with jpeg_lock:
            output_jpeg_bytes = buffer.tobytes()
            
        time.sleep(0.01) # 防止跑得太快卡死系统

# ================= 3. Flask 推流逻辑 (快递员) =================
def generate_frames():
    while True:
        with jpeg_lock:
            if output_jpeg_bytes is None:
                time.sleep(0.1)
                continue
            frame_data = output_jpeg_bytes
            
        # 直接把柜子里的图发出去，绝对不碰 CUDA
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')
        time.sleep(0.03)

@app.route('/')
def index():
    return "<h1>Orin Nano: 终极防死锁追踪开启</h1><img src='/video_feed' width='100%'>"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def ros_spin_thread():
    rclpy.init()
    node = YoloTrackerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    # 启动 ROS 2 接收子线程
    threading.Thread(target=ros_spin_thread, daemon=True).start()
    
    # 启动独立计算子线程
    threading.Thread(target=processing_thread, daemon=True).start()
    
    # 启动网页主程序
    app.run(host='0.0.0.0', port=5000, threaded=True)