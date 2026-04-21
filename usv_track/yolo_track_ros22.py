import cv2
import numpy as np
import threading
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point  # 使用 Point 消息存放: x=角度, y=距离, z=ID
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from ultralytics import YOLO

# ====== 全局数据锁 ======
data_lock = threading.Lock()
latest_color_frame = None
latest_depth_frame = None

# ================= 1. ROS 2 核心通讯节点 =================
class USVVisionNode(Node):
    def __init__(self):
        super().__init__('usv_vision_node')
        self.bridge = CvBridge()
        
        # 订阅摄像头原始数据
        self.color_sub = self.create_subscription(Image, '/camera/color/image_raw', self.color_callback, qos_profile_sensor_data)
        self.depth_sub = self.create_subscription(Image, '/camera/depth/image_raw', self.depth_callback, qos_profile_sensor_data)
        
        # 🚨 新增：发布目标信息 (Topic: /usv/target_data)
        # 消息格式 Point: x=方位角(度), y=距离(cm), z=目标ID
        self.target_pub = self.create_publisher(Point, '/usv/target_data', 10)
        
        self.get_logger().info("🚢 无人船视觉核心节点已启动，开始数据计算模式...")

    def color_callback(self, msg):
        global latest_color_frame
        try:
            cv_color = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            with data_lock:
                latest_color_frame = cv_color
        except Exception:
            pass

    def depth_callback(self, msg):
        global latest_depth_frame
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            with data_lock:
                latest_depth_frame = cv_depth
        except Exception:
            pass

# ================= 2. 视觉推理与计算线程 =================
def processing_thread(node):
    # 初始化 YOLO (在当前线程)
    print("🚀 正在加载 YOLO 模型...")
    model = YOLO('/home/nvidia/usv_project/weights/best.pt')
    
    # 相机参数 (Astra Pro 水平 FOV 约为 60-70 度)
    H_FOV = 60.0 
    IMAGE_WIDTH = 640
    CENTER_X = IMAGE_WIDTH / 2
    
    locked_target_id = None 
    
    while rclpy.ok():
        with data_lock:
            if latest_color_frame is None or latest_depth_frame is None:
                time.sleep(0.01)
                continue
            color_img = latest_color_frame.copy()
            depth_img = latest_depth_frame.copy()

        # 推理
        results = model.track(color_img, device='cuda', imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        current_targets = []
        for r in results:
            if r.boxes is None or r.boxes.id is None: continue
            
            for box, track_id in zip(r.boxes, r.boxes.id):
                tid = int(track_id.item())
                x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy()
                cx, cy = int((x_min + x_max) / 2), int((y_min + y_max) / 2)
                
                # 读取深度
                try:
                    d_h, d_w = depth_img.shape
                    dcx = min(cx * d_w // IMAGE_WIDTH, d_w - 1)
                    dcy = min(cy * d_h // color_img.shape[0], d_h - 1)
                    distance_mm = depth_img[dcy, dcx]
                except:
                    distance_mm = 0

                if distance_mm > 0:
                    current_targets.append({
                        'id': tid, 
                        'dist': distance_mm / 10.0, # 转为 cm
                        'cx': cx
                    })

        # 锁定逻辑：选最近的目标
        target = None
        if current_targets:
            target = min(current_targets, key=lambda x: x['dist'])
        
        # 🚨 核心计算与消息发布
        if target:
            # 1. 计算方位角 (Azimuth)
            # 公式: Angle = (cx - 中心) / 总宽 * FOV
            offset_x = target['cx'] - CENTER_X
            azimuth = (offset_x / IMAGE_WIDTH) * H_FOV
            
            # 2. 封装 ROS 2 消息
            msg = Point()
            msg.x = float(azimuth)    # 负数代表在船头左侧，正数代表右侧
            msg.y = float(target['dist']) # 距离 (cm)
            msg.z = float(target['id'])   # 目标 ID
            
            # 3. 发布
            node.target_pub.publish(msg)
            
            # 终端打印 (可选，用于调试)
            print(f"🎯 目标锁定 | ID: {msg.z} | 方位: {msg.x:.1f}° | 距离: {msg.y:.1f} cm")
        else:
            # 如果没看到目标，发个全0的消息表示空闲 (或者不发)
            pass

        time.sleep(0.02) # 约 50Hz 的控制频率

def main():
    rclpy.init()
    node = USVVisionNode()
    
    # 启动推理线程
    thread = threading.Thread(target=processing_thread, args=(node,), daemon=True)
    thread.start()
    
    # 保持 ROS 2 节点运行
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()