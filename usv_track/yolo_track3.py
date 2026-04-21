import cv2
import math
import numpy as np
import threading
import time
import atexit
from flask import Flask, Response
from ultralytics import YOLO
from openni import openni2

app = Flask(__name__)

# ================= 1. 模型与路径配置 =================
model = YOLO('/home/nvidia/usv_project/weights/best.pt')

# OpenNI 动态库路径 (使用你找到的那个有效路径)
OPENNI_DIR = "/home/nvidia/OpenNI_2.3.0.86_202210111155_4c8f5aa4_beta6_a311d/tools/NiViewer"

# 共享数据锁和全局变量，供线程间安全交换最新画面
data_lock = threading.Lock()
latest_color_frame = None
latest_depth_frame = None
is_running = True

# ================= 2. 混合模式初始化 (Astra Pro) =================
print("正在初始化 OpenNI2 深度引擎...")
openni2.initialize(OPENNI_DIR)
atexit.register(openni2.unload)

try:
    dev = openni2.Device.open_any()
    print("✅ 成功连接到深度传感器！")
except Exception as e:
    print(f"❌ 深度传感器连接失败: {e}")
    exit()

# 开启深度流
depth_stream = dev.create_depth_stream()
depth_stream.start()

# 尝试开启硬件对齐
try:
    dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
    print("✅ 深度与彩色画面已开启硬件对齐！")
except:
    pass

# 开启 OpenCV 彩色流
CAMERA_ID = 0
cap = cv2.VideoCapture(CAMERA_ID)
# 【优化】让 OpenCV 减少内部缓冲，直接拿最新帧
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print(f"❌ 无法打开 RGB 摄像头 (ID: {CAMERA_ID})")
    exit()
else:
    print("✅ 成功连接到 RGB 彩色镜头！")

# ================= 3. 双路防阻塞提取线程 =================
def read_depth_loop():
    """ 专职的深度读取线程，死循环只干这一件事 """
    global latest_depth_frame, is_running
    while is_running:
        try:
            d_frame = depth_stream.read_frame()
            d_data = np.frombuffer(d_frame.get_buffer_as_uint16(), dtype=np.uint16)
            depth_img = d_data.reshape((d_frame.height, d_frame.width))
            with data_lock:
                latest_depth_frame = depth_img.copy()
        except Exception as e:
            # 即使单次抓取偶尔抛出警告，也不阻塞主线程
            time.sleep(0.01)

def read_color_loop():
    """ 专职的彩色读取线程，死循环只干这一件事 """
    global latest_color_frame, is_running
    while is_running:
        ret, frame = cap.read()
        if ret:
            with data_lock:
                latest_color_frame = frame.copy()
        else:
            time.sleep(0.01)

# 启动后台工作线程
t_depth = threading.Thread(target=read_depth_loop, daemon=True)
t_color = threading.Thread(target=read_color_loop, daemon=True)
t_depth.start()
t_color.start()
print("✅ 双路异步采集线程已启动...")
# 稍微等一等线程把第一帧画面拉出来
time.sleep(1)

# ================= 4. 主干处理与推流逻辑 =================
locked_target_id = None 

def generate_frames():
    global locked_target_id
    
    while True:
        # 从共享变量中获取最新鲜的帧数据，这步几乎不消耗时间
        with data_lock:
            if latest_color_frame is None or latest_depth_frame is None:
                continue
            color_img = latest_color_frame.copy()
            depth_img = latest_depth_frame.copy()

        # --- YOLO 追踪 (只吃彩图) ---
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
                
                # 【防越界处理】
                if cy >= depth_img.shape[0]: cy = depth_img.shape[0] - 1
                if cx >= depth_img.shape[1]: cx = depth_img.shape[1] - 1
                
                # 【去深度图中取距离】
                distance_mm = depth_img[cy, cx]
                
                if distance_mm > 0:
                    distance_cm = distance_mm / 10.0 
                    
                    offset_x = cx - (color_img.shape[1] / 2)
                    angle_deg = offset_x * 0.1 
                    
                    current_targets.append({
                        'id': tid, 'distance': distance_cm, 'angle': angle_deg,
                        'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                        'center': (cx, cy), 'class_name': model.names[cls_id]
                    })

            # 选择锁定的目标
            target_to_draw = next((t for t in current_targets if t['id'] == locked_target_id), None)
            if target_to_draw is None:
                if current_targets:
                    target_to_draw = min(current_targets, key=lambda x: x['distance'])
                    locked_target_id = target_to_draw['id'] 
                else:
                    locked_target_id = None

            # 绘制 HUD 信息界面
            if target_to_draw:
                x_min, y_min, x_max, y_max = target_to_draw['bbox']
                cx_img, cy_img = target_to_draw['center']
                dist = target_to_draw['distance']
                ang = target_to_draw['angle']
                cls_name = target_to_draw['class_name']

                height, width = annotated_frame.shape[:2]
                origin_x = width // 2  
                origin_y = height      

                cv2.line(annotated_frame, (origin_x, origin_y), (cx_img, cy_img), (0, 0, 255), 2)
                cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
                cv2.circle(annotated_frame, (cx_img, cy_img), 5, (0, 0, 255), -1)
                
                cv2.putText(annotated_frame, f"[{cls_name.upper()}] ID:{target_to_draw['id']}", (x_min, y_min - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"TRUE DIST: {dist:.1f} cm", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(annotated_frame, f"ANG: {ang:.1f} deg", (origin_x + 10, origin_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 稍微压缩打包发送
        small_frame = cv2.resize(annotated_frame, (0, 0), fx=0.5, fy=0.5)
        ret, buffer = cv2.imencode('.jpg', small_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return "<h1>Orin Nano: Astra Pro 深度无阻塞追踪开启</h1><img src='/video_feed' width='100%'>"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    try:
        app.run(host='0.0.0.0', port=5000, threaded=True)
    finally:
        is_running = False
        t_depth.join(timeout=1.0)
        t_color.join(timeout=1.0)
        depth_stream.stop()
        cap.release()