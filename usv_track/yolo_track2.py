import cv2
import math
import time
import threading
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO

app = Flask(__name__)

# ================= 1. 模型与参数配置 =================
model = YOLO('/home/nvidia/usv_project/weights/best.pt')
RTSP_URL = "rtsp://admin:qwq14589@192.168.1.64:554/Streaming/Channels/102"


mtx = np.array([[439.10562949, 0., 378.05475074],
                [0., 637.2685624, 282.52387174],
                [0., 0., 1.]])
fy = mtx[1][1]  
fx = mtx[0][0]  
cx = mtx[0][2]  

# 真实物理尺寸 (单位: 厘米)
REAL_SIZE_DICT = {
    0: 22.0,  # 塑料瓶最长边约 22cm
    1: 15.0,  # 泡沫块假设 15cm
}
DEFAULT_SIZE = 20.0 

# ================= 2. 核心优化：多线程无阻塞视频读取 =================
class CameraStream:
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        
        # 启动后台线程不断读取最新画面
        threading.Thread(target=self.update, args=(), daemon=True).start()

    def update(self):
        while True:
            if self.stopped:
                return
            # 始终只保留缓冲区的最新一帧
            (self.grabbed, self.frame) = self.stream.read()
            time.sleep(0.005) # 微小休眠防止单核CPU跑满

    def read(self):
        return self.grabbed, self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

# ================= 3. 视频流与锁定逻辑 =================
locked_target_id = None 

def generate_frames():
    global locked_target_id
    
    # 【修改】使用多线程读取类替换原有的 VideoCapture
    cap = CameraStream(RTSP_URL)

    while True:
        success, frame = cap.read()
        if not success or frame is None:
            print("⚠️ 画面拉取失败，正在重连...")
            cap.stop()
            time.sleep(1) # 给摄像头一点缓冲时间
            cap = CameraStream(RTSP_URL)
            continue
        
        # 【优化】限制 imgsz=640，大幅降低 Orin Nano 推理压力
        results = model.track(frame, device='cuda', imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False, stream=True)
        
        annotated_frame = frame.copy()
        
        for r in results:
            if r.boxes is None or r.boxes.id is None:
                locked_target_id = None
                continue
            
            current_targets = []
            
            for box, track_id in zip(r.boxes, r.boxes.id):
                tid = int(track_id.item())
                cls_id = int(box.cls[0].item())
                x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy()
                
                pixel_h = y_max - y_min
                pixel_w = x_max - x_min
                pixel_max_dim = max(pixel_h, pixel_w)
                
                real_size = REAL_SIZE_DICT.get(cls_id, DEFAULT_SIZE)
                
                if pixel_max_dim > 0:
                    distance_cm = (real_size * fy) / pixel_max_dim
                    center_x = (x_min + x_max) / 2
                    center_y = (y_min + y_max) / 2
                    angle_rad = math.atan((center_x - cx) / fx)
                    angle_deg = math.degrees(angle_rad)
                    
                    current_targets.append({
                        'id': tid,
                        'distance': distance_cm,
                        'angle': angle_deg,
                        'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                        'center': (int(center_x), int(center_y)),
                        'class_name': model.names[cls_id]
                    })

            target_to_draw = next((t for t in current_targets if t['id'] == locked_target_id), None)
            
            if target_to_draw is None:
                if current_targets:
                    target_to_draw = min(current_targets, key=lambda x: x['distance'])
                    locked_target_id = target_to_draw['id'] 
                else:
                    locked_target_id = None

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
                
                hud_text1 = f"[{cls_name.upper()}] ID:{target_to_draw['id']}"
                hud_text2 = f"DIST: {dist:.1f} cm"
                hud_text3 = f"ANG: {ang:.1f} deg"
                
                cv2.putText(annotated_frame, hud_text1, (x_min, y_min - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, hud_text2, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, hud_text3, (origin_x + 10, origin_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 【优化】推流前降低分辨率和画质，极大降低网络延迟和 CPU 编码压力
        # 这里将画面长宽缩小至 50% (fx=0.5, fy=0.5)
        small_frame = cv2.resize(annotated_frame, (0, 0), fx=0.5, fy=0.5)
        
        # 压缩为 JPG，质量设为 70 (满分 100)
        ret, buffer = cv2.imencode('.jpg', small_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ================= 4. 路由设置 =================
@app.route('/')
def index():
    return "<h1>Orin Nano 单目标锁定追踪已开启</h1><img src='/video_feed' width='100%'>"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, threaded=True)