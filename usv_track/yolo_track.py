import cv2
import math
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO

app = Flask(__name__)

# ================= 1. 模型与参数配置 =================
# 加载 YOLO 模型
model = YOLO('/home/nvidia/usv_project/weights/best.pt')

# 海康 RTSP 地址
RTSP_URL = "rtsp://admin:qwq14589@192.168.1.64:554/Streaming/Channels/102"

# 填入之前相机标定得到的参数
mtx = np.array([[439.10562949, 0., 378.05475074],
                [0., 637.2685624, 282.52387174],
                [0., 0., 1.]])
fy = mtx[1][1]  # Y轴焦距
fx = mtx[0][0]  # X轴焦距
cx = mtx[0][2]  # 光心X坐标

# 【关键前提】预设目标的真实物理高度（单位：厘米）
# 请根据你 USV 实际需要追踪的目标（如特定型号的浮标）修改此数值
REAL_HEIGHT_CM = 20.0 

# ================= 2. 视频流生成逻辑 =================
def generate_frames():
    # 开启硬件加速解码
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    # 降低延迟：设置缓冲区大小为 1
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while True:
        success, frame = cap.read()
        if not success:
            print("⚠️ 画面拉取中断，正在重连...")
            cap = cv2.VideoCapture(RTSP_URL)
            continue
        
        # YOLO 推理 (使用 GPU 推理)
        #results = model.predict(frame, device='cuda', verbose=False, stream=True)
        # 现在的追踪 (persist=True 表示保持跨帧记忆)
        results = model.track(frame, device='cuda', persist=True, tracker="bytetrack.yaml", stream=True)
        
        annotated_frame = frame  # 默认画面
        
        for r in results:
            # 1. 自动绘制 YOLO 自带的检测框和类别标签
            annotated_frame = r.plot() 
            
            # 2. 提取框坐标，计算距离并叠加绘制
            # r.boxes 包含当前帧所有检测到的目标
            for box in r.boxes:
                # 获取框的左上角和右下角坐标 [x_min, y_min, x_max, y_max]
                x_min, y_min, x_max, y_max = box.xyxy[0].cpu().numpy()
                
                pixel_height = y_max - y_min
                center_x = (x_min + x_max) / 2
                center_y = (y_min + y_max) / 2

                if pixel_height > 0:
                    # 单目测距计算
                    distance_cm = (REAL_HEIGHT_CM * fy) / pixel_height
                    # 角度计算 (偏离中心的水平角度)
                    angle_rad = math.atan((center_x - cx) / fx)
                    angle_deg = math.degrees(angle_rad)

                    # 绘制中心红点
                    cv2.circle(annotated_frame, (int(center_x), int(center_y)), 4, (0, 0, 255), -1)
                    
                    # 在目标框右侧绘制距离和角度文本
                    text = f"D: {distance_cm:.1f}cm Ang: {angle_deg:.1f}deg"
                    cv2.putText(annotated_frame, text, (int(x_max) + 10, int(center_y)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 将处理后的画面压缩为 JPG 格式
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        # 以多部分流的形式发给浏览器
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ================= 3. 路由设置 =================
@app.route('/')
def index():
    return "<h1>Orin Nano 直播间已就绪！</h1><img src='/video_feed' width='100%'>"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # 监听所有网口，端口 5000
    app.run(host='0.0.0.0', port=5000, threaded=True)