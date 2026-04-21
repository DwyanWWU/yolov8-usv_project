import cv2
from flask import Flask, Response
from ultralytics import YOLO

app = Flask(__name__)

# 1. 加载模型（确认路径正确）
model = YOLO('/home/nvidia/usv_project/weights/best.pt')

# 2. 填写海康 RTSP 地址
# 格式：rtsp://admin:qwq14589@IP:554/Streaming/Channels/102 (102是子码流，更流畅)
RTSP_URL = "rtsp://admin:qwq14589@192.168.1.64:554/Streaming/Channels/102"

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
        results = model.predict(frame, device='cuda', verbose=False, stream=True)
        
        # 自动绘制检测框
        for r in results:
            annotated_frame = r.plot() 

        # 将处理后的画面压缩为 JPG 格式
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()

        # 以多部分流的形式发给浏览器
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return "<h1>Orin Nano 直播间已就绪！</h1><img src='/video_feed' width='100%'>"

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # 监听所有网口，端口 5000
    app.run(host='0.0.0.0', port=5000, threaded=True)