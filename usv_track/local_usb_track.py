import cv2
import math
import numpy as np
from ultralytics import YOLO

# ================= 1. 模型与参数配置 =================
model = YOLO('/home/nvidia/usv_project/weights/best.pt')

# 【关键修改】：0 通常代表系统中第一个 USB 摄像头（也就是你的 Astra Pro 的彩色镜头）
# 如果报错打不开，可以尝试改成 1 或 2
CAMERA_ID = 0 

mtx = np.array([[439.10562949, 0., 378.05475074],
                [0., 637.2685624, 282.52387174],
                [0., 0., 1.]])
fy = mtx[1][1]  
fx = mtx[0][0]  
cx = mtx[0][2]  

REAL_SIZE_DICT = {0: 22.0, 1: 15.0}
DEFAULT_SIZE = 20.0 
locked_target_id = None 

# ================= 2. 开启本地摄像头 =================
cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print(f"❌ 无法打开 USB 摄像头 (ID: {CAMERA_ID})，请检查是否插好，或尝试更改 CAMERA_ID")
    exit()

print("✅ 摄像头已开启，按 'q' 键退出程序")

# ================= 3. 主循环 =================
while True:
    success, frame = cap.read()
    if not success:
        print("读取画面失败！")
        break

    # 限制推理尺寸降低负担
    results = model.track(frame, device='cuda', imgsz=640, persist=True, tracker="bytetrack.yaml", verbose=False)
    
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
                    'id': tid, 'distance': distance_cm, 'angle': angle_deg,
                    'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                    'center': (int(center_x), int(center_y)), 'class_name': model.names[cls_id]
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
            
            cv2.putText(annotated_frame, f"[{cls_name.upper()}] ID:{target_to_draw['id']}", (x_min, y_min - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"DIST: {dist:.1f} cm", (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"ANG: {ang:.1f} deg", (origin_x + 10, origin_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 【关键修改】：使用 OpenCV 直接在本地显示器上弹窗显示！
    cv2.imshow("Astra Pro Local Tracking", annotated_frame)

    # 按下键盘上的 'q' 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()