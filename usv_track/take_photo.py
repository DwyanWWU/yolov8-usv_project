import cv2
import os

# 1. 换成你的海康 RTSP 地址
# 注意：账号密码里如果有特殊字符可能要处理，但你这里直接填就行
rtsp_url = "rtsp://admin:qwq14589@192.168.1.64:554/Streaming/Channels/102" 

# 2. 打开视频流
cap = cv2.VideoCapture(rtsp_url)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减小缓存，实时性更好

# 3. 修改保存路径！！
# 直接写成绝对路径，指向你的 usv_track 文件夹
save_path = "/home/nvidia/usv_project/usv_track/calib_images" 

os.makedirs(save_path, exist_ok=True)
count = 0

print("按 s 保存图片 | 按 q 退出")

while True:
    ret, frame = cap.read()
    if not ret:
        print("读取失败，检查 RTSP 地址或网络")
        break

    # 显示画面
    cv2.imshow("Calib Capture - Press s to save, q to quit", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        count += 1
        img_name = f"{save_path}/calib_{count:02d}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"已保存：{img_name}")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()