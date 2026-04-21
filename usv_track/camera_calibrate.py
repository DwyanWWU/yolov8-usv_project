import cv2
import numpy as np
import glob
import os

# ================= 1. 参数设置 =================
# 物理棋盘格为 8*11 个方块，内角点为 7*10
# OpenCV 通常习惯 宽(列) > 高(行)，所以设为 (10, 7)
CHECKERBOARD = (10, 7) 
SQUARE_SIZE = 15.0     # 物理方格边长 (单位: mm)
IMAGE_FORMAT = './calib_images/' # 你的图片格式
# 如果你想用绝对路径，请这样写：
IMAGE_DIR = '/home/nvidia/usv_project/usv_track/calib_images/'

# 亚像素优化的停止准则：迭代 30 次或精度达到 0.001
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# ================= 2. 准备世界坐标系 3D 点 =================
# 生成如 (0,0,0), (15,0,0), (30,0,0) ... 的坐标
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE

# 用于存储所有图像的对象点和图像点
objpoints = [] # 真实世界中的 3D 点
imgpoints = [] # 图像平面的 2D 点

# ================= 3. 读取图片并提取角点 =================
search_path = os.path.join(IMAGE_DIR, IMAGE_FORMAT)
images = glob.glob('/home/nvidia/usv_project/usv_track/calib_images/*.jpg')

if not images:
    print(f"在 {IMAGE_DIR} 未找到任何 {IMAGE_FORMAT} 图片，请检查路径！")
    exit()

print(f"共找到 {len(images)} 张图片，开始提取角点...")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 查找棋盘格角点
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret == True:
        objpoints.append(objp)
        # 亚像素级角点优化，提高标定精度
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        print(f"[成功] {os.path.basename(fname)}")
        
        # --- 可选调试：如果你想直观看角点有没有找对，可以取消下面两行的注释 ---
        # cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        # cv2.imwrite(f"drawn_{os.path.basename(fname)}", img)
    else:
        print(f"[失败] 未检测到角点: {os.path.basename(fname)}")

if len(objpoints) == 0:
    print("\n致命错误：所有图片均未能提取到角点。")
    print("可能的原因：")
    print("1. 打印的标定板并非 8x11 方块 (请人工数一下黑白交界点的列数和行数是否为 10 和 7)")
    print("2. 拍摄的图片边缘不完整或由于反光严重导致算法失效")
    exit()

# ================= 4. 执行相机标定 =================
print(f"\n有效图片共 {len(objpoints)} 张，开始计算相机参数...")
# 获取图像尺寸 (高, 宽) -> (宽, 高)
img_shape = gray.shape[::-1] 
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

# ================= 5. 输出结果 =================
print("\n" + "="*40)
print("              标定结果")
print("="*40)
print("\n【相机内参矩阵】 (Camera Matrix):\n", mtx)
print("\n【畸变系数】 (Distortion Coefficients):\n", dist)

# ================= 6. 质量评估：重投影误差 =================
mean_error = 0
for i in range(len(objpoints)):
    # 将 3D 点重新投影到 2D 图像上
    imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
    # 计算实际提取的 2D 点与重投影 2D 点之间的差距
    error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
    mean_error += error

total_error = mean_error / len(objpoints)
print(f"\n【总体平均重投影误差】 (Mean Reprojection Error): {total_error:.4f} 像素")
if total_error < 0.5:
    print("-> 标定质量极佳！")
elif total_error < 1.0:
    print("-> 标定质量合格，可用于常规视觉任务。")
else:
    print("-> 误差偏大，建议剔除模糊照片、检查标定板平整度后重新标定。")