import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("data/image.png")
image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 显示原图
fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(image_rgb)
ax.set_title('Click on the image to get HSV values')
ax.axis('off')

# 定义点击事件回调函数
def onclick(event):
    if event.xdata is not None and event.ydata is not None:
        # 获取点击坐标（转换为整数索引）
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        
        # 提取HSV值
        h, s, v = hsv_image[y, x]
        
        # 打印结果（控制台输出）
        print(f"坐标 ({x}, {y}) 的 HSV 值: "
              f"H={h}（0-180）, S={s}（0-255）, V={v}（0-255）")
        
        # 在图上动态显示数值（可选）
        plt.scatter(x, y, c='red', s=20)  # 标记点击位置
        plt.text(x+5, y, f"H:{h}\nS:{s}\nV:{v}", 
                 color='white', backgroundcolor='black', fontsize=8)
        plt.draw()

# 绑定点击事件
fig.canvas.mpl_connect('button_press_event', onclick)
plt.show()

blue = cv2.imread("data/blue.png")
hsv_blue = cv2.cvtColor(blue, cv2.COLOR_BGR2HSV)
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

# 1. 蓝色阈值范围(示例)
lower_blue = np.array([90, 200, 80])
upper_blue = np.array([110, 255, 180]) 
mask_blue = cv2.inRange(hsv_blue, lower_blue, upper_blue)

# 2. 绿色阈值范围(示例)
lower_green = np.array([40, 50, 50])
upper_green = np.array([80, 255, 255])
mask_green = cv2.inRange(hsv, lower_green, upper_green)

cv2.imshow("mask_blue", mask_blue)
cv2.imshow("mask_green", mask_green)
cv2.waitKey(0)

# 3. 可做形态学操作，去除噪点
kernel = np.ones((3,3), np.uint8)
mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)



# 4. 计算 IoU
intersection = np.logical_and(mask_blue, mask_green).astype(np.uint8)
union = np.logical_or(mask_blue, mask_green).astype(np.uint8)
iou = intersection.sum() / union.sum()

print("IoU:", iou)
