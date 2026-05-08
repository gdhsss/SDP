import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from segment_anything import SamPredictor, sam_model_registry
import pillow_heif

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   
    
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0,0,0,0), lw=2))  

sam = sam_model_registry["vit_l"](checkpoint="data/sam/sam_vit_l_0b3195.pth")
predictor = SamPredictor(sam)

def get_mask(img):
    pillow_heif.register_heif_opener()
    from PIL import Image
    image = np.array(Image.open(img).convert("RGB"))
    predictor.set_image(image)
    # masks, _, _ = predictor.predict(<input_prompts>)

    # input_point = np.array([[500, 375]])
    # input_label = np.array([1])

    # plt.figure(figsize=(10,10))
    # plt.imshow(image)
    # show_points(input_point, input_label, plt.gca())
    # plt.axis('on')
    # plt.show()  

    # masks, scores, logits = predictor.predict(
    #     point_coords=input_point,
    #     point_labels=input_label,
    #     multimask_output=True,
    # )

    # for i, (mask, score) in enumerate(zip(masks, scores)):
    #     plt.figure(figsize=(10,10))
    #     plt.imshow(image)
    #     show_mask(mask, plt.gca())
    #     show_points(input_point, input_label, plt.gca())
    #     plt.title(f"Mask {i+1}, Score: {score:.3f}", fontsize=18)
    #     plt.axis('off')
    #     plt.show()  

    click_points = []
    click_labels = []

    # 初始化图像显示
    fig, ax = plt.subplots(figsize=(15, 15))
    ax.imshow(image)
    ax.set_title("Click to add points (Left=Foreground, Right=Background), Press Enter to confirm", fontsize=12)
    ax.axis('on')

    # 临时标记点
    temp_markers = []

    def onclick(event):
        """处理鼠标点击事件"""
        if event.inaxes != ax:
            return
        
        # 左键：前景点 (label=1)，右键：背景点 (label=0)
        label = 1 if event.button == 1 else 0
        click_points.append([event.xdata, event.ydata])
        click_labels.append(label)
        
        # 绘制临时点
        color = 'green' if label == 1 else 'red'
        marker = ax.scatter(event.xdata, event.ydata, s=100, c=color, marker='*')
        temp_markers.append(marker)
        fig.canvas.draw()

    def onkey(event):
        """处理键盘事件（确认输入）"""
        if event.key == 'enter':
            plt.close(fig)

    # 绑定事件
    fig.canvas.mpl_connect('button_press_event', onclick)
    fig.canvas.mpl_connect('key_press_event', onkey)

    plt.show()

    # 用户确认后执行预测
    if click_points:
        input_point = np.array(click_points)
        input_label = np.array(click_labels)
        
        # 调用 SAM 预测
        masks, scores, logits = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )

        # for i, (mask, score) in enumerate(zip(masks, scores)):
        #     plt.figure(figsize=(10,10))
        #     plt.imshow(image)
        #     show_mask(mask, plt.gca())
        #     show_points(input_point, input_label, plt.gca())
        #     plt.title(f"Mask {i+1}, Score: {score:.3f}", fontsize=18)
        #     plt.axis('off')
        #     plt.show() 


        input_point = np.array([[50, 50]])
        input_label = np.array([1])

        fig, axs = plt.subplots(2, 2, figsize=(12, 12))
        axs = axs.ravel()


        def on_click(event):
            global selected_mask
            # 检查点击位置是否在某个子图内
            for i, ax in enumerate(axs):
                if ax == event.inaxes:
                    selected_mask = i
                    print(f"你选择了第 {i+1} 个 mask, 分数: {scores[i]:.3f}")
                    # 例如：高亮显示所选mask的边框
                    for j, a in enumerate(axs):
                        a.spines['top'].set_color('black')
                        a.spines['bottom'].set_color('black')
                        a.spines['left'].set_color('black')
                        a.spines['right'].set_color('black')
                        a.spines['top'].set_linewidth(1)
                        a.spines['bottom'].set_linewidth(1)
                        a.spines['left'].set_linewidth(1)
                        a.spines['right'].set_linewidth(1)
                    # 给被选择的子图加粗边框
                    ax.spines['top'].set_color('red')
                    ax.spines['bottom'].set_color('red')
                    ax.spines['left'].set_color('red')
                    ax.spines['right'].set_color('red')
                    ax.spines['top'].set_linewidth(3)
                    ax.spines['bottom'].set_linewidth(3)
                    ax.spines['left'].set_linewidth(3)
                    ax.spines['right'].set_linewidth(3)
                    fig.canvas.draw()
                    break

        for i, (mask, score) in enumerate(zip(masks, scores)):
            ax = axs[i]
            ax.imshow(image)
            # 假设 show_mask 和 show_points 为你自定义显示 mask 和点的函数
            # 在这里你可以简单地用透明度来叠加 mask，或者调用你的函数
            ax.imshow(mask, cmap='jet', alpha=0.7)
            ax.set_title(f"Mask {i+1}, Score: {score:.3f}", fontsize=14)
            ax.axis('off')

        fig.canvas.mpl_connect('button_press_event', on_click)
        plt.show()

    return masks, selected_mask

masks, selected_mask = get_mask("data/IMG_3.HEIC")

print(len(masks), selected_mask)

mask_to_save = (masks[selected_mask] * 255).astype(np.uint8)
# print("mask shape:", mask_to_save.shape)
# cv2.imwrite("data/mask.png", mask_to_save)

plt.imshow(mask_to_save, cmap='gray')
plt.title("Mask")
plt.axis('off')
plt.show() 

base = cv2.imread("data/base.png").astype(np.uint8)
base_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)

# target = cv2.imread("data/mask.png", cv2.IMREAD_GRAYSCALE)
# target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
target = mask_to_save

intersection = np.logical_and(base_gray, target).astype(np.uint8)
union = np.logical_or(base_gray, target).astype(np.uint8)
iou = intersection.sum() / union.sum()

print("IoU:", iou)