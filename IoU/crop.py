from pillow_heif import register_heif_opener
from PIL import Image
import glob


# 注册 HEIC 支持
register_heif_opener()

i = 0

img = Image.open("data/input.HEIC")

# width, height = img.size
# target_ratio = 1

# # 计算裁剪区域（居中裁剪）
# if width / height > target_ratio:
#     # 太宽，裁剪左右
#     new_width = int(height * target_ratio)
#     left = (width - new_width) // 2
#     right = left + new_width
#     crop_area = (left, 0, right, height)
# else:
#     # 太高，裁剪上下
#     new_height = int(width / target_ratio)
#     top = (height - new_height) // 2
#     bottom = top + new_height
#     crop_area = (0, top, width, bottom)

# # for heic_file in glob.glob("data/*.HEIC"):
# # img = Image.open(heic_file)
# # 3. 裁剪并保存
# cropped_img = img.crop(crop_area)
# cropped_img.save(f"data/IMG_{i}.jpg")  # 保存为 JPG 或其他格式



width, height = img.size

# 定义要裁剪的像素（左、上、右、下）
crop_pixels = (450, 1450, 100, 800)  # (left, top, right, bottom)

# 计算新尺寸（确保最终是 1:1）
new_width = width - crop_pixels[0] - crop_pixels[2]  # 原宽度 - 左裁 - 右裁
new_height = height - crop_pixels[1] - crop_pixels[3]  # 原高度 - 上裁 - 下裁

# 检查是否满足 1:1
if new_width != new_height:
    # 如果不满足，取较小值（强制 1:1）
    final_size = min(new_width, new_height)
    new_width = final_size
    new_height = final_size

# 计算裁剪区域
crop_area = (
    crop_pixels[0],  # left
    crop_pixels[1],  # top
    crop_pixels[0] + new_width,  # right
    crop_pixels[1] + new_height,  # bottom
)

for heic_file in glob.glob("data/*.HEIC"):
    img = Image.open(heic_file)
    # 3. 裁剪并保存
    cropped_img = img.crop(crop_area)
    cropped_img.save(f"data/IMG_{i}.jpg")
    i+= 1