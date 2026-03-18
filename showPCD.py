import open3d as o3d
import numpy as np
import cv2

PCD_PATH = "frame.pcd"
W, H = 640, 480

pcd = o3d.io.read_point_cloud(PCD_PATH)

# 取出 xyz
points = np.asarray(pcd.points, dtype=np.float32)   # (307200, 3)
xyz_map = points.reshape(H, W, 3)                   # (480, 640, 3)

# 取出 rgb
colors = np.asarray(pcd.colors, dtype=np.float32)   # Open3D 會轉成 0~1
rgb_image = (colors.reshape(H, W, 3) * 255).astype(np.uint8)

print("xyz_map shape:", xyz_map.shape)
print("rgb_image shape:", rgb_image.shape)

# 顯示影像確認
cv2.imshow("rgb", cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()