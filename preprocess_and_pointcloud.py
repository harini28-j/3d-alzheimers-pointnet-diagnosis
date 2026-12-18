import cv2
import numpy as np
import open3d as o3d
import glob

def create_3d_point_cloud(image_folder, threshold=50):
    slices = []
    # 1. Load & Preprocess 2D MRI slices
    for img_path in sorted(glob.glob(f"{image_folder}/*.jpg")):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (128, 128))
        # Remove noise using Gaussian Blur
        img = cv2.GaussianBlur(img, (3, 3), 0)
        slices.append(img)
    
    # 2. Stack 2D slices into a 3D Voxel Grid (z, y, x)
    volume = np.array(slices)
    
    # 3. Thresholding: Keep only brain tissue (ignore black background)
    z, y, x = np.where(volume > threshold)
    intensities = volume[z, y, x] / 255.0  # Normalize intensity (0 to 1)
    
    # Combine (x, y, z) coordinates
    points = np.column_stack((x, y, z))
    
    # 4. Create Open3D Point Cloud object & Save
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Add grayscale intensity as color
    colors = np.column_stack((intensities, intensities, intensities))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    o3d.io.write_point_cloud("brain_point_cloud.ply", pcd)
    print(f"3D Point Cloud saved with {len(points)} points!")
    return pcd

if __name__ == "__main__":
    print("3D MRI Point Cloud Pipeline Ready.")
