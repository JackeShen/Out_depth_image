#!/usr/bin/env python3
"""
批量深度图生成脚本

功能：
1. 批量处理多张图片
2. 为每张图片生成对应的深度图
3. 保存深度图到指定目录

使用方法：
1. 打开脚本文件
2. 在main函数的"配置参数"部分修改文件路径
3. 运行脚本：python batch_depth_map_generator.py
"""

import os
import numpy as np
import json
from tqdm import tqdm
import logging
from PIL import Image
import laspy

# 导入fast_proj.py中的函数
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'projection'))
from fast_proj import (
    rot_x, rot_y, rot_z, rot_zyx,
    rms_dict, xy_frame, corr_dist_agi, f_frame_agi,
    compute_depth_map, parse_calibration_xml
)

# 设置JAX在CPU上运行（如果需要）
import jax
jax.config.update('jax_platform_name', 'cpu')
import jax.numpy as jnp
from jax import jit, vmap

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def read_camera_pose(pose_file, image_name=None):
    """
    读取相机外参文件
    参数:
        pose_file: 相机外参文件路径
        image_name: 图像名称（可选）
    返回:
        相机外参字典或包含所有相机外参的字典
    """
    data = {}
    with open(pose_file, 'r') as file:
        for line in file:
            if line.startswith("#"):
                continue
            values = line.strip().split()
            if len(values) < 7:
                continue
            photo_id = values[0]    # 照片ID
            
            data[photo_id] = {
                "Xs": float(values[1]),
                "Ys": float(values[2]),
                "Zs": float(values[3]),
                "omega": np.radians(float(values[4])),
                "phi": np.radians(float(values[5])),
                "kappa": np.radians(float(values[6])),
            }
    
    if image_name:
        image_id = os.path.splitext(os.path.basename(image_name))[0]
        if image_id in data:
            logging.info(f"找到图像 {image_id} 的相机参数")
            return data[image_id]
        else:
            logging.warning(f"未找到图像 {image_id} 的相机参数，返回第一个相机的参数")
            return next(iter(data.values())) if data else None
    
    return data


def read_image_list(image_list_file):
    """
    读取image_list.json文件
    参数:
        image_list_file: image_list.json文件路径
    返回:
        图像信息列表
    """
    try:
        with open(image_list_file, 'r') as f:
            image_list = json.load(f)
        logging.info(f"成功读取image_list.json文件，共包含 {len(image_list)} 张照片")
        return image_list
    except Exception as e:
        logging.error(f"读取image_list.json文件失败：{e}")
        return []


def lidar_to_depth_map(
    las_file, 
    image_info, 
    calib_file, 
    pose_file, 
    output_dir,
    buffer_size=4,
    threshold=1.0,
    batch_size=1000000
):
    """
    为单张图像生成深度图
    参数:
        las_file: LAS文件路径
        image_info: 图像信息字典
        calib_file: 相机内参XML文件路径
        pose_file: 相机外参文件路径
        output_dir: 深度图输出目录
        buffer_size: 深度图计算的缓冲区大小
        threshold: 可见性过滤的深度阈值
        batch_size: 批处理大小
    """
    # 获取图像信息
    image_id = image_info["id"]
    image_path = image_info["path"]
    origin_path = image_info.get("origin_path", "")
    image_width = image_info.get("width", 5280)
    image_height = image_info.get("height", 3956)
    
    # 创建子目录
    depth_images_dir = os.path.join(output_dir, "depth_images")
    depth_npy_dir = os.path.join(output_dir, "depth_npy")
    os.makedirs(depth_images_dir, exist_ok=True)
    os.makedirs(depth_npy_dir, exist_ok=True)
    
    # 生成输出文件路径
    output_file = os.path.join(depth_images_dir, f"{image_id}_depth_map.png")
    
    logging.info(f"处理图像: {image_id}")
    logging.info(f"图像路径: {image_path}")
    logging.info(f"输出路径: {output_file}")
    
    # 1. 读取LiDAR文件
    logging.info("读取LiDAR文件...")
    try:
        las = laspy.read(las_file)
        X, Y, Z = las.x, las.y, las.z
        nb_pts = X.shape[0]
        logging.info(f"点云点数: {nb_pts:,}")
    except Exception as e:
        logging.error(f"读取LiDAR文件失败: {e}")
        return False
    
    # 2. 读取相机参数
    logging.info("读取相机内参...")
    try:
        calib_data = parse_calibration_xml(calib_file)
    except Exception as e:
        logging.error(f"读取相机内参失败: {e}")
        return False
    
    logging.info("读取相机外参...")
    try:
        # 使用图像ID查找相机参数
        camera_pose = read_camera_pose(pose_file, image_id)
        if not camera_pose:
            logging.error("无法读取相机外参")
            return False
    except Exception as e:
        logging.error(f"读取相机外参失败: {e}")
        return False
    
    # 3. 合并相机参数
    params_values = {
        **calib_data,
        **camera_pose
    }
    
    # 4. 坐标偏移，提高计算精度
    offset = [int(X[0]), int(Y[0]), int(Z[0])]
    X_offset = X - offset[0]
    Y_offset = Y - offset[1]
    Z_offset = Z - offset[2]
    params_values["Xs"] -= offset[0]
    params_values["Ys"] -= offset[1]
    params_values["Zs"] -= offset[2]
    
    # 5. 初始化深度图
    depth_map = jnp.full((image_height, image_width), jnp.inf)
    
    # 6. 批处理投影
    logging.info("开始投影计算...")
    f_proj = None
    
    for start in tqdm(range(0, nb_pts, batch_size), desc=f"处理 {image_id} 的点云批次"):
        end = min(start + batch_size, nb_pts)
        
        # 设置点云数据
        params_values["X"] = X_offset[start:end]
        params_values["Y"] = Y_offset[start:end]
        params_values["Z"] = Z_offset[start:end]
        
        # 延迟初始化投影函数
        if f_proj is None:
            in_axes_dict = {key: None for key in params_values}
            for v in ['X', 'Y', 'Z']:
                in_axes_dict[v] = 0
            f_proj = jit(vmap(f_frame_agi, in_axes=(in_axes_dict,)))
        
        # 执行投影
        try:
            x, y, z, in_bounds = f_proj(params_values)
            
            # 转换为像素坐标
            i, j = x.astype(int), y.astype(int)
            
            # 只保留在图像边界内的点
            in_bounds = in_bounds & (i >= 0) & (i < image_width) & (j >= 0) & (j < image_height)
            
            if jnp.sum(in_bounds) == 0:
                continue
            
            i_in_bounds = i[in_bounds]
            j_in_bounds = j[in_bounds]
            z_in_bounds = z[in_bounds]
            
            # 计算深度图
            depth_map, _ = compute_depth_map(
                i_in_bounds, j_in_bounds, z_in_bounds, depth_map,
                buffer_size=buffer_size, threshold=threshold
            )
        except Exception as e:
            logging.error(f"投影计算失败: {e}")
            continue
    
    # 7. 转换深度图格式
    logging.info("处理深度图...")
    try:
        depth_map_np = np.array(depth_map)
        
        # 将无穷大值替换为0
        depth_map_np[depth_map_np == np.inf] = 0
        
        # 确保输出目录存在（在保存任何文件之前）
        output_dir_path = os.path.dirname(output_file)
        if not os.path.exists(output_dir_path):
            os.makedirs(output_dir_path, exist_ok=True)
            logging.info(f"创建输出目录: {output_dir_path}")
        
        # 保存原始浮点深度图（用于训练ZoeDepth）到npy文件夹
        depth_file_npy = os.path.join(depth_npy_dir, f"{image_id}_depth_meters.npy")
        np.save(depth_file_npy, depth_map_np.astype(np.float32))
        logging.info(f"真实米制深度图保存成功: {depth_file_npy}")
        
        # 保存16位深度图（使用KITTI格式：米×256）到depth_images文件夹
        depth_file_16bit = os.path.join(depth_images_dir, f"{image_id}_depth_16bit.png")
        if np.max(depth_map_np) > 0:
            # KITTI格式：像素值 = 深度(米) × 256
            depth_16bit = (depth_map_np * 256).astype(np.uint16)
        else:
            depth_16bit = np.zeros_like(depth_map_np, dtype=np.uint16)
        depth_image_16bit = Image.fromarray(depth_16bit)
        if depth_image_16bit.mode != 'I;16':
            depth_image_16bit = depth_image_16bit.convert('I;16')
        depth_image_16bit.save(depth_file_16bit)
        logging.info(f"16位深度图保存成功(KITTI格式): {depth_file_16bit}")
        logging.info(f"深度范围: {depth_map_np.min():.2f}m - {depth_map_np.max():.2f}m")
        
        # 保存可视化深度图（8位灰度，用于查看）
        if depth_map_np.dtype in [np.float32, np.float64, np.float16]:
            if np.max(depth_map_np) > 0:
                # 归一化到0-1范围
                depth_map_np = depth_map_np / np.max(depth_map_np)
                # 转换到0-255范围并转换为uint8
                depth_map_np = (depth_map_np * 255).astype(np.uint8)
            else:
                # 如果所有值都是0，直接转换为uint8
                depth_map_np = np.zeros_like(depth_map_np, dtype=np.uint8)
        elif depth_map_np.dtype != np.uint8:
            # 如果是其他非8位格式，转换为uint8
            depth_map_np = depth_map_np.astype(np.uint8)
    except Exception as e:
        logging.error(f"处理深度图失败: {e}")
        return False
    
    # 8. 保存可视化深度图
    logging.info(f"保存深度图到: {output_file}")
    try:
        # 确保输出目录存在（已在前面创建）
        
        # 创建图像并保存为PNG
        depth_image = Image.fromarray(depth_map_np)
        # 确保图像模式为'L'（8位灰度）
        if depth_image.mode != 'L':
            depth_image = depth_image.convert('L')
        depth_image.save(output_file)
        logging.info(f"可视化深度图保存成功: {output_file}")
        return True
    except Exception as e:
        logging.error(f"保存深度图失败: {e}")
        return False


def batch_generate_depth_maps(
    las_file,
    image_list_file,
    calib_file,
    pose_file,
    output_dir,
    buffer_size=4,
    threshold=1.0,
    batch_size=1000000
):
    """
    批量生成深度图
    参数:
        las_file: LAS文件路径
        image_list_file: image_list.json文件路径
        calib_file: 相机内参XML文件路径
        pose_file: 相机外参文件路径
        output_dir: 深度图输出目录
        buffer_size: 深度图计算的缓冲区大小
        threshold: 可见性过滤的深度阈值
        batch_size: 批处理大小
    """
    # 1. 读取image_list.json文件
    image_list = read_image_list(image_list_file)
    if not image_list:
        logging.error("没有找到照片信息，批量处理失败")
        return
    
    # 2. 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"创建输出目录: {output_dir}")
    
    # 3. 批量处理每张照片
    logging.info(f"开始批量生成深度图，共 {len(image_list)} 张照片")
    
    success_count = 0
    failure_count = 0
    
    for i, image_info in enumerate(image_list):
        logging.info(f"\n处理第 {i+1}/{len(image_list)} 张照片")
        
        # 生成深度图
        success = lidar_to_depth_map(
            las_file,
            image_info,
            calib_file,
            pose_file,
            output_dir,
            buffer_size,
            threshold,
            batch_size
        )
        
        if success:
            success_count += 1
        else:
            failure_count += 1
    
    logging.info(f"\n批量生成深度图完成")
    logging.info(f"成功: {success_count} 张")
    logging.info(f"失败: {failure_count} 张")


def main():
    """主函数"""
    # ==========================================
    # 配置参数 - 直接在此处修改文件路径
    # ==========================================
    # 文件路径
    las_file = r"C:\Users\11137\Desktop\dissertation\点云文件与图片与内参等信息的一部分\lidar\Merged clouds.las"        # LiDAR LAS文件路径
    image_dir = r"C:\Users\11137\Desktop\dissertation\三维点云到二维图像投影\image"  # 图片目录路径
    calib_file = r"C:\Users\11137\Desktop\ImageVote_GridNet-HD_baseline_main\camera_calibration_generated.xml"    # 相机内参XML文件路径
    pose_file = r"C:\Users\11137\Desktop\ImageVote_GridNet-HD_baseline_main\Cameras.txt"     # 相机外参文件路径
    output_dir = r"C:\Users\11137\Desktop\ImageVote_GridNet-HD_baseline_main\depth_maps\depthForTrain"  # 深度图输出目录
    
    # 可选参数
    buffer_size = 8      # 深度图计算的缓冲区大小
    threshold = 1.0       # 可见性过滤的深度阈值
    batch_size = 1000000  # 批处理大小（CPU环境建议：500,000-2,000,000）
    max_images = 0     # 最多处理图片数量，设为0表示处理所有图片
    
    # 从图片目录生成图像列表
    image_list = []
    if os.path.exists(image_dir):
        for filename in os.listdir(image_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_path = os.path.join(image_dir, filename)
                image_id = os.path.splitext(filename)[0]
                try:
                    from PIL import Image
                    with Image.open(image_path) as img:
                        width, height = img.size
                except:
                    width, height = 5280, 3956
                
                image_list.append({
                    "id": image_id,
                    "path": image_path,
                    "origin_path": image_path,
                    "width": width,
                    "height": height
                })
        
        # 按文件名排序，确保处理顺序一致
        image_list.sort(key=lambda x: x["id"])
        
        # 限制处理数量
        if max_images > 0 and len(image_list) > max_images:
            image_list = image_list[:max_images]
            logging.info(f"从目录 {image_dir} 生成图像列表，限制处理为前 {len(image_list)} 张照片")
        else:
            logging.info(f"从目录 {image_dir} 生成图像列表，共 {len(image_list)} 张照片")
    else:
        logging.error(f"图片目录 {image_dir} 不存在")
        return
    
    # 批量处理每张照片
    logging.info(f"开始批量生成深度图，共 {len(image_list)} 张照片")
    
    success_count = 0
    failure_count = 0
    
    # 用于存储生成的文件信息
    file_records = []
    
    # 读取相机内参获取焦距
    calib_data = parse_calibration_xml(calib_file)
    focal_length = calib_data.get('f', 0.0)
    logging.info(f"焦距: {focal_length}")
    
    for i, image_info in enumerate(image_list):
        logging.info(f"\n处理第 {i+1}/{len(image_list)} 张照片")
        
        # 生成深度图
        success = lidar_to_depth_map(
            las_file,
            image_info,
            calib_file,
            pose_file,
            output_dir,
            buffer_size,
            threshold,
            batch_size
        )
        
        if success:
            success_count += 1
            # 记录文件信息
            image_id = image_info["id"]
            rgb_path = image_info["path"]
            # 16位深度图路径（保存在depth_images子目录）
            depth_path_png = os.path.join(output_dir, "depth_images", f"{image_id}_depth_16bit.png")
            # npy深度图路径（保存在depth_npy子目录）
            depth_path_npy = os.path.join(output_dir, "depth_npy", f"{image_id}_depth_meters.npy")
            file_records.append({
                "rgb": rgb_path,
                "depth": depth_path_png,
                "depth_npy": depth_path_npy
            })
        else:
            failure_count += 1
    
    # 生成训练用的两列格式txt文件（使用16位深度图）
    if file_records:
        train_file_png = os.path.join(output_dir, "train_files.txt")
        with open(train_file_png, 'w') as f:
            for record in file_records:
                f.write(f"{record['rgb']} {record['depth']}\n")
        logging.info(f"训练用文件列表(16位深度图)已保存: {train_file_png}")
        
        # 生成训练用的两列格式txt文件（使用npy深度图）
        train_file_npy = os.path.join(output_dir, "train_files_npy.txt")
        with open(train_file_npy, 'w') as f:
            for record in file_records:
                f.write(f"{record['rgb']} {record['depth_npy']}\n")
        logging.info(f"训练用文件列表(npy深度图)已保存: {train_file_npy}")
    
    logging.info(f"\n批量生成深度图完成")
    logging.info(f"成功: {success_count} 张")
    logging.info(f"失败: {failure_count} 张")


if __name__ == '__main__':
    main()
