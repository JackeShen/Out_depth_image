# 导入必要的库
import time  # 时间测量
import numpy as np  # 数值计算
import xml.etree.ElementTree as ET  # XML解析

from jax import jit, vmap  # JAX加速函数
import jax.numpy as jnp  # JAX的numpy接口


# ========== 旋转矩阵计算 ==========


def rot_x(o):
    """
    绕X轴旋转的旋转矩阵
    参数:
        o: 旋转角度（弧度）
    返回:
        3x3旋转矩阵
    """
    return jnp.array([
        [1, 0, 0],
        [0, jnp.cos(o), jnp.sin(o)],
        [0, -jnp.sin(o), jnp.cos(o)]])


def rot_y(p):
    """
    绕Y轴旋转的旋转矩阵
    参数:
        p: 旋转角度（弧度）
    返回:
        3x3旋转矩阵
    """
    return jnp.array([
        [jnp.cos(p), 0, -jnp.sin(p)],
        [0, 1, 0],
        [jnp.sin(p), 0, jnp.cos(p)]])


def rot_z(k):
    """
    绕Z轴旋转的旋转矩阵
    参数:
        k: 旋转角度（弧度）
    返回:
        3x3旋转矩阵
    """
    return jnp.array([
        [jnp.cos(k), jnp.sin(k), 0],
        [-jnp.sin(k), jnp.cos(k), 0],
        [0, 0, 1]])


def rot_zyx(o, p, k):
    """
    Z-Y-X旋转顺序的复合旋转矩阵（ extrinsic rotation）
    先绕Z轴旋转k，再绕Y轴旋转p，最后绕X轴旋转o
    参数:
        o: 绕X轴旋转角度（omega）
        p: 绕Y轴旋转角度（phi）
        k: 绕Z轴旋转角度（kappa）
    返回:
        3x3复合旋转矩阵
    """
    return rot_z(k) @ rot_y(p) @ rot_x(o)


# ========== 相机投影计算 ==========


def rms_dict(_s):
    """
    将3D点从世界坐标系转换到相机坐标系
    参数:
        _s: 包含点坐标和相机参数的字典
            - X, Y, Z: 3D点的世界坐标
            - Xs, Ys, Zs: 相机位置（世界坐标）
            - omega, phi, kappa: 相机旋转角度
    返回:
        相机坐标系中的3D点坐标
    """
    # 计算旋转矩阵
    R = rot_zyx(_s['omega'], _s['phi'], _s['kappa'])
    # 3D点坐标
    M = jnp.array([_s['X'], _s['Y'], _s['Z']])
    # 相机位置
    S = jnp.array([_s['Xs'], _s['Ys'], _s['Zs']])
    # 应用旋转和平移
    RMS = R @ (M - S)
    return RMS


def xy_frame(_s):
    """
    将相机坐标系中的3D点投影到归一化图像平面
    参数:
        _s: 包含点坐标和相机参数的字典
    返回:
        x, y: 归一化图像坐标
        z: 深度值（到相机的距离）
    """
    # 获取相机坐标系中的点
    RMS = rms_dict(_s)
    # 透视投影（除以z分量）
    m = - RMS / RMS[2]
    x, y, _ = m
    # 深度值取反（变为正数）
    z = -RMS[2]
    return x, y, z


def corr_dist_agi(x, y, _s):
    """
    应用相机畸变校正并计算最终图像坐标
    实现了Agisoft Metashape的相机模型
    参数:
        x, y: 归一化图像坐标
        _s: 包含相机内参的字典
            - width, height: 图像分辨率
            - f: 焦距
            - cx, cy: 主点坐标
            - k1-k5: 径向畸变系数
            - p1-p4: 切向畸变系数
            - b1, b2: 其他畸变参数
    返回:
        fx, fy: 最终图像坐标（像素）
    """
    # 计算径向距离平方
    rc = x ** 2 + y ** 2
    
    # 径向畸变校正
    dr = 1 + _s['k1'] * rc + _s['k2'] * rc ** 2 + _s['k3'] * rc ** 3 + _s['k4'] * rc ** 4 + _s['k5'] * rc ** 5
    drx = x * dr
    dry = y * dr
    
    # 切向畸变校正
    dtx = _s['p1'] * (rc + 2 * x ** 2) + 2 * _s['p2'] * x * y * (1 + _s['p3'] * rc + _s['p4'] * rc ** 2)
    dty = _s['p2'] * (rc + 2 * y ** 2) + 2 * _s['p1'] * x * y * (1 + _s['p3'] * rc + _s['p4'] * rc ** 2)
    
    # 应用畸变校正
    xp = drx + dtx
    yp = dry + dty
    
    # 计算最终图像坐标
    fx = _s['width'] * 0.5 + _s['cx'] + xp * _s['f'] + xp * _s['b1'] + yp * _s['b2']
    fy = _s['height'] * 0.5 + _s['cy'] + yp * _s['f']
    return fx, fy


def f_frame_agi(_s):
    """
    完整的Agisoft相机投影流程
    参数:
        _s: 包含所有相机参数和点坐标的字典
    返回:
        fx, fy: 图像坐标
        z: 深度值
        ins: 点是否在图像边界内的掩码
    """
    # 归一化图像坐标
    x, y, z = xy_frame(_s)
    
    # 计算图像边界
    w_2 = _s['width'] / _s['f'] / 2
    h_2 = _s['height'] / _s['f'] / 2
    
    # 检查点是否在视锥体内
    ins = (x >= -w_2) & (x < w_2) & (y >= -h_2) & (y < h_2) & (z > 0)
    
    # 调整y坐标以匹配Agisoft约定
    y = -y
    
    # 应用畸变校正并计算最终图像坐标
    fx, fy = corr_dist_agi(x, y, _s)
    return fx, fy, z, ins


# ========== 相机参数解析 ==========


def read_camera_file(filepath, offset):
    """
    读取相机外参文件
    参数:
        filepath: 相机外参文件路径
        offset: 坐标偏移量
    返回:
        包含每个相机ID及其外参的字典
    """
    data = {}
    with open(filepath, 'r') as file:
        for line in file:
            # 跳过注释行
            if line.startswith("#"):
                continue
            # 分割行数据
            values = line.strip().split()
            # 确保有足够的数据
            if len(values) < 16:
                continue
            # 相机ID
            photo_id = values[0]
            # 解析相机外参并应用偏移
            data[photo_id] = {
                "Xs": float(values[1]) - offset[0],  # 相机X位置
                "Ys": float(values[2]) - offset[1],  # 相机Y位置
                "Zs": float(values[3]) - offset[2],  # 相机Z位置
                "omega": np.radians(float(values[4])),  # 绕X轴旋转（转换为弧度）
                "phi": np.radians(float(values[5])),  # 绕Y轴旋转（转换为弧度）
                "kappa": np.radians(float(values[6])),  # 绕Z轴旋转（转换为弧度）
            }
    return data

def parse_calibration_xml(file_path):
    """
    解析相机内参XML文件
    参数:
        file_path: XML文件路径
    返回:
        包含相机内参的字典
    """
    tree = ET.parse(file_path)
    root = tree.getroot()

    # 初始化内参字典
    calibration_data = {
        'width': 0,  # 图像宽度
        'height': 0,  # 图像高度
        'f': 0.0,  # 焦距
        'cx': 0.0,  # 主点X坐标
        'cy': 0.0,  # 主点Y坐标
        'k1': 0.0,  # 径向畸变系数k1
        'k2': 0.0,  # 径向畸变系数k2
        'k3': 0.0,  # 径向畸变系数k3
        'k4': 0.0,  # 径向畸变系数k4
        'k5': 0.0,  # 径向畸变系数k5
        'p1': 0.0,  # 切向畸变系数p1
        'p2': 0.0,  # 切向畸变系数p2
        'p3': 0.0,  # 切向畸变系数p3
        'p4': 0.0,  # 切向畸变系数p4
        'b1': 0.0,  # 其他畸变参数b1
        'b2': 0.0,  # 其他畸变参数b2
    }

    # 解析XML元素
    for element in root:
        if element.tag in calibration_data:
            if element.tag in ['projection', 'date']:
                continue  # 跳过不需要的字段
            elif element.tag in ['width', 'height']:
                # 分辨率为整数
                calibration_data[element.tag] = int(element.text)
            else:
                # 其他参数为浮点数
                calibration_data[element.tag] = float(element.text)

    return calibration_data


# ========== 像素值获取与深度图计算 ==========


def get_pixel_values(image, i, j, in_bounds, nb_classes=10):
    """
    从图像中获取指定坐标的像素值
    使用JAX操作确保GPU加速
    参数:
        image: 2D图像数组
        i, j: 像素坐标
        in_bounds: 点是否在图像边界内的掩码
        nb_classes: 类别数量
    返回:
        像素值数组，超出边界的点用NaN标记
    """
    # 初始化像素值为NaN
    pixel_values = jnp.full((i.shape[0], nb_classes), jnp.nan)
    # 获取边界内点的像素值
    values = image[j[in_bounds], i[in_bounds]]
    # 将像素值设置到结果数组
    pixel_values = pixel_values.at[in_bounds].set(image[j[in_bounds], i[in_bounds]])
    pixel_values = pixel_values.at[in_bounds].set(values)
    return pixel_values


def compute_depth_map(i, j, z, depth_map, buffer_size, threshold=0.05):
    """
    计算深度图并进行可见性过滤
    只有深度接近最小深度的点才被视为可见
    参数:
        i, j: 像素坐标
        z: 深度值
        depth_map: 深度图数组
        buffer_size: 可见性过滤的缓冲区大小
        threshold: 深度阈值
    返回:
        更新后的深度图和可见性掩码
    """
    height, width = depth_map.shape
    
    # 定义缓冲区范围
    offsets = jnp.arange(-buffer_size, buffer_size + 1)  # 如buffer_size=3，则范围为-3到3
    
    # 创建缓冲区的所有偏移组合
    di, dj = jnp.meshgrid(offsets, offsets, indexing='ij')  # (7, 7)数组
    di = di.ravel()  # 扁平化
    dj = dj.ravel()
    
    # 计算每个点的邻域坐标
    neighbor_i = (i[:, None] + di).clip(0, width - 1)  # 边界裁剪
    neighbor_j = (j[:, None] + dj).clip(0, height - 1)  # 边界裁剪
    neighbor_depths = jnp.repeat(z[:, None], len(di), axis=1)  # 扩展深度值以匹配邻域形状
    
    # 扁平化用于高效索引
    neighbor_i = neighbor_i.ravel()
    neighbor_j = neighbor_j.ravel()
    neighbor_depths = neighbor_depths.ravel()
    
    # 更新深度图：每个像素取最小深度
    depth_map = depth_map.at[neighbor_j, neighbor_i].min(neighbor_depths)
    
    # 计算可见性：深度接近最小深度的点被视为可见
    visibility = jnp.abs(depth_map[j, i] - z) <= threshold
    
    return depth_map, visibility


def project_classes_into_image(i, j, classes, img_classes, buffer_size):
    """
    将3D点的类别投影到2D图像
    参数:
        i, j: 像素坐标
        classes: 点的类别
        img_classes: 图像类别数组
        buffer_size: 投影的缓冲区大小
    返回:
        更新后的图像类别数组
    """
    height, width = img_classes.shape
    
    # 定义缓冲区范围
    offsets = jnp.arange(-buffer_size, buffer_size + 1)
    
    # 创建缓冲区的所有偏移组合
    di, dj = jnp.meshgrid(offsets, offsets, indexing='ij')
    di = di.ravel()
    dj = dj.ravel()
    
    # 计算每个点的邻域坐标
    neighbor_i = (i[:, None] + di).clip(0, width - 1)
    neighbor_j = (j[:, None] + dj).clip(0, height - 1)
    neighbor_classes = jnp.repeat(classes[:, None], len(di), axis=1)
    
    # 扁平化用于高效索引
    neighbor_i = neighbor_i.ravel()
    neighbor_j = neighbor_j.ravel()
    neighbor_classes = neighbor_classes.ravel()
    
    # 将类别投影到图像
    img_classes = img_classes.at[neighbor_j, neighbor_i].set(neighbor_classes)
    
    return img_classes
