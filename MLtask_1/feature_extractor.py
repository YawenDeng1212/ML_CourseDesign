import os
import cv2
import numpy as np
from skimage.feature import hog

IMG_SIZE = (256, 256)


def extract_hog_features(img):
    """提取 HOG 特征"""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, IMG_SIZE)
        features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True,
            block_norm='L2-Hys'
        )
        return np.array(features, dtype=np.float32)
    except:
        return np.zeros(1764, dtype=np.float32)


def extract_plant_color_features(img):
    """增强的植物颜色特征"""
    try:
        img_resized = cv2.resize(img, IMG_SIZE)
        features = []
        hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
        green_lower = np.array([25, 30, 20])
        green_upper = np.array([95, 255, 255])
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        green_ratio = np.sum(green_mask > 0) / green_mask.size
        features.append(green_ratio)
        for i in range(3):
            channel = hsv[:, :, i]
            features.extend([
                np.mean(channel),
                np.std(channel),
                np.median(channel),
                np.percentile(channel, 25),
                np.percentile(channel, 75)
            ])
        for i in range(3):
            hist = cv2.calcHist([hsv], [i], None, [32], [0, 256]).flatten()
            hist = hist / (hist.sum() + 1e-7)
            features.extend(hist.tolist())
        b, g, r = cv2.split(img_resized)
        features.append(np.mean(g) - np.mean(r))
        features.append(np.mean(g) - np.mean(b))
        features.append(np.mean(r) - np.mean(b))
        green_channel = g.astype(np.float32)
        features.append(np.mean(green_channel))
        features.append(np.std(green_channel))
        features.append(np.percentile(green_channel, 90))
        saturation = hsv[:, :, 1]
        features.append(np.mean(saturation))
        features.append(np.std(saturation))
        arr = np.array(features, dtype=np.float32)
        if arr.size < 200:
            arr = np.pad(arr, (0, 200 - arr.size), mode='constant')
        else:
            arr = arr[:200]
        return arr
    except:
        return np.zeros(200, dtype=np.float32)


def extract_vein_features(img):
    """叶脉特征"""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        features = [
            np.mean(magnitude),
            np.std(magnitude),
            np.percentile(magnitude, 90)
        ]
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features.extend([np.mean(np.abs(laplacian)), np.std(np.abs(laplacian))])
        mean_local = cv2.blur(gray, (5, 5))
        contrast = np.std((gray.astype(np.float32) - mean_local.astype(np.float32)))
        features.append(contrast)
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / edges.size
        features.append(edge_density)
        arr = np.array(features, dtype=np.float32)
        if arr.size < 8:
            arr = np.pad(arr, (0, 8 - arr.size), mode='constant')
        else:
            arr = arr[:8]
        return arr
    except:
        return np.zeros(8, dtype=np.float32)


def extract_shape_features(img):
    """形状特征"""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, IMG_SIZE)
        features = []
        edges = cv2.Canny(gray, 30, 100)
        edge_density = np.sum(edges > 0) / edges.size
        features.append(edge_density)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            areas = [cv2.contourArea(c) for c in contours]
            features.append(np.mean(areas))
            features.append(np.std(areas) if len(areas) > 1 else 0.0)
            features.append(len(contours))
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            if perimeter > 0:
                features.append(4 * np.pi * area / (perimeter ** 2))
            else:
                features.append(0.0)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                features.append(area / hull_area)
            else:
                features.append(0.0)
            if len(largest_contour) >= 5:
                try:
                    ellipse = cv2.fitEllipse(largest_contour)
                    (x, y), (w, h), angle = ellipse
                    if w > 0:
                        features.append(h / w)
                except:
                    features.append(0.0)
        arr = np.array(features, dtype=np.float32)
        if arr.size < 10:
            arr = np.pad(arr, (0, 10 - arr.size), mode='constant')
        else:
            arr = arr[:10]
        return arr
    except:
        return np.zeros(10, dtype=np.float32)


def extract_texture_features(img):
    """纹理特征"""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))
        features = []
        for sigma in [1, 2, 3]:
            k = int(sigma * 2 + 1)
            blurred = cv2.GaussianBlur(gray, (k, k), sigma)
            diff = np.abs(gray.astype(np.float32) - blurred.astype(np.float32))
            features.append(np.mean(diff))
            features.append(np.std(diff))
        arr = np.array(features, dtype=np.float32)
        if arr.size < 6:
            arr = np.pad(arr, (0, 6 - arr.size), mode='constant')
        else:
            arr = arr[:6]
        return arr
    except:
        return np.zeros(6, dtype=np.float32)


def extract_all_features(img):
    """提取所有特征"""
    hog_f = extract_hog_features(img)
    color_f = extract_plant_color_features(img)
    vein_f = extract_vein_features(img)
    shape_f = extract_shape_features(img)
    texture_f = extract_texture_features(img)
    return np.concatenate([hog_f, color_f, vein_f, shape_f, texture_f])
