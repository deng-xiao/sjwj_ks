import cv2
import numpy as np


def extract_features(img):
    img_resized = cv2.resize(img, (64, 64))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
    hist = hist.flatten() / (64 * 64)
    
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = np.sum(edges > 0) / (64 * 64)
    
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten() / (64 * 64)
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten() / (64 * 64)
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten() / (64 * 64)
    
    center_y, center_x = 32, 32
    face_region = gray[center_y-15:center_y+15, center_x-15:center_x+15]
    face_hist = cv2.calcHist([face_region], [0], None, [16], [0, 256]).flatten() / (30 * 30)
    
    features = np.concatenate([hist, [edge_ratio], h_hist, s_hist, v_hist, face_hist])
    
    return features


def extract_features_from_path(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    return extract_features(img)