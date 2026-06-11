# %% [markdown]
# # **Part B Task 1: Top View Projection of an Image**
# 
# ---
# 
# ## **Objective**
# 
# In this task, you will implement **Task 1: Top View Projection of an Image (20 Marks)**.  
# 
# ---
# 
# ## **Instructions**
# 
# * Capture a **road image** (camera, phone, etc.).
# * Obtain the **corresponding satellite image** (Google Maps, etc.).
# * Perform preprocessing if needed (resize, grayscale, etc.).
# * Display both images and confirm correspondence.
# * Select corresponding points and compute homography.
# * Warp the road image to its **top-view projection**.
# * Perform segmentation (YOLO or another model on RoboFlow).
# * Apply the homography again to warp the segmented road into the top view.
# 
# ---
# 
# ## **Mathematical Formulation**
# 
# You must compute the homography matrix **H** manually as taught in class:
# 
# $$
# \begin{bmatrix}
# x'  \\
# y'  \\
# h
# \end{bmatrix}
# =
# \begin{bmatrix}
# h_1 & h_2 & h_3 \\
# h_4 & h_5 & h_6 \\
# h_7 & h_8 & h_9
# \end{bmatrix}
# \times
# \begin{bmatrix}
# x  \\
# y  \\
# 1
# \end{bmatrix}
# $$
# 
# ---
# 
# ## **Marks Breakdown**
# 
# * Displaying and preprocessing road + satellite images: **5 marks**
# * Correct corresponding coordinates: **5 marks**
# * Correct homography estimation: **5 marks**
# * Correct top-view projection: **5 marks**
# * Correct segmented top-view road: **5 marks**
# 
# ---
# 

# %%
#imports
import numpy as np
import matplotlib.pyplot as plt
import cv2
import requests
from io import BytesIO
from PIL import Image

# %% [markdown]
# ## 2. Preprocessing (if necessary)
# Apply optional preprocessing steps (resize, grayscale, denoising, etc.).
# 

# %%
#helper function so I can see the img as we go along
def show_images(images, titles=None, figsize=(12,6), cmap=None):
    n = len(images)
    plt.figure(figsize=figsize)
    for i,img in enumerate(images):
        plt.subplot(1, n, i+1)
        if img is None:
            plt.title("None")
            plt.axis('off')
            continue
        if img.ndim == 3:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(img, cmap=cmap)
        if titles:
            plt.title(titles[i])
        plt.axis('off')
    plt.show()

# %%
#resize so both have similar aspect ratio
def resize_to_width(img, ideal_w):
    h, w = img.shape[:2]
    factor = ideal_w / float(w)
    final = cv2.resize(img, (ideal_w, int(h*factor)), interpolation=cv2.INTER_AREA)
    return final

# %%
#preprocessing
road = cv2.imread("task1outputs/road.jpg")
satellite  = cv2.imread("task1outputs/satellite.jpg")

target_width = 800
road_new = resize_to_width(road, target_width)
satellite_new  = resize_to_width(satellite, target_width)

#grayscale example --------------- from testing ignore
#road_gray = cv2.cvtColor(road_new, cv2.COLOR_BGR2GRAY)
#satellite_gray  = cv2.cvtColor(satellite_new, cv2.COLOR_BGR2GRAY)

show_images([road_new, satellite_new], titles=["Road (before transformatoin", "Satellite (before transformation)"])
#show_images([road_gray, satellite_gray], titles=["Road (gray)", "Satellite (gray)"])

# %% [markdown]
# ## 3. Select Corresponding Points
# Select at least **4 pairs of points** manually from both images.  
# These will be used to compute the homography matrix manually.
# 

# %%
#road pts
road_pts = np.array([
    [1697,975],  #top right
    [1935,1097],  #bottom right
    [477,973],   #top left
    [215,1092],  #bottom left
], dtype=float)

#satellite points
sat_pts = np.array([
    [560,328],  #top right
    [585,391],  #bottom right
    [434,371],  #top left
    [454,429],  #bottom left
], dtype=float)


# %% [markdown]
# ## 4. Compute Homography Manually
# Compute the homography matrix H.  
# *Do not use `cv2.findHomography`.*
# 

# %%
def normalize_points(pts):
    pts = np.array(pts, dtype=float)
    centre = pts.mean(axis=0)
    center_pt = pts - centre
    mean_distance = np.mean(np.sqrt(np.sum(center_pt**2, axis=1)))
    if mean_distance == 0:
        scale = 1.0
    else:
        scale = np.sqrt(2) / mean_distance
    T = np.array([[scale, 0, -scale*centre[0]],
                  [0, scale, -scale*centre[1]],
                  [0, 0, 1]])
    # convert to homogeneous and transform
    homogenous = np.hstack([pts, np.ones((pts.shape[0],1))])
    norm_pts_h = (T @ homogenous.T).T
    norm_pts = norm_pts_h[:, :2]
    return T, norm_pts

# %%
def compute_homography_dlt(src_pts, dst_pts):
    n = src_pts.shape[0]
    if n < 4:
        raise ValueError("At least 4 point correspondences required.") #error handling
    
    # normalize
    T_src, src_n = normalize_points(src_pts)
    T_dst, dst_n = normalize_points(dst_pts)

    # build the 2n x 9 A matrix 
    A = []
    for (x, y), (xp, yp) in zip(src_n, dst_n):
        A.append([-x, -y, -1,  0,  0,  0, x*xp, y*xp, xp])
        A.append([ 0,  0,  0, -x, -y, -1, x*yp, y*yp, yp])
    A = np.array(A, dtype=float)

    # SVD OR EIGEN VALUE DECOMP HERE TO SOLVE Ah=0
    U, S, Vt = np.linalg.svd(A)
    h = Vt[-1, :]            # last row of V^T => eigenvector for smallest singular value
    H_norm = h.reshape(3,3)

    #denormalize H = T_dst^{-1} * H_norm * T_src
    Homography = np.linalg.inv(T_dst) @ H_norm @ T_src

    # normalize so H[2,2] == 1
    Homography = Homography / Homography[2,2]
    return Homography

# compute
H = compute_homography_dlt(road_pts, sat_pts)
print("Homography H:\n", H)


# %% [markdown]
# ## 5. Warp Road Image to Top View
# Apply the manually computed homography to warp the road image into the satellite top-view perspective.
# 

# %%
# Step 5: warp road into satellite frame



h_sat, w_sat = satellite_new.shape[:2]
warped_road_to_satellite = cv2.warpPerspective(road_new, H, (w_sat, h_sat), flags=cv2.INTER_LINEAR)

# viewing overlay
blended_img = cv2.addWeighted(cv2.cvtColor(satellite_new, cv2.COLOR_BGR2RGB), 0.5,cv2.cvtColor(warped_road_to_sat, cv2.COLOR_BGR2RGB), 0.5, 0)

show_images([road_new, satellite_new, warped_road_to_satellite, blended_img],titles=["Original Road", "Satellite (target)", "Warped Road -> Top view", "Blend (verification)"])

# %% [markdown]
# ## 6. Road Segmentation
# Use YOLO (or another segmentation model) to isolate the road region in the captured image.  
# Save and display the segmented result.
# 
# https://universe.roboflow.com/myproject-v9cff/road-segmentation-without-line/model/3
# 
# You can use this model or find an alternative model (whichever gives better results)

# %%
import os
from roboflow import Roboflow

# %%
rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY"))
project = rf.workspace().project("road-segmentation-without-line")
model = project.version(3).model

result = model.predict("task1outputs/road.jpg", confidence=100).json()

#just to see the output of isolating the road
model.predict("task1outputs/road.jpg").save("task1outputs/road_iso.jpg")
print("task1outputs/road_iso.jpg saved")

# %% [markdown]
# ## 7. Top View of Segmented Road
# Apply the same manually computed homography matrix to warp the segmented road image into the top view.
# 

# %%
#load segmented road frames from previous part
road_iso = cv2.imread("task1outputs/road_iso.jpg")  #isolated road reagion
h_sat, w_sat = satellite_new.shape[:2]              #sat img dimensions



road_iso = cv2.resize(road_iso, (road_iso.shape[1], road_iso.shape[0])) #sizes shld match


#making binary mask
mask = cv2.cvtColor(road_iso, cv2.COLOR_BGR2GRAY)
x, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
mask = (mask > 127).astype(np.uint8) * 255   #single channel 8bit mask


#warping mask and img
warped_mask = cv2.warpPerspective(mask, H, (w_sat, h_sat), flags=cv2.INTER_NEAREST)
warped_road = cv2.warpPerspective(road_iso, H, (w_sat, h_sat), flags=cv2.INTER_LINEAR)


#for visualizing warped road on satellite
satellite_rgb = cv2.cvtColor(satellite_new, cv2.COLOR_BGR2RGB)
overlay = satellite_rgb.copy()

#where warped mask == 255
#bledn it into the warped road
overlay[warped_mask == 255] = warped_road[warped_mask == 255]

# blend with some transparency to see alignment
blend_overlay = cv2.addWeighted(satellite_rgb, 0.6, overlay, 0.4, 0)







show_images([mask, warped_mask, warped_road, blend_overlay],titles=["Road mask (in the img itself)","Warped mask (satellite view)","Warped segmented road (satellite view (what we wanted)","Warped road overlayed onto the satellite"])

cv2.imwrite("task1outputs/final_road.jpg", warped_road)
#cv2.imwrite("task1outputs/warped_blend_overlay.jpg", cv2.cvtColor(blend_overlay, cv2.COLOR_RGB2BGR))


