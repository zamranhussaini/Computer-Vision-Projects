# %% [markdown]
# # Assignment — Part A: Transformation
# 
# In this part of the assignment, we will explore **planar transformations** using **homography**.
# 
# A **homography** is a 3×3 projective transformation that maps points from one plane to another.  
# It allows us to **warp** an image so that it aligns geometrically within another image or video.  
# This principle is the foundation of **planar transformations** — where one visual element (such as an image or video) is projected onto another in a consistent perspective.
# 
# ---
# 
# ## Learning Objectives
# By completing this part, you will learn:
# 1. How to extract and match image features using SIFT and SuperGlue.
# 2. How to compute a **homography matrix** from point correspondences.
# 3. How to perform **perspective warping** and **overlay composition**.
# 4. How to stabilize overlays across frames of a video.
# 
# ---
# 
# ## Task Overview
# 
# We will perform three major overlay tasks:
# 
# - **Task A1:** Overlay an **image onto an image**.  
# - **Task A2:** Overlay an **image onto a video**.  
# - **Task A3:** Overlay a **video onto a video**.  
# 
# Each task builds conceptually upon the previous one.  
# We will start with **manual correspondences**, move to **SIFT-based feature matching**, and finally integrate a **deep learning matcher** (**SuperPoint + SuperGlue**) for improved robustness.

# %%
# ==============================================================
# Setup
# ==============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

%matplotlib inline

def show_images(imgs, titles=None, cmap=None):
    # TODO: Complete the visualization function here
    total_imgs = len(imgs)
    plt.figure(figsize=(5 * total_imgs, 5))

    for i, image in enumerate(imgs):
        plt.subplot(1, n, i + 1)
        if len(image.shape) == 3 and image.shape[2] == 3: #open cv uses bgr so convert to rgb
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.imshow(image, cmap=cmap)
        if titles: #if title arg is included
            plt.title(titles[i], fontsize=10)
        plt.axis('off')

    plt.tight_layout() #clean layout
    plt.show()

# %% [markdown]
# ## Step 1: Feature Matching (SIFT Baseline)
# 
# ### Concept:
# To compute a homography, we need **corresponding points** between two images (e.g., corners, edges, or other distinctive features).  
# We use **SIFT (Scale-Invariant Feature Transform)** to:
# - Detect keypoints that are stable under scale and rotation.
# - Compute unique descriptors for each keypoint.
# - Match keypoints between two images using **descriptor similarity**.
# 
# After matching, we apply **Lowe’s ratio test** to filter out poor matches.
# 
# You will now implement the SIFT-based feature matcher class.

# %%
# ==============================================================
# Step 1: Feature Matching using SIFT
# ==============================================================

class SIFTMatcher:
    def __init__(self):
        """Initialize SIFT detector and brute-force matcher."""
        # TODO: Initialize SIFT and BFMatcher
        self.sift =  cv2.SIFT_create()
        self.bfmatcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False) #brute force matcher using l2 norm

    def find_matches(self, imgA, imgB, ratio_thresh=0.75):
        """
        Detects SIFT features and finds good matches using Lowe's ratio test.
        Returns: point correspondences (ptsA, ptsB)
        """
        # TODO: Implement SIFT detection, description, and ratio test

        #converting to grascale for computation speed and just to simplify (colour doesnt give any useful info for matching)
        if len(imgA.shape) == 3:
          grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
        else:
          grayA = imgA
        if len(imgB.shape) == 3:
          grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)
        else:
          grayB = imgB

        keypointsA, descriptorsA = self.sift.detectAndCompute(grayA, None) #detectAndCompute SFIT keypoints and descriptors for each img
        keypointsB, descriptorsB = self.sift.detectAndCompute(grayB, None)

        matches = self.bfmatcher.knnMatch(descriptorsA, descriptorsB, k=2) #matching descriptors; k=2 gives us the best and 2nd best match for lowes ratio later

        filtered_matches = []
        for m, n in matches: #lowes test
            if m.distance < ratio_thresh * n.distance:
                filtered_matches.append(m)

        pointsA = []
        pointsB = []

        for m in filtered_matches:
            pointsA.append(keypointsA[m.queryIdx].pt) # final coordinates
            pointsB.append(keypointsB[m.trainIdx].pt)

        pointsA = np.float32(pointsA) #convert to numpy array
        pointsB = np.float32(pointsB)

        return pointsA, pointsB, keypointsA, keypointsB, filtered_matches

# %% [markdown]
# ## Step 2: Homography Estimation (RANSAC)
# 
# ### Concept:
# A **homography matrix (H)** transforms coordinates from one image plane to another.  
# However, due to mismatched points and noise, we use **RANSAC (Random Sample Consensus)** to estimate a robust transformation.
# 
# RANSAC repeatedly:
# - Selects a random subset of point pairs.
# - Computes a candidate homography.
# - Evaluates how many pairs agree with it (called **inliers**).
# - Selects the model with the highest inlier count.
# 
# You will now write a helper function to compute homography using OpenCV.

# %%
# ==============================================================
# Step 2: Homography Estimation
# ==============================================================

def compute_homography(ptsA, ptsB):
    """
    Computes the homography matrix H using RANSAC.
    Inputs: matched points (ptsA, ptsB)
    Output: homography matrix H and inlier mask
    """
    # TODO: Use cv2.findHomography() with RANSAC
    matrix_H, mask = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, ransacReprojThreshold = 5.0)
    return matrix_H, mask

# %% [markdown]
# ## Step 3: Warping and Compositing
# 
# Once the homography matrix **H** is computed, we can transform (warp) the overlay image so that it correctly aligns with the target surface.
# 
# In this step, you will:
# 1. **Warp the overlay image** using `cv2.warpPerspective()` so it fits the target plane.
# 2. **Generate a feathered mask** to softly blend the overlay edges and make the transition smooth.
# 3. **Blend** the warped overlay with the destination image using weighted addition.
# 
# You will implement two small functions:
# - `feather_mask()` — to create a soft-edged mask.
# - `warp_and_composite()` — to warp the source and blend it with the destination using the mask.

# %%
# ==============================================================
# Step 3: Warping and Compositing
# ==============================================================

def feather_mask(img, k=21):
    """Create a soft mask from non-black regions of the image."""
    # TODO: convert to grayscale, threshold, blur, normalize

    if len(img.shape) == 3:
        grayscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = img

    #1 for not black pixels and 0 for black (threshold)
    _, mask = cv2.threshold(grayscale, 1, 255, cv2.THRESH_BINARY)

    #gaussain blur to soften edges
    mask = cv2.GaussianBlur(mask, (k, k), 0)

    #normalizing mask
    feather_mask = mask.astype(np.float32) / 255.0

    return feather_mask


def warp_and_composite(src, dst, H):
    """Warp the source onto destination using homography and blend."""
    # TODO: get dst size
    # TODO: warp src with cv2.warpPerspective()
    # TODO: create feathered mask from warped overlay
    # TODO: blend warped overlay with dst


    h, w = dst.shape[:2] #height and width of dst

    warped_image = cv2.warpPerspective(src, H, (w, h)) #warp using H

    mask = feather_mask(warped_image) #creating feathered mask using previous function

    #mask is only 2 channels so convert to 3 channels because img is coloured using 3 channels
    if len(mask.shape) == 2:
        mask = cv2.merge([mask, mask, mask])

    final_image = warped_image * mask + dst * (1 - mask) #blend using weighted sum

    #final_img = np.clip(final_img, 0, 255).astype(np.uint8) #ensuring valid output (testing pls ignore)

    return final_image

# %% [markdown]
# ## Task A1 — Overlay Image on Image
# 
# ### Objective:
# Overlay a static image (rick_and_morty.jpg) onto another image (monitor.jpg).
# 
# ### Steps:
# 1. Load the **target image** (rick_and_morty.jpg).  
# 2. Load the **overlay image** (monitor.jpg).  
# 3. Manually specify four corner points of the target area you may use paint or whatever suits you.  
# 4. Define the corners of the overlay image.  
# 5. Compute the **homography H** and apply the warp.
# 
# You will use your `compute_homography()` and `warp_and_composite()` functions here.

# %%
# ==============================================================
# Task A1: Image on Image
# ==============================================================

# TODO: Load target and overlay images
# TODO: Define 4 corner points for monitor and overlay
# TODO: Compute homography using your function
# TODO: Warp and blend overlay image onto target



overlay = cv2.imread("PartA_dataset/rick_and_morty.jpg") 
bg = cv2.imread("PartA_dataset/monitor.jpg")          

#coordinates of monitor screen (found using photoshop)
pts_bg = np.float32([
    [427, 166],   
    [1123, 179],  
    [1116, 560],  
    [430, 555]    
])

h, w = overlay.shape[:2]
overlay_points = np.float32([ #corners of rick and morty image
    [0, 0],         
    [w - 1, 0],     
    [w - 1, h - 1], 
    [0, h - 1]      
])

H, _ = compute_homography(overlay_points, pts_bg)

# warp and blend
final = warp_and_composite(overlay, bg, H)

# display and save
cv2.destroyAllWindows()

cv2.imwrite("result_overlay.jpg", final)


# %% [markdown]
# ## Task A2 — Overlay Image on Video
# 
# ### Concept:
# Extend Task A1 to dynamic frames.  
# You will overlay an image (rick_and_morty.jpg) onto a **moving video** by tracking the monitor over time (monitor_video1.jpg).
# 
# Each frame:
# 1. Detect features and match with reference frame.
# 2. Estimate the new homography H.
# 3. Warp the overlay image onto the screen region.
# 4. Use **smoothing** (e.g., average over last N frames) for stability.
# 
# You’ll implement a function that automates these steps.

# %%
from collections import deque #using the deque structure for the rolling window

# %%
# ==============================================================
# Task A2: Image on Video
# ==============================================================

def overlay_image_on_video(video_path, overlay_img, out_path, matcher, N=5):
    overlay = cv2.imread(overlay_img)
    overlay_h, overlay_w = overlay.shape[:2]
    overlay_points = np.float32([[0, 0], [overlay_w - 1, 0], [overlay_w - 1, overlay_h - 1], [0, overlay_h - 1]])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("cap.isOpened() failed")
        return
   
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    #taking 1st frame as reference
    ret, prev_frame = cap.read()
    if not ret:
        print("1st frame didnit open")
        return

    #found using photoshop
    pts_monitor_initial = np.float32([
        [227, 50],   
        [550, 55],
        [540, 245],  
        [227, 240],    
    ])

    
    
    # initial homography of 1st frame
    H_initial, _ = compute_homography(overlay_points, pts_monitor_initial)
    
    #warp 1st frame
    final = warp_and_composite(overlay, prev_frame, H_initial)
    final = np.clip(final, 0, 255).astype(np.uint8)
    out.write(final)
    
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    H_prev_list = deque(maxlen=N)
    H_prev_list.append(H_initial)
    
    total_frames = 1
    H_accumulated = np.eye(3)  # for tracking accumulated transformations

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        #detect features in both frames
        keypoints_prev, descriptors_prev = matcher.sift.detectAndCompute(prev_gray, None)
        keypoints_current, descriptors_current = matcher.sift.detectAndCompute(gray, None)

        if descriptors_prev is None or descriptors_current is None or len(keypoints_prev) < 4 or len(keypoints_current) < 4:
            #too few keypoints here
            #instead we use the last known homography
            if len(H_prev_list) > 0:
                final = warp_and_composite(overlay, frame, H_prev_list[-1])
                final = np.clip(final, 0, 255).astype(np.uint8)
                out.write(final)
            else:
                out.write(frame)
            total_frames += 1
            continue

        #matching features bw constecutive frames
        matches = matcher.bfmatcher.knnMatch(descriptors_prev, descriptors_current, k=2)

        # lowes test applied yahan
        nice = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    nice.append(m)

        if len(nice) < 4:
            #too few matches instead we use last known homography again
            if len(H_prev_list) > 0:
                final = warp_and_composite(overlay, frame, H_prev_list[-1])
                final = np.clip(final, 0, 255).astype(np.uint8)
                out.write(final)
            else:
                out.write(frame)
            total_frames += 1
            continue

        #extract matched poitns
        points_prev = []
        for m in nice:
            pt = keypoints_prev[m.queryIdx].pt
            points_prev.append(pt)
        points_prev = np.float32(points_prev)
        
        points_current = []
        for m in nice:
            pt = keypoints_current[m.trainIdx].pt
            points_current.append(pt)
        points_current = np.float32(points_current)

        
        #compute homogr from last to current frame
        H_frame_to_frame, mask = cv2.findHomography(points_prev, points_current, cv2.RANSAC, 5.0)

        if H_frame_to_frame is None:
            #no valud homography matrix, just use the last known homography again
            if len(H_prev_list) > 0:
                final = warp_and_composite(overlay, frame, H_prev_list[-1])
                final = np.clip(final, 0, 255).astype(np.uint8)
                out.write(final)
            else:
                out.write(frame)
            total_frames += 1
            continue
        
        #accumujlate transforations
        H_accumulated = H_frame_to_frame @ H_accumulated
        
        #compute final homography
        H_final = H_accumulated @ H_initial
        
        # Update rolling average
        H_prev_list.append(H_final)
        H_avg = np.mean(np.array(H_prev_list), axis=0)
        
        final = warp_and_composite(overlay, frame, H_avg)
        final = np.clip(final, 0, 255).astype(np.uint8)

        out.write(final)
        total_frames += 1
        
        if total_frames % 10 == 0:
            print(f"Frame {total_frames} processed with {np.sum(mask)} inliers")
        
        # Update previous frame
        prev_frame = frame
        prev_gray = gray

    cap.release()
    out.release()
    print(f"Output saved to {out_path}. Total frames: {total_frames}")

# %%
# ==============================================================
# Run Task A2 — Image on Video Overlay
# ==============================================================

matcher = SIFTMatcher()

overlay_image_on_video(
    video_path="PartA_dataset/monitor_video1.mp4",
    overlay_img="PartA_dataset/rick_and_morty.jpg",
    out_path="output_path_for_taskA2.mp4",
    matcher=matcher,
    N=5
)

# %% [markdown]
# ## Task A3 — Overlay Video on Video
# 
# ### Concept:
# Now, instead of a static overlay image, you’ll overlay another **video** (R&M_clip.mp4) onto the monitor region in the main video (monitor_video1.mp4).
# 
# Both videos move simultaneously — meaning each frame of the source video must be **warped** using the current homography.
# 
# The same feature matching and stabilization logic from Task A2 will apply here.

# %%
# ==============================================================
# Task A3: Video on Video
# ==============================================================

def overlay_video_on_video(target_path,src_path,out_path,matcher=matcher,N=5):
    
    #load source
    src_cap = cv2.VideoCapture(src_path)
    if not src_cap.isOpened():
        print("coudlnt open source vid")
        return

    src_fps = src_cap.get(cv2.CAP_PROP_FPS)
    src_total = int(src_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(src_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(src_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


    #background vid (monitor)
    tgt_cap = cv2.VideoCapture(target_path)
    if not tgt_cap.isOpened():
        print("couldnt open monitor vid.")
        return

    tgt_fps = tgt_cap.get(cv2.CAP_PROP_FPS)
    tgt_w = int(tgt_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    tgt_h = int(tgt_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    
    #video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, tgt_fps, (tgt_w, tgt_h))

    #reading 1st frame as reference
    ret, ref_frame = tgt_cap.read()
    if not ret:
        print("couldnt read 1st frame as reference.")
        return

    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    kp_ref, des_ref = matcher.sift.detectAndCompute(ref_gray, None)

    #reference corners (same as before)
    pts_monitor_ref = np.float32([
        [227, 50],   
        [550, 55],
        [540, 245],  
        [227, 240],    
    ])

    #src overlay corneres
    pts_src = np.float32([
        [0, 0],
        [src_w - 1, 0],
        [src_w - 1, src_h - 1],
        [0, src_h - 1]
    ])

    #compute homography from src vid to ref frame (monitor) 
    H_src_to_monitor, _ = compute_homography(pts_src, pts_monitor_ref)

    #rolling window
    H_history = deque(maxlen=N)
    frame_count = 0

    while True:
        ret_tgt, frame_t = tgt_cap.read()
        ret_src, frame_s = src_cap.read()


        #loop overlay video just in case
        if not ret_tgt:
            break
        
        if not ret_src:
            src_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_src, frame_s = src_cap.read()
            if not ret_src:
                print("couldnt loop rick adn morty vid")
                break

        gray_t = cv2.cvtColor(frame_t, cv2.COLOR_BGR2GRAY)
        kp_t, des_t = matcher.sift.detectAndCompute(gray_t, None)

        if des_t is None or len(kp_t) < 4:
            #insufficient keypoints (skip maaro)
            #using last known homography  instead
            if len(H_history) > 0:
                final_H_matrix = H_history[-1] @ H_src_to_monitor
                warped_src = cv2.warpPerspective(frame_s, final_H_matrix, (tgt_w, tgt_h))
                
                mask = feather_mask(warped_src, k=21)
                if len(mask.shape) == 2:
                    mask = cv2.merge([mask, mask, mask])
                
                blended = warped_src * mask + frame_t * (1 - mask)
                blended = np.clip(blended, 0, 255).astype(np.uint8)
                out.write(blended)
            else:
                out.write(frame_t)
            frame_count += 1
            continue

        matches = matcher.bfmatcher.knnMatch(des_ref, des_t, k=2)

        nice = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    nice.append(m)

        if len(nice) < 4:
            #not enough matches use previous homography agian
            if len(H_history) > 0:
                final_H_matrix = H_history[-1] @ H_src_to_monitor
                warped_src = cv2.warpPerspective(frame_s, final_H_matrix, (tgt_w, tgt_h))
                
                mask = feather_mask(warped_src, k=21)
                if len(mask.shape) == 2:
                    mask = cv2.merge([mask, mask, mask])
                
                blended = warped_src * mask + frame_t * (1 - mask)
                blended = np.clip(blended, 0, 255).astype(np.uint8)
                out.write(blended)
            else:
                out.write(frame_t)
            frame_count += 1
            continue

        #extract matched poitns
        reference_points = np.float32([kp_ref[m.queryIdx].pt for m in nice])
        t_points = np.float32([kp_t[m.trainIdx].pt for m in nice])

        #compute H from ref to current target ferame
        H_ref_to_t, _ = cv2.findHomography(reference_points, t_points, cv2.RANSAC, 5.0)

        if H_ref_to_t is None:
            #homography failed use last one again
            if len(H_history) > 0:
                final_H_matrix = H_history[-1] @ H_src_to_monitor
                warped_src = cv2.warpPerspective(frame_s, final_H_matrix, (tgt_w, tgt_h))
                
                mask = feather_mask(warped_src, k=21)
                if len(mask.shape) == 2:
                    mask = cv2.merge([mask, mask, mask])
                
                blended = warped_src * mask + frame_t * (1 - mask)
                blended = np.clip(blended, 0, 255).astype(np.uint8)
                out.write(blended)
            else:
                out.write(frame_t)
            frame_count += 1
            continue

        H_history.append(H_ref_to_t)
        H_avg = np.mean(np.array(H_history), axis=0)

        #chaining homographies (thora sa extra)
        final_H_matrix = H_avg @ H_src_to_monitor

        #wrp src frame w da chained homography
        warped_src = cv2.warpPerspective(frame_s, final_H_matrix, (tgt_w, tgt_h))


        #feather mask for blending
        mask = feather_mask(warped_src, k=21)
        if len(mask.shape) == 2:
            mask = cv2.merge([mask, mask, mask])

        #blend overlay onto trgt
        blended = warped_src * mask + frame_t * (1 - mask)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        out.write(blended)
        frame_count += 1
        
        if frame_count % 30 == 0:
            print(f"✅ Processed frame {frame_count}") #MAYBE USE TQDM BAR HERE




    #releases
    src_cap.release()
    tgt_cap.release()
    out.release()
    print(f"🎬 Done! Output saved to: {out_path}. Total frames: {frame_count}")

# %%
# ==============================================================
# Run Task A3 — Video on Video Overlay
# ==============================================================

matcher = SIFTMatcher()

overlay_video_on_video(target_path="PartA_dataset/monitor_video1.mp4",
    src_path="PartA_dataset/R&M_clip.mp4",out_path="output_path_for_taskA3.mp4",
    matcher=matcher,
    N=5
)

# %% [markdown]
# ## SuperGlue Matcher Setup (PyTorch + SuperPoint + SuperGlue)
# 
# Before using SuperGlue, make sure the pretrained network repository is cloned and properly loaded.
# 
# This section:
# - Clones the official **SuperGlue Pretrained Network** repository (if not already downloaded).
# - Adds it to the Python path.
# - Loads the **SuperPoint + SuperGlue** models with pretrained weights.
# - Automatically selects the best available device (MPS, CUDA, or CPU).
# 
# Run this cell once before using the `SuperGlueMatcher` class.

# %%
# ==============================================================
# SuperGlue Matcher (PyTorch + SuperPoint + SuperGlue)
# ==============================================================

import torch
import sys
import os

# Clone SuperGlue repo if not already present
if not os.path.exists("superglue_pretrained"):
    !git clone https://github.com/magicleap/SuperGluePretrainedNetwork.git superglue_pretrained

# Add cloned repo to path
sys.path.append("superglue_pretrained")

# Import necessary modules
from models.matching import Matching
from models.utils import frame2tensor

# Select best device available
#if torch.backends.mps.is_available():
 #   device = torch.device("mps")   # Apple Silicon GPU
#elif torch.cuda.is_available():
 #   device = torch.device("cuda")  # NVIDIA GPU
#else:
device = torch.device("cpu")   # CPU fallback

print(f"⚡ Using device: {device}")

# Load SuperGlue + SuperPoint models with pretrained weights
config = {
    'superpoint': {
        'nms_radius': 4,
        'keypoint_threshold': 0.005,
        'max_keypoints': 1024
    },
    'superglue': {
        'weights': 'outdoor',
        'sinkhorn_iterations': 20,
        'match_threshold': 0.2
    }
}

matching = Matching(config).eval().to(device)

# %% [markdown]
# ## Deep Learning Matcher — SuperPoint + SuperGlue
# 
# ### Concept:
# SIFT is classical and works well on textured scenes, but it struggles with:
# - Lighting variations
# - Motion blur
# - Low-contrast areas
# 
# **SuperPoint + SuperGlue** is a deep-learning-based feature extractor and matcher:
# - **SuperPoint** detects and describes keypoints via a CNN.
# - **SuperGlue** refines matches using a Graph Neural Network (GNN) that enforces spatial consistency.
# 
# You will integrate this matcher as a drop-in replacement for SIFT.

# %%
# ==============================================================
# SuperGlue Integration
# ==============================================================

class SuperGlueMatcher:
    def __init__(self, pretrained_model):
        # TODO: Initialize the pretrained SuperPoint + SuperGlue model
        self.model = pretrained_model
        self.device = next(pretrained_model.parameters()).device

    def find_matches(self, imgA, imgB):
        """
        Extract and match features between two images using the deep model.
        Returns: matched points (ptsA, ptsB)
        """
        # TODO: Implement matching using model inference


        #converting to grayscale to make it consistent
        if len(imgA.shape) == 3:
            imgA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
        if len(imgB.shape) == 3:
            imgB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

        # conversion to tensor
        #normalize [0,1] and add batch/channel dims
        imgA_tensor = torch.from_numpy(imgA.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(self.device)
        imgB_tensor = torch.from_numpy(imgB.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(self.device)

        #running inference
        with torch.no_grad():
            pred = self.model({'image0': imgA_tensor, 'image1': imgB_tensor})
            pred = {k: v[0].cpu().numpy() for k, v in pred.items()}

        #extract matches
        keypoints_0, keypoints_1 = pred['keypoints0'], pred['keypoints1']
        matches = pred['matches0']
        confidence = pred['matching_scores0']

        #filtering valid matches
        valid_match = matches > -1
        matched_keypoints_0 = keypoints_0[valid_match]
        matched_keypoints_1 = keypoints_1[matches[valid_match].astype(int)]

        if len(matched_keypoints_0) < 4:
            return None, None  # Not enough for homography

        ptsA = np.float32(matched_keypoints_0)
        ptsB = np.float32(matched_keypoints_1)
        
        return ptsA, ptsB

# %% [markdown]
# ## Using SuperGlue Instead of SIFT
# 
# Now that you’ve implemented the `SuperGlueMatcher`, you can directly replace the classical `SIFTMatcher` in the previous overlay tasks.
# 
# 
# You’ll run the same overlay pipelines — but this time using deep feature matching to compare performance and visual stability.

# %%
def overlay_image_on_video(video_path, overlay_img_path, out_path, matcher, N=5):

    overlay_img = cv2.imread(overlay_img_path)
    if overlay_img is None:
        print("couldnt load overlay img")
        return
        
    height_ov, width_ov = overlay_img.shape[:2]
    overlay_points = np.float32([[0, 0], [width_ov - 1, 0], [width_ov - 1, height_ov - 1], [0, height_ov - 1]])



    #opening vid
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("cant open vid SG error", video_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


    #output writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_main = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    #1st ref frame reading
    ret, ref_frame = cap.read()
    if not ret:
        print("cant read 1st frame")
        return

    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY) #consistnecy
    

    #reference for frame 1
    pts_monitor_ref = np.float32([
        [227, 50],   
        [550, 55],
        [540, 245],  
        [227, 240],    
    ])
    
    #compute homograph
    H_overlay_to_ref, _ = compute_homography(overlay_points, pts_monitor_ref)
    
    prev_H_list = deque(maxlen=N)
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

#SUPERGLUE HERE
        pts_ref, pts_frame = matcher.find_matches(ref_gray, gray)

        if pts_ref is None or pts_frame is None or len(pts_ref) < 4:
            #too few matches, use last known homography
            if len(prev_H_list) > 0:
                final_homography = prev_H_list[-1] @ H_overlay_to_ref
                final = warp_and_composite(overlay_img, frame, final_homography)
                final = np.clip(final, 0, 255).astype(np.uint8)
                out_main.write(final)
            else:
                out_main.write(frame)
            total_frames += 1
            continue

        #compute H using ransac
        H, _ = cv2.findHomography(pts_ref, pts_frame, cv2.RANSAC, 5.0)
        if H is None:
            #homography fail, use last known again
            if len(prev_H_list) > 0:
                final_homography = prev_H_list[-1] @ H_overlay_to_ref
                final = warp_and_composite(overlay_img, frame, final_homography)
                final = np.clip(final, 0, 255).astype(np.uint8)
                out_main.write(final)
            else:
                out_main.write(frame)
            total_frames += 1
            continue

        #rilling avg smoothing
        prev_H_list.append(H)
        H_avg = np.mean(np.array(prev_H_list), axis=0)

        #chained homographies
        final_homography = H_avg @ H_overlay_to_ref

        #warp and blend
        final = warp_and_composite(overlay_img, frame, final_homography)
        final = np.clip(final, 0, 255).astype(np.uint8)

        out_main.write(final)
        total_frames += 1
        
        if total_frames % 30 == 0:
            print(f"✅ Frame {total_frames} processed, {len(pts_ref)} matches found.") #TQDM BAR HERE PLS--------------------------

    cap.release()
    out_main.release()
    print("🎬 Output saved to:", out_path)

# %%
def overlay_video_on_video(target_path, src_path, out_path, matcher, N=5):


    src_cap = cv2.VideoCapture(src_path)
    if not src_cap.isOpened():
        print("couldnt open src vid (rick and morty)")
        return

    src_w = int(src_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(src_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    #bg vid loading
    tgt_cap = cv2.VideoCapture(target_path)
    if not tgt_cap.isOpened():
        print("couldnt open monitor vid")
        return

    tgt_fps = tgt_cap.get(cv2.CAP_PROP_FPS)
    tgt_w = int(tgt_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    tgt_h = int(tgt_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') #vid writer same as before
    out = cv2.VideoWriter(out_path, fourcc, tgt_fps, (tgt_w, tgt_h))

    #same thing
    ret, ref_frame = tgt_cap.read()
    if not ret:
        print("couldnt read 1st frame")
        return

    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)

    #monitor corners in ref frame
    pts_monitor_ref = np.float32([
        [227, 50],   
        [550, 55],
        [540, 245],  
        [227, 240],    
    ])

    #overlay corners
    pts_src = np.float32([
        [0, 0],
        [src_w - 1, 0],
        [src_w - 1, src_h - 1],
        [0, src_h - 1]
    ])

    #compute H
    H_src_to_monitor, _ = compute_homography(pts_src, pts_monitor_ref)

    #rolling window avg
    H_prev_list = deque(maxlen=N)
    total_frames = 0

    while True:
        ret_tgt, frame_t = tgt_cap.read()
        ret_src, frame_s = src_cap.read()

        if not ret_tgt:
            break
        
        #loop src
        if not ret_src:
            src_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_src, frame_s = src_cap.read()
            if not ret_src:
                print("couldnt loop r&m vid")
                break

        gray_t = cv2.cvtColor(frame_t, cv2.COLOR_BGR2GRAY)

        #superglue amtching
        pts_ref, pts_t = matcher.find_matches(ref_gray, gray_t)

        if pts_ref is None or pts_t is None or len(pts_ref) < 4:
            #too few matches use the last Homography
            if len(H_prev_list) > 0:
                final_homography = H_prev_list[-1] @ H_src_to_monitor
                warped_src = cv2.warpPerspective(frame_s, final_homography, (tgt_w, tgt_h))
                
                mask = feather_mask(warped_src, k=21)
                if len(mask.shape) == 2:
                    mask = cv2.merge([mask, mask, mask])
                
                blended = warped_src * mask + frame_t * (1 - mask)
                blended = np.clip(blended, 0, 255).astype(np.uint8)
                out.write(blended)
            else:
                out.write(frame_t)
            total_frames += 1
            continue

        
        H_ref_to_t, mask_inliers = cv2.findHomography(pts_ref, pts_t, cv2.RANSAC, 5.0)

        if H_ref_to_t is None:
            #homography fails, use previous H
            if len(H_prev_list) > 0:
                final_homography = H_prev_list[-1] @ H_src_to_monitor
                warped_src = cv2.warpPerspective(frame_s, final_homography, (tgt_w, tgt_h))
                
                mask = feather_mask(warped_src, k=21)
                if len(mask.shape) == 2:
                    mask = cv2.merge([mask, mask, mask])
                
                blended = warped_src * mask + frame_t * (1 - mask)
                blended = np.clip(blended, 0, 255).astype(np.uint8)
                out.write(blended)
            else:
                out.write(frame_t)
            total_frames += 1
            continue

        #smooth H
        H_prev_list.append(H_ref_to_t)
        H_avg = np.mean(np.array(H_prev_list), axis=0)

        #same as before chaining Homographies
        final_homography = H_avg @ H_src_to_monitor

        #warp and blend
        warped_src = cv2.warpPerspective(frame_s, final_homography, (tgt_w, tgt_h))
        
        mask = feather_mask(warped_src, k=21)
        if len(mask.shape) == 2:
            mask = cv2.merge([mask, mask, mask])
        
        blended = warped_src * mask + frame_t * (1 - mask)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        out.write(blended)
        total_frames += 1
        
        if total_frames % 30 == 0:
            print(f"✅ Processed frame {total_frames}")

    src_cap.release()
    tgt_cap.release()
    out.release()
    print(f"output saved to {out_path} with ttoal frames: {total_frames}")

# %%
# ==============================================================
# Task A2 (Revisited) — Image on Video using SuperGlue
# ==============================================================

# TODO: Replace SIFTMatcher() with your SuperGlueMatcher instance

#matcher = SuperGlueMatcher(pretrained_model=matching)

#overlay_image_on_video_superglue(  "PartA_dataset/monitor_video1.mp4","PartA_dataset/rick_and_morty.jpg","output_path_for_superglue_A2.mp4",matcher)

matcher_sg = SuperGlueMatcher(pretrained_model=matching)

overlay_image_on_video("PartA_dataset/monitor_video1.mp4","PartA_dataset/rick_and_morty.jpg","output_superglue_A2.mp4",
    matcher_sg,
    N=5
)

# %%
# ==============================================================
# Task A3 (Revisited) — Video on Video using SuperGlue
# ==============================================================

# TODO: Use the same SuperGlue matcher for the video-on-video overlay task

#matcher = SuperGlueMatcher(pretrained_model=None)

#overlay_video_on_video("PartA_dataset/monitor_video1.mp4","PartA_dataset/R&M_clip.mp4","output_path_for_superglue_A3.mp4",matcher)


matcher_sg = SuperGlueMatcher(pretrained_model=matching)

overlay_video_on_video_superglue(
    "PartA_dataset/monitor_video1.mp4",
    "PartA_dataset/R&M_clip.mp4",
    "output_superglue_A3.mp4",
    matcher_sg,
    N=5
)

# %% [markdown]
# ## Bonus Task — Image on Another Monitor Video
# 
# In this bonus task, you will overlay the **Rick and Morty image** (rick_and_morty.jpg) onto a **different monitor video** (monitor_video2.mp4)— one that may have perspective changes.
# 
# You may use **either SIFT** or **SuperGlue** for feature matching — whichever gives you better tracking and alignment.
# 
# **Goal:**  
# To dynamically project an image onto a moving or angled monitor in another video, ensuring stable alignment throughout the frames.
# 
# You can reuse your `overlay_image_on_video()` function from Task A2 and modify it as needed.

# %%
matcher_sg = SuperGlueMatcher(pretrained_model=matching)

overlay_image_on_video_superglue(
    "PartA_dataset/monitor_video2.mp4",
    "PartA_dataset/rick_and_morty.jpg",
    "bonus_task.mp4",
    matcher_sg,
    N=5
)

# %% [markdown]
# ### 🔍 Reflection
# 
# After completing both approaches, reflect on the following question:
# 
# **How did the results differ between SIFT and SuperGlue in terms of stability, accuracy, and overall quality of the overlay?**  
# 
# Include short observations, screenshots, or example frames to support your explanation.

# %% [markdown]
# 

# %% [markdown]
# Image on Video comparsion:
# Both methods for overlaying an image onto the corners of the video led to quite similar results, although SuperGlue is just slightly better. When we talk about stability and accuracy, we can see that the SuperGlue output performs a bit better as the image is able to hold onto the corners of the monitor without losing position as much as the SIFT output. We can also see that 
# 
# 
# 
# Video on Video comparison:
# It can be observed that our two results are quite similar, however, the SuperGlue result edges out the SIFT approach by a significant margin. In terms of stability, the SuperGlue output is significantly better compared to SIFT, which has a noticable jitter. As for accuracy, the SuperGlue output is able to hold the actual corners of the monitor significantly better. By this I mean that the corners don't shift too much whilst the camera moves and is able to hold the corners well. On the other hand, the jitter in the SIFT video indicates that there is clearly some limitation in the method.
# 
# 
# 
# Overall:
# All in all, the SuperGlue method does perform better in pretty much all scenarios. Perhaps adjusting the SIFT detection parameters slightly would result in better performance, but even then, the SuperGlue would probably still perform better.
# 
# 
# 
# The example below is one frame from the video on video overlay of the SIFT model where the jitter is quite noticable. Frames like this are quite common and show that SIFT struggled with detecting the corners well.

# %%
from IPython.display import Image, display

screenshot_path = "jitter.png"
display(Image(filename=screenshot_path))


