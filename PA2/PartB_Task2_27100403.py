# %% [markdown]
# # **Part B Task 2: Carpark Top-View Projection**
# 
# ---
# 
# ## **Objective**
# 
# In this assignment, you will process a drone-shot video "drone_route.mp4" of a route in LUMS carpark to generate a **stitched top-view image** of the entire route. The task involves:
# 
# * Segmenting road regions.
# * Computing homographies.
# * Warping frames.
# * Stitching warped results into a unified top-view.
# 
# ---
# 
# ## **Instructions**
# 
# * You are provided with:
# 
#   * A **drone-shot video** of the carpark.
#   * A **reference top-view image** (Google Earth / satellite image of the same carpark).
# * Follow the pipeline step by step.
# * Use **SuperGlue** for feature matching between consecutive frames.
# * Final output must be a **stitched top-view image** aligned with the reference top-view.
# 
# ---

# %% [markdown]
# ## 1. Frame Extraction  
# Extract all frames from the input drone-shot video of the carpark. Save them into a directory for easy access in later steps.  
# 

# %%
# If you are using Google Colab, uncomment the following lines to mount your Google Drive
# from google.colab import drive
# drive.mount('/content/drive')

# %%
# Import necessary libraries
import cv2
import os
import numpy as np
from pathlib import Path

# Path to video in Google Drive
video_path = "PartB_dataset/drone_route.mp4"   
output_dir = "task2outputs/frames"

# making output dir
os.makedirs(output_dir, exist_ok=True)



# Open video
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("couldnt open file")
else:
    total_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # save frames
        frame_path = os.path.join(output_dir, f"frame_{total_frames:04d}.jpg")
        cv2.imwrite(frame_path, frame)
        total_frames += 1
    
    cap.release()
    print(f"Extracted {total_frames} frames and saved to '{output_dir}'")

# %% [markdown]
# ## 2. Segmentation  
# Apply a segmentation model (YOLO etc.) to isolate the **road regions between parked cars**.
#  You can go to Roboflow and choose any suitable model that gives required results. You can use this model or find an alternative model (whichever gives better results)
# 
# https://universe.roboflow.com/myproject-v9cff/road-segmentation-without-line/model/3
# 
# 
#  Store segmented frames for the next steps.  
# 

# %%
# 🧩 Install dependencies + Imports
#!pip install roboflow --quiet
#!pip install opencv-python --quiet

from roboflow import Roboflow

# 🔑 Initialize Roboflow model 
rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY"))
project = rf.workspace().project("road-segmentation-without-line")
model = project.version(3).model

# 📂 Paths
frames_folder = "task2outputs/frames"
output_folder = "task2outputs/segmentations"

#again making output folder jsut in case
os.makedirs(output_folder, exist_ok=True)



#getting all frame files
frames = []
for f in os.listdir(frames_folder):
    if f.endswith(('.jpg', '.png')):
        frames.append(f)
frames = sorted(frames)


print(f"processing {len(frames)} frames")



# Run inference on all frames
for i, frame_file in enumerate(frames):
    frame_path = os.path.join(frames_folder, frame_file)
    
    robo_predict = model.predict(frame_path, confidence=40) #running prediction
    
    output_path = os.path.join(output_folder, frame_file) #saving the sefmentations
    robo_predict.save(output_path)
    
    if (i + 1) % 10 == 0:
        print(f"  processed {i + 1}/{len(frameframes_files)} frames") #tracking the processed frames

print(" Segmentation completed. All frames saved to:", output_folder)




# %% [markdown]
# ### 3. Computing Homography
# 
# Using the **homography from the first frame** of the video, compute the **top-view images** for all segmented frames.  
# You may use OpenCV’s built-in functions to find and apply the homography in this part.
# 
# ---
# 
# #### 📋 Procedure
# 
# To project the *n-th* frame to the top view, follow these steps:
# 
# 1. **Manually mark** the corresponding points between the **first frame** and the **top-view reference image**.  
# 2. **Compute the homography to project the first frame of the video onto the top-view**.
# **  
# $$
# H_{1 \to \text{top}}
# $$  
# 
# 3. **For each consecutive frame, automatically find the corresponding points between the**  
# \( i^th \) **and** \((i-1)^th\) **frames using SuperGlue, and compute the homography:**  
# 
# $$
# H_{i \to (i-1)}
# $$
# 
# 
# 4. Finally, compute the **composite projection matrix** as:
# 
# $$
# H_{n \to \text{top}} = H_{1 \to \text{top}} \cdot H_{2 \to 1} \cdot H_{3 \to 2} \cdots H_{n \to n-1}
# $$
# 

# %% [markdown]
# ### 3.1 Initial Homography
# Select the **first frame** and the reference top-view image.  
# - Manually define corresponding points.  
# - Compute the initial homography.  
# 

# %%
# 🔧 Paths
frames_folder = "task2outputs/segmentations"
top_view_path = "PartB_dataset/route_pic_task2.jpg"
output_folder = "task2outputs/homography"
os.makedirs(output_folder, exist_ok=True)

# 📸 Load one reference frame and top-view image
frame_files = []
for f in os.listdir(frames_folder):
    if f.endswith(('.jpg', '.png')):
        frame_files.append(f)
frame_files = sorted(frame_files)



# Use first frame 
sample_frame_path = os.path.join(frames_folder, frame_files[0])
sample_frame = cv2.imread(sample_frame_path)
top_view = cv2.imread(top_view_path)

print("✅ Loaded reference frame and top view")

# 📍 Define corresponding points (manually)
# TODO: Replace with actual point coordinates
src_points = np.array([
    [758,1068],  # Bottom Left
    [1248,1064],  # Bottom Right
    [1113,271],  # Top Right
    [794,289]   # Top Left
    
], dtype=np.float32)

dst_points = np.array([
    [31,586],  # Bottom Left black car
    [98,588],  # Bottom Right
    [92,466],  # Top Right the beginning of the line on the right of the black car on the top
    [41,466]   # Top Left black car on top
], dtype=np.float32)

# 🧮 Compute homography

Homo, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0 ) ##added the 5.0 parameter here
print("inital homography found.... works fine")


# 🌍 Apply to  frames
h, w = top_view.shape[:2]

print("homography done... now applying homography")

# Apply homography transformation
for i, frame_file in enumerate(frame_files):
    frame_path = os.path.join(frames_folder, frame_file) #load frame one by one
    frame = cv2.imread(frame_path)
    
    warped_frame = cv2.warpPerspective(frame, Homo, (w, h)) #apply H
    
    output_path = os.path.join(output_folder, frame_file) #save
    cv2.imwrite(output_path, warped_frame)
    
    if (i + 1) % 10 == 0:
        print(f"  processed {i + 1}/{len(frame_files)} frames") #just for tracking

print(f" warping done, saved to {output_folder}")


# save results
np.save(os.path.join(output_folder, "HomographyPt3.npy"), H)

# %% [markdown]
# ## 4. Frame-to-Frame Correspondences  
# For each consecutive frame pair, use **SuperGlue** to compute correspondences and estimate the homography \( H_{i+1 \to i} \).  
# 
# Use the SuperGlue from Part A or use the boilerplate code below to clone the repo. 
# 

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
# Run this cell.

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
if torch.backends.mps.is_available():
    device = torch.device("mps")   # Apple Silicon GPU
elif torch.cuda.is_available():
    device = torch.device("cuda")  # NVIDIA GPU
else:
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

# %%
input_folder = "task2outputs/segmentations"   
output_folder = "task2outputs/superglue_results"   
os.makedirs(output_folder, exist_ok=True)



# initial homography from pt 3
homographypt3 = np.load("task2outputs/homography/HomographyPt3.npy")  

#load segmented
seg_frames = sorted([f for f in os.listdir(input_folder)
                      if f.endswith((".png", ".jpg"))])

print(f"found {len(seg_frames)} frames part 4")

#load first segmented frame 
prev_frame_path = os.path.join(input_folder, seg_frames[0])
prev_frame = cv2.imread(prev_frame_path, cv2.IMREAD_GRAYSCALE)

#initialize composite homography with homographypt3
composite_homography = homographypt3.copy()

#store all homographies
homographies_list = [composite_homography.copy()]

print("starting superglue matching:")

# interate through consecutive frames 
for i in range(1, len(seg_frames)):
    curr_frame_path = os.path.join(input_folder, seg_frames[i])
    curr_frame = cv2.imread(curr_frame_path, cv2.IMREAD_GRAYSCALE)
    
    #convert frames to tensors for superglue
    prev_tensor = frame2tensor(prev_frame, device)
    curr_tensor = frame2tensor(curr_frame, device)
    
    # Match using SuperGlue
    with torch.no_grad():
        pred = matching({'image0': prev_tensor, 'image1': curr_tensor})
    
    #extract matched keypoints
    keypoints0 = pred['keypoints0'][0].cpu().numpy()
    keypoints1 = pred['keypoints1'][0].cpu().numpy()
    matches = pred['matches0'][0].cpu().numpy()
    
    #filter out the valid matches
    valid = matches > -1
    match_keypoints0 = keypoints0[valid]
    match_keypoints1 = keypoints1[matches[valid]]
    
    if len(match_keypoints0) >= 4:
        # comptue homography from current to previous frame: H_{i -> (i-1)}
        H_curr_to_prev, mask = cv2.findHomography(match_keypoints1, match_keypoints0, cv2.RANSAC, 5.0)
        
        if H_curr_to_prev is not None:
            # update composite homography: composite_homography = H_{1->top} @ H_{2->1} @ ... @ H_{i->(i-1)}
            composite_homography = composite_homography @ H_curr_to_prev
            homographies_list.append(composite_homography.copy())
            
            print(f"done frame {i}/{len(seg_frames)-1}: {len(match_keypoints0)} matches and homography also computed succesfully")
        else:
            print(f" couldnt compute homography for frame {i}, using previous one")
            homographies_list.append(composite_homography.copy())
    else:
        print(f"insufficient matches for frame {i}: ({len(mkpts0)}) instead im using prev")
        homographies_list.append(composite_homography.copy())
    
    #update previous frame for next iteration
    prev_frame = curr_frame

#save all homographies
np.save(os.path.join(output_folder, "homographies_list.npy"), np.array(homographies_list))

print(f"done and saved to", output_folder)

# %% [markdown]
# ## 5. Warping to Top-View  
# Warp each segmented frame into the top-view coordinate system using its composite homography.  
# 

# %%
def warp_frame(frame, H, reference_shape):
    return cv2.warpPerspective(frame, H, (reference_shape[1], reference_shape[0]))

warped_frames = []
#for i in range(frame_idx):
    # warped = warp_frame(segmented_frames[i], composite_H[i], top_view.shape)
    # warped_frames.append(warped)
#    pass




#load composite from prev part
composite_H = np.load("task2outputs/superglue_results/homographies_list.npy") 

#seg frames loading again
segmented_frames_folder = "task2outputs/segmentations"  
output_folder = "task2outputs/warped_frames_pt5"  
os.makedirs(output_folder, exist_ok=True)

top_view = cv2.imread("PartB_dataset/route_pic_task2.jpg") 

#get frames
seg_frames = sorted([f for f in os.listdir(segmented_frames_folder) if f.endswith(('.jpg', '.png'))]) 

warped_frames = []
print(f"starting warp loop for {len(seg_frames)} segframes. converting it to top-view")

for i in range(len(seg_frames)):
    
    seg_frame_path = os.path.join(segmented_frames_folder, seg_frames[i]) #load frame (segmented)
    frame = cv2.imread(seg_frame_path)
    
    warped_frame = warp_frame(frame, composite_H[i], top_view.shape) #warp using composite homography
    warped_frames.append(warped_frame)
    
    output_path = os.path.join(output_folder, seg_frames[i]) #save wraped frame
    cv2.imwrite(output_path, warped)
    
    if (i + 1) % 10 == 0:
        print(f"  so far: warped {i + 1}/{len(seg_frames)} frames") #TQDM

print(f" frames warped ... saved to {output_folder}")

# %% [markdown]
# ## 6. Stitching  
# Stitch warped frames along the drone’s flight path to form the complete stitched top-view image of the entire route followed by the drone in the video.  
# - Save the stitched result.  
# - Overlay it on the reference top-view image for comparison.  
# 

# %%
#attmept 2
# Paths
TOP_VIEW_IMAGES_FOLDER = "task2outputs/warped_frames_pt5"  # e.g., "/content/warped_frames" from Cell 5
STITCHED_IMAGE_OUTPUT_PATH = "task2outputs/stitched/final_stitched_img.jpg"  # e.g., "/content/final_topview_stitched.jpg"

# Load all top-view frames
frame_files = sorted([f for f in os.listdir(TOP_VIEW_IMAGES_FOLDER) if f.endswith(('.jpg', '.png'))])

print("loop starting")

warped_images = []
for frame_file in frame_files:
    frame_path = os.path.join(TOP_VIEW_IMAGES_FOLDER, frame_file)
    img = cv2.imread(frame_path)
    if img is not None:
        warped_images.append(img)

if not warped_images:
    print("no sahih frame found for stitching.")
else:
    print(f"loaded {len(warped_images)} frames")
    
    #empty thing where we can place our final result 
    h, w = warped_images[0].shape[:2]
    stitched = np.zeros((h, w, 3), dtype=np.uint8)
    
    print("stitching frames.")
    
    #blend by taking avg of overlapped area
    for i, img in enumerate(warped_images):
        #convert to gray
        grayscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        #mask for regions which arent black
        mask = grayscale > 10
        
        #j copy 1st frame
        if i == 0:
            stitched_1st = img.copy()
        else:
            #find overlapping regions
            grayscale_stitched = cv2.cvtColor(stitched_1st, cv2.COLOR_BGR2GRAY)
            mask_stitched = grayscale_stitched > 10
            overlap = mask & mask_stitched
            
            #blend overlapped region
            if np.any(overlap):
                stitched_1st[overlap] = (stitched_1st[overlap].astype(float) + img[overlap].astype(float)) / 2
                stitched_1st[overlap] = stitched_1st[overlap].astype(np.uint8)
            
            #copt non-overlapping regions in the current image
            only_new = mask & ~mask_stitched
            stitched_1st[only_new] = img[only_new]
        
        if (i + 1) % 10 == 0:
            print(f"  Stitched {i + 1}/{len(warped_images)} frames")
    
    cv2.imwrite(STITCHED_IMAGE_OUTPUT_PATH, stitched)    # save
    print(f"stitch saved here {STITCHED_IMAGE_OUTPUT_PATH}")

# %% [markdown]
# ## 7. Google Earth Overlay  
# 
# * Now using your stitched top-view image, open **Google Earth Pro** and use its **Image Overlay** feature to align your stitched output with the real satellite view of the carpark.  
# 
# * Adjust the **size, orientation, and transparency** of the overlay until it closely matches the actual satellite map. This helps visualize how accurately your top-view reconstruction corresponds to the real-world geometry.  
# 
# * The **coordinates** for the start of route are: **31°28'09"N 74°24'50"E**.  
#    The **location** corresponds to the carpark area in **LUMS, DHA, Lahore**.  
# 
# * Once aligned, take a **screenshot** of your overlayed view in Google Earth Pro and display it inside this notebook.  
# * Finally, add a short **comment** on how well your stitched image aligns with the actual satellite imagery.  
# 

# %%
!pip install PyQt6
# to fix this issue FigureCanvasAgg is non-interactive, and thus cannot be shown

# %%
from IPython.display import Image, display

screenshot_path = "task2outputs/google_earth/GE_screenshot.png"
display(Image(filename=screenshot_path))

# %% [markdown]
# Overall, while it is a decent attempt to stitch together a view of the parking lot, a few issues have arisen that can be seen in the image above. For one, the stitched image itself has a slight out of plane rotation that couldnt quite be imitated in google earth and hence the overlay is slightly off. This can be seen as cars at the end are much more squished together as compared to cars at the start, and as such, our overlay becomes inaccurate towards the end of the parking lot. At the start however, the stitched image worked quite well to mimic the satellite top down view. The parking space lines are clear examples of this, as the spacing (at the start) was quite accurate, but as we go further along they get more and more squished together due to the out of plane rotation. An orthographic transformation would perhaps work better in this case.


