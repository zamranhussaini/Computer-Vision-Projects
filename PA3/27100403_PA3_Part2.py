# %% [markdown]
# # CS436 / EE5310 / EE513 — Fall 2025
# ## PA3 (Part 2) Task 1 — Multi-Camera Calibration & Ground-Truth Reprojection - (30)
# 
# ---
# 
# ### **Objective**
# In this part of PA3, you will work with the **EPFL Terrace multi-camera dataset** to explore real-world camera calibration and projection geometry.  
# You will:
# - Parse **Tsai calibration files** to extract intrinsic and extrinsic parameters  
# - Compute **vanishing points** and **horizon lines**  
# - Convert **ground-truth grid coordinates** to world coordinates  
# - **Reproject** world points into image space using \( P = K[R|t] \)  
# - Perform **decomposition**, **error analysis**, and **3D visualization** of camera models  
# 
# ---
# 
# ### **Instructions**
# - Submission name: `RollNumber_PA3_Part2.ipynb`  
#   *(Example: `26100277_PA3_Part2.ipynb`)*  
# - **All cells must be executed** before submission; missing outputs will reduce marks.  
# - Only the code written **within this notebook** will be graded — no external scripts.  
# - Follow **good coding practices**:
#   - Use clear variable names  
#   - Add logical comments  
#   - Keep plots neat and labeled  
# - Maintain **academic integrity** — plagiarism or code sharing will result in disciplinary action.
# 
# ---
# 

# %% [markdown]
# ## Step 1: Dataset & Resources
# 
# You will use the **EPFL Terrace Multi-Camera Dataset** available from the EPFL CVLab website:  
# 🔗 [https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/)
# 
# ### Files Required
# - **Calibration Files:** `terrace-tsai.zip`  
# - **Ground Truth File:** [`gt_terrace1.txt`](https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_terrace1.txt)  
# - **Raw Videos:** `terrace_cam{0..3}.avi`  
# 
# ---
# 
# ## Setup Instructions
# 
# Before starting:
# 1. Mount your **Google Drive** if you are using Google Colab.  
# 2. Create the following folder structure inside your Drive:
# 
# 

# %%
import os
import urllib.request

# Ensure base folder exists
RAW_DIR = f"{ROOT}/data/raw"
os.makedirs(RAW_DIR, exist_ok=True)

# URLs for the four camera feeds (Terrace Sequence 1)
files = {
    "terrace_cam0.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video3/www/terrace1-c0.avi",
    "terrace_cam1.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video3/www/terrace1-c1.avi",
    "terrace_cam2.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video3/www/terrace1-c2.avi",
    "terrace_cam3.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video3/www/terrace1-c3.avi"
}

# Download any missing files
for name, url in files.items():
    dest = f"{RAW_DIR}/{name}"
    if not os.path.exists(dest):
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"Saved to {dest}")
    else:
        print(f"Already exists: {dest}")

print("\nAll Terrace Seq1 videos stored in Google Drive.")


# %% [markdown]
# ## Step 2: Download Tsai Calibration Files
# 
# The Tsai calibration XMLs contain intrinsic (`K`), rotation (`R`), and translation (`t`) parameters for each of the 4 Terrace cameras.  
# These parameters define the geometric relationship between **3D world coordinates** and **2D image projections**.
# 
# We will now download and extract the official EPFL-provided calibration files:  
# 🔗 [terrace-tsai.zip](https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/terrace-tsai.zip)
# 

# %%
# ===============================
# STEP 1: Download Tsai Calibration ZIP
# ===============================

import os, urllib.request, zipfile

CALIB_DIR = f"{ROOT}/data/calib"
os.makedirs(CALIB_DIR, exist_ok=True)

tsai_zip_url = "https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/terrace-tsai.zip"
tsai_zip_path = f"{CALIB_DIR}/terrace-tsai.zip"

if not os.path.exists(tsai_zip_path):
    print("⬇️ Downloading Tsai calibration ZIP ...")
    urllib.request.urlretrieve(tsai_zip_url, tsai_zip_path)
    print(f"✅ Saved to: {tsai_zip_path}")
else:
    print(f"⚡ Already exists: {tsai_zip_path}")

# Extract XML files
with zipfile.ZipFile(tsai_zip_path, 'r') as z:
    print("📦 Extracting contents:")
    z.extractall(CALIB_DIR)
    for name in z.namelist():
        print("  •", name)

print(f"\n✅ Tsai calibration files extracted to: {CALIB_DIR}")


# %% [markdown]
# ## Step 3: Display Sample Frames
# Load and display a few sample frames from the video feeds to visually inspect alignment and calibration quality.
# 

# %%
import cv2
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

# %%
#same paths as before
RAW_DIR = "base/data/raw"  
CALIB_DIR = "base/data/calib"


fig, axes = plt.subplots(2, 2, figsize=(12, 10)) #plot
axes = axes.flatten()


#ref images used in step 4
references = []

for i in range(4):
    # video path in my thing
    video_path = os.path.join(RAW_DIR, f"terrace_cam{i}.avi")
    
    cap = cv2.VideoCapture(video_path) #video capture
    ret, frame = cap.read()
    
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #BGR to rgb beause opencv is bgr
        references.append(frame_rgb)

        axes[i].imshow(frame_rgb) #show
        axes[i].set_title(f"Camera {i} - Frame 0")
        axes[i].axis('off')
    else:
        print(f"couldnt read thiss one{video_path}")
        references.append(np.zeros((576, 720, 3), dtype=np.uint8)) #blank if fail
    
    cap.release()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 4: Compute Vanishing Points & Horizon Lines
# 
# Use the camera matrix **\( P \)** to find the **vanishing points** for the X, Y, and Z axes.  
# 
# The **horizon line** can be computed as:  
# \[
# L_{\infty} = P^{-T} [0, 0, 1, 0]^T
# \]
# 
# Plot the vanishing points and horizon lines for each camera to verify calibration consistency.
# 

# %%
import xml.etree.ElementTree as ET
import math

# %%
def euler_to_rot_matrix(rx, ry, rz):
    #euler angles to 3x3 rotation matrix (rz, ry, rx)
    rx = np.array([[1, 0, 0],
                   [0, math.cos(rx), -math.sin(rx)],
                   [0, math.sin(rx), math.cos(rx)]])
    
    ry = np.array([[math.cos(ry), 0, math.sin(ry)],
                   [0, 1, 0],
                   [-math.sin(ry), 0, math.cos(ry)]])
    
    rz = np.array([[math.cos(rz), -math.sin(rz), 0],
                   [math.sin(rz), math.cos(rz), 0],
                   [0, 0, 1]])

    rot_matrix = rz @ ry @ rx
    return rot_matrix

def parse_tsai(xml_path):
    #goes thru tsai xml files and returns K,R,t, P matrices
    tree = ET.parse(xml_path)
    root = tree.getroot()

    #parse geometry
    geo = root.find('Geometry')
    dx = float(geo.get('dx'))
    dy = float(geo.get('dy'))
    
    #intrinsic parsin
    intr = root.find('Intrinsic')
    focal = float(intr.get('focal'))
    cx = float(intr.get('cx'))
    cy = float(intr.get('cy'))
    
    #extrin parsing
    extr = root.find('Extrinsic')
    tx = float(extr.get('tx'))
    ty = float(extr.get('ty'))
    tz = float(extr.get('tz'))
    rx = float(extr.get('rx'))
    ry = float(extr.get('ry'))
    rz = float(extr.get('rz'))

    #make K matrix
    fx = focal / dx
    fy = focal / dy
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0,  0,  1]
    ])
    
    #make R|t matrix
    R = euler_to_rot_matrix(rx, ry, rz)
    t = np.array([[tx], [ty], [tz]])
    
    Rt = np.hstack((R, t))

    #final proj
    P = K @ Rt
    
    return K, R, t, P



#for later step -----------------
Ps = [] #proj matrix
Ks = [] #K matrix
Rs = [] #R matrix
ts = [] #t vector

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()


#directions @ inf using homogeneous coordinates so w=0
pts_infinity = {
    'X': np.array([1, 0, 0, 0]),
    'Y': np.array([0, 1, 0, 0]),
    'Z': np.array([0, 0, 1, 0]) 
}

colours = {'X': 'red', 'Y': 'green', 'Z': 'blue'}

for i in range(4):
    #parse
    xml_name = f"terrace-tsai-c{i}.xml"
    xml_path = os.path.join(CALIB_DIR, xml_name)
    
    #if file exists
    if not os.path.exists(xml_path):
        #check inside extracted folder
         xml_path = os.path.join(CALIB_DIR, "terrace-tsai", xml_name)

    K, R, t, P = parse_tsai(xml_path)
    
    #append to lists we made earlier (for later)
    Ps.append(P); Ks.append(K); Rs.append(R); ts.append(t)
    
    #visualize on ref img
    ax = axes[i]
    if i < len(references):
        ax.imshow(references[i])
    
    vps = {}
    
    #find vanishing pt
    for axis, coord in pts_infinity.items():
        vp_homo = P @ coord #project
        vp = vp_homo[:2] / vp_homo[2] #normalize
        vps[axis] = vp
    
        ax.plot(vp[0], vp[1], 'o', color=colours[axis], markersize=8, label=f"VP {axis}") #plot VP

    slope = (vps['Y'][1] - vps['X'][1]) / (vps['Y'][0] - vps['X'][0]) #draw horizon by joining vpx and vpy
    intercept = vps['X'][1] - slope * vps['X'][0]
    
    # Generate points for the line x=0 to x=720
    x_vals = np.array([0, 720])
    y_vals = slope * x_vals + intercept
    
    ax.plot(x_vals, y_vals, color='cyan', linestyle='--', linewidth=2, label='Horizon')

    ax.set_xlim([0, 720])
    ax.set_ylim([576, 0]) 
    ax.set_title(f"Camera {i}: vanishing points & horizon")
    ax.legend(loc='lower right')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 5: Load and Parse Ground-Truth File
# Parse `gt_terrace1.txt` to extract:
# - Number of frames
# - Number of people
# - Grid dimensions
# - Frame step size  
# Convert all valid grid positions to a DataFrame.
# 

# %%
# Download GT file
url = "https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_terrace1.txt"
GT_PATH = f"{ROOT}/data/groundtruth/gt_terrace1.txt"
urllib.request.urlretrieve(url, GT_PATH)
print("✅ Downloaded:", GT_PATH)

# Parse file
with open(GT_PATH, "r") as f:
    _ = f.readline()
    header = f.readline().strip().split()
    body = [line.strip().split() for line in f if line.strip()]

num_frames, num_people, grid_w, grid_h, step, f0, f1 = map(int, header)
print(f"Frames={num_frames}, People={num_people}, Grid={grid_w}x{grid_h}, Step={step}")

rows = []
frame_idx = f0
for line in body:
    if len(line) < num_people: continue
    for pid, pos in enumerate(line[:num_people]):
        rows.append({"frame": frame_idx, "id": pid, "pos": int(pos)})
    frame_idx += step

gt_raw = pd.DataFrame(rows)
print("✅ Parsed GT:", gt_raw.shape)


# %%
#I already downloaded im running the rest so I dont have to redownload
GT_PATH = f"base/data/groundtruth/gt_terrace1.txt"

# Parse file
with open(GT_PATH, "r") as f:
    _ = f.readline()
    header = f.readline().strip().split()
    body = [line.strip().split() for line in f if line.strip()]

num_frames, num_people, grid_w, grid_h, step, f0, f1 = map(int, header)
print(f"Frames={num_frames}, People={num_people}, Grid={grid_w}x{grid_h}, Step={step}")

rows = []
frame_idx = f0
for line in body:
    if len(line) < num_people: continue
    for pid, pos in enumerate(line[:num_people]):
        rows.append({"frame": frame_idx, "id": pid, "pos": int(pos)})
    frame_idx += step

gt_raw = pd.DataFrame(rows)
print("✅ Parsed GT:", gt_raw.shape)


# %% [markdown]
# ## Step 6: Grid → World Coordinate Conversion
# Convert valid grid cell indices to **top-view world coordinates (mm)** using the terrace parameters (You can get these from the EPFL website given above):
# - Grid: 30 × 44  
# - Origin: (-500, -1500)  
# - Dimensions: (7500 × 11000)
# 

# %%
grid_w = 30
grid_h = 44
real_w = 7500.0    
real_h = 11000.0   
x_origin = -500.0  
y_origin = -1500.0 

step_x = real_w / grid_w #physical size of one grid 
step_y = real_h / grid_h

def change_coords(pos):
    #convert grid to world coords)
    gx = pos % grid_w 
    gy = pos // grid_w

    #world coordinate coversion
    world_x = x_origin + gx * step_x + (step_x / 2.0)
    world_y = y_origin + gy * step_y + (step_y / 2.0)
    return world_x, world_y


gt_clean = gt_raw[gt_raw['pos'] >= 0].copy() #valid detections only 

gt_clean[['world_x', 'world_y']] = gt_clean['pos'].apply(lambda p: pd.Series(change_coords(p))) # make new columns using pd apply function

gt_clean[['frame', 'id', 'pos', 'world_x', 'world_y']].head()

# %% [markdown]
# ## Step 7: Ground-Truth Trajectory Visualization
# Select one person and plot their trajectory(given in ground truth) on the top-view.
# 

# %%
gt_world = gt_clean.copy()


pid = gt_world['id'].value_counts().idxmax() #pid with most valid frames
trajectory = gt_world[gt_world['id'] == pid].sort_values('frame').reset_index(drop=True) #find trajectory of this person
#^ sorted by frame so the line is in time order
plt.figure(figsize=(10, 8)) 

points = plt.scatter(trajectory['world_x'], trajectory['world_y'], c=trajectory['frame'], cmap='viridis', s=20, label=f'Person {pid}')

#connectedf witha line
plt.plot(trajectory['world_x'], trajectory['world_y'], color='black', linewidth=0.5, alpha=0.5)

#start and end
plt.scatter(trajectory['world_x'].iloc[0], trajectory['world_y'].iloc[0], c='cyan', s=100, marker='.', label='Start')
plt.scatter(trajectory['world_x'].iloc[-1], trajectory['world_y'].iloc[-1], c='red', s=100, marker='x', label='End')




plt.colorbar(points, label='Frame Index')
plt.title(f"top view trajectory for pid ={pid}")
plt.xlabel("X World (mm)")
plt.ylabel("Y World (mm)")
plt.legend()
plt.axis('equal')  # Ensure scale is 1:1
plt.grid(True, linestyle='--', alpha=0.6)

plt.show()

# %% [markdown]
# ## Step 8: Reprojection onto Image View
# Reproject ground-truth world coordinates onto one camera image.
# 

# %%
cam_index = 0 #camera 0 view
target = 0 #trajectory
Proj = Ps[cam_index]  #P from step 4

person_data = gt_clean[gt_clean['id'] == target].copy() #world points for this person
num_points = len(person_data)
    
#construct homogeneous world coordinates assuming z=0 ground plane
complete_world_points = np.vstack((person_data['world_x'].values,person_data['world_y'].values,np.zeros(num_points),np.ones(num_points)))

#project
homo_img = Proj @ complete_world_points

#normalize pixel coordinates
img_pts = homo_img[:2, :] / homo_img[2, :]


plt.figure(figsize=(10, 8))

#backround from step 3
if cam_index < len(references):
    plt.imshow(references[cam_index])

#reprojected path plot
plt.plot(img_pts[0, :], img_pts[1, :], 'o-', color='lime', markersize=4, linewidth=1.5, label='GT Reprojection')

plt.title(f"reprojection of person onto camera")
plt.legend()
plt.axis('off')
plt.show()

# %% [markdown]
# ## Step 9: Decomposition of Camera Matrix 
# Decompose the camera matrix into K , R and t:
# \[
# P = K [R | t]
# \]
# 

# %%
#making table
print(f"{'Cam':<5} {'Focal (fx, fy)':<20} {'Principal Pt (cx, cy)':<25} {'Translation (t)':<30}")

#print(f"{...}") 

decomposed = []

for i, P in enumerate(Ps):
    K_decomposed, rotation_decomposed, T_homo, _, _, _, _ = cv2.decomposeProjectionMatrix(P)
    
    K_decomposed = K_decomposed / K_decomposed[2, 2] #normalize K
    
    #convert to homogeneous camera center by div by w
    C_euclid = T_homo[:3] / T_homo[3]
    
    translation_decomposed = -rotation_decomposed @ C_euclid

    #store for later steps
    decomposed.append({'K': K_decomposed, 'R': rotation_decomposed, 't': translation_decomposed})
    
    #extract values for printing
    fx, fy = K_decomposed[0, 0], K_decomposed[1, 1]
    cx, cy = K_decomposed[0, 2], K_decomposed[1, 2]
    t_str = f"[{translation_decomposed[0][0]:.1f}, {translation_decomposed[1][0]:.1f}, {translation_decomposed[2][0]:.1f}]"
    
    print(f"{i:<5} {fx:.1f}, {fy:.1f}{'':<8} {cx:.1f}, {cy:.1f}{'':<13} {t_str}")

# %% [markdown]
# ## Step 10: Reprojection and Individual Error Analysis
# Compute and visualize the pixel-level reprojection error. Plot the original trajectory and the reprojected points and calculate reprojection error.
# Compare the individual features K, R, T etc. Do error analysis and briefly explain the results.
# 

# %%
#camera and person 0 for analysis
cam_index = 0
person_id = 0

#original parameters from step 4
P_orig = Ps[cam_index]
K_orig = Ks[cam_index]
t_orig = ts[cam_index]

#decompose
K_decomposed, rotation_decomposed, C_homo, _, _, _, _ = cv2.decomposeProjectionMatrix(P_orig)
K_decomposed = K_decomposed / K_decomposed[2, 2]  #normalize K
C_euclid = C_homo[:3] / C_homo[3] #camera center
translation_decomposed = -rotation_decomposed @ C_euclid #t = -RC

#reconstruct from decomposed parts P = KRt
Rtranslation_decomposed = np.hstack((rotation_decomposed, translation_decomposed))
P_dec = K_decomposed @ Rtranslation_decomposed

#reprojection error
person_data = gt_clean[gt_clean['id'] == person_id].copy()
num_pts = len(person_data)

#homo world coords
X_world = np.vstack((person_data['world_x'].values,person_data['world_y'].values,np.zeros(num_pts),np.ones(num_pts)))


x_orig_h = P_orig @ X_world #project using both
x_dec_h  = P_dec @ X_world


uv_orig = x_orig_h[:2] / x_orig_h[2] #normlaize
uv_dec  = x_dec_h[:2] / x_dec_h[2]

euc_errors = np.linalg.norm(uv_orig - uv_dec, axis=0) #find error (euc distance) per points
mean_error = np.mean(euc_errors)

#comparing
print(f"{'Feature':<20} {'OG XML':<20} {'Decomposed':<20} {'Abs Diff':<20}")
print("-" * 80)

print(f"{'fx':<20} {K_orig[0,0]:<20.4f} {K_decomposed[0,0]:<20.4f} {abs(K_orig[0,0]-K_decomposed[0,0]):.4e}") #compare focal lengths (fx, fy)
print(f"{'fy':<20} {K_orig[1,1]:<20.4f} {K_decomposed[1,1]:<20.4f} {abs(K_orig[1,1]-K_decomposed[1,1]):.4e}")

print(f"{'cx':<20} {K_orig[0,2]:<20.4f} {K_decomposed[0,2]:<20.4f} {abs(K_orig[0,2]-K_decomposed[0,2]):.4e}") #compare principal points(cx, cy)
print(f"{'cy':<20} {K_orig[1,2]:<20.4f} {K_decomposed[1,2]:<20.4f} {abs(K_orig[1,2]-K_decomposed[1,2]):.4e}")


print(f"{'tx':<20} {t_orig[0,0]:<20.4f} {translation_decomposed[0,0]:<20.4f} {abs(t_orig[0,0]-translation_decomposed[0,0]):.4e}") # compare translations (tx, ty, tz)
print(f"{'ty':<20} {t_orig[1,0]:<20.4f} {translation_decomposed[1,0]:<20.4f} {abs(t_orig[1,0]-translation_decomposed[1,0]):.4e}")
print(f"{'tz':<20} {t_orig[2,0]:<20.4f} {translation_decomposed[2,0]:<20.4f} {abs(t_orig[2,0]-translation_decomposed[2,0]):.4e}")

#view trajectories
plt.figure(figsize=(10, 8))
if cam_index < len(references):
    plt.imshow(references[cam_index])


plt.plot(uv_orig[0], uv_orig[1], 'g-', linewidth=3, label='Original P (XML)') #orignal is green
plt.plot(uv_dec[0], uv_dec[1], 'r--', linewidth=2, label='Decomposed P')#original is red

plt.title(f"trajectory with mean error {mean_error:.2e} px")
plt.legend()
plt.axis('off')
plt.show()

# %% [markdown]
# The absolute difference in focal lengths is approximately 1.14e-13, practically 0 for our sake. This indicates that our scale factor terms (alpha_x and alpha_y) were recovered near perfectly. A similar assessment can be made for the principal point and the translation, which only have errors in the magnitude of e-14 (basically 0) and 1.7e-12 (in ty) respectively. The mean reprojection error is 1.82166e-13 pixels, which is practically zero and once again highlights that we were able to reconstruct the matrix P from step 4 with almost perfect accuracy. The small difference can perhaps be attributed to 

# %% [markdown]
# ## Camera Model Visualization (Before vs After)
# Compare Tsai and decomposed cameras in 3D figure and briefly explain results.
# 

# %%
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')
ax.set_title("Camera Models — Tsai vs Decomposed")
ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
scale = 500

for i, (R_tsai, t_tsai, P) in enumerate(zip(Rs, ts, Ps)):
    C_tsai = (-R_tsai.T @ t_tsai).flatten()
    K_d, R_d, t_h, *_ = cv2.decomposeProjectionMatrix(P)
    K_d /= K_d[2, 2]; t_d = (t_h / t_h[3])[:3]
    C_dec = (-R_d.T @ t_d).flatten()

    ax.scatter(*C_tsai, color='k', s=40, label='Tsai' if i==0 else "")
    ax.scatter(*C_dec, color='orange', s=40, label='Decomposed' if i==0 else "")
    ax.text(*C_tsai, f"Cam{i}")

ax.legend()
ax.view_init(25, 65)
plt.show()


# %% [markdown]
# ## Task 02: Height Estimation using Known Height (20 Marks)
# 
# **Objective:**  
# Estimate the height of an unknown object in an image using a reference object of known height, following *Algorithm 8.1*.
# 
# ---
# 
# ### Instructions:
# - Select an image containing **two upright objects**, one with a **known real-world height** (e.g., a chair, desk, or door).  
# - Using the provided known height as your reference, **apply Algorithm 8.1** to compute the height of the second object.  
# - Show all steps clearly — label points on the image, show all intermediate calculations, and state any assumptions.  
# - You may assume the objects are **on the same ground plane** and **ignore perspective distortion**.
# 
# ---
# 
# ### Expected Deliverables:
# 1. Input image (with key points marked).  
# 2. Computed scale factor based on the reference object.  
# 3. Estimated height of the second object (in same units).  
# 4. Brief explanation of steps and assumptions.
# 

# %%
# STEP 1 — Define known height (in millimeters)
known_height_mm = 3500  # basketball hoop is 3.5m or 3500mm

# STEP 2 — Define pixel coordinates (x, y)
# Coordinates of top and bottom points of both objects in the image

# Reference object (known height)
ref_top = np.array([75, 22])
ref_base = np.array([75, 347])

# Unknown object (person)
obj_top = np.array([150, 185])
obj_base = np.array([150, 345])

# STEP 3 — Load and display the image
image_path = "base/data/height.jpg"   # replace with your image path
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("Image not found. Check the file path.")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# STEP 4 — Compute pixel heights of both objects
ref_height_px = np.linalg.norm(ref_base - ref_top)
obj_height_px = np.linalg.norm(obj_base - obj_top)

# STEP 5 — Estimate the unknown object’s height
# (Use Algorithm 8.1)
# Write your formula below to compute the estimated height in meters
scale_factor = known_height_mm / ref_height_px
estimated_height_mm = scale_factor * obj_height_px
estimated_height_m = estimated_height_mm / 1000

# STEP 6 — Display results and visualization
print(f"Reference object pixel height: {ref_height_px:.2f}px")
print(f"Unknown object pixel height: {obj_height_px:.2f}px")
print(f"Scale factor: {scale_factor:.4f} mm per pixel")
print("Estimated Height of Unknown Object (in meters):", estimated_height_m)

plt.figure(figsize=(8, 6))
plt.imshow(img_rgb)

for pt, color in [
    (ref_top, 'g'), (ref_base, 'g'),
    (obj_top, 'r'), (obj_base, 'r')
]:
    plt.plot(pt[0], pt[1], 'o', color=color, markersize=6)

plt.title("Points Marked for Height Estimation")
plt.axis('off')
plt.show()


# %% [markdown]
# Steps: Using the given image, we first find the coordinates of the basketball hoop's top and bottom and the person's head and feet. We then compute pixel heights simply by finding between top and bottom y coordinates. We compute the real world scale using the formula S = Href/href where capital H refers to the real world height and lowercase h refers to the pixel height of the known height object (in this case the hoop). It is a simple matter of applying ratios to find the height of the object S = H_obj/h_obj, where we are trying to find H_obj (real world height of person in this case).
# 
# 
# 
# 
# Assumptions:
# 1)Both objects lie on same ground plane.
# 2)Objects are vertical.
# 3)Perspective distortion ignored.
# 4)Camera roughly level.
# 
# The assumptions here (particularly ignoring perspective distortion and assuming objects are on the same ground plane) allow us to collapse algorithm 8.1 into a simple proportionality
# H_ref/h_ref = H_obj/h_obj
# 
# btw image is proportional, I got it on google but I checked, the character in the image is 5'8 or 172cm.


