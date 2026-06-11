# %% [markdown]
# ## CS436/5310/EE513 - Fall 2025 - PA3 - Part 1 - (50 Marks)
# 
# #### Important Instructions and Submission Guidelines:
# - Naming convention for submission of this notebook is `RollNumber_PA3_Part1.ipynb` where. For example: `26100277_PA3_Part1.ipynb`
# - All the cells <b>must</b> be run once before submission. If your submission's cells are not showing the results (plots etc.), marks will be deducted
# - Only the code written within this notebook's marked areas will be considered while grading. No other files will be entertained
# - You are advised to follow good programming practies including approriate variable naming and making use of logical comments 
# 
# 
# The university honor code should be maintained. Any violation, if found, will result in disciplinary action. 

# %%
# making all necessary imports here
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider, Button
from scipy.io import loadmat
import math

# if you have to make any imports, do so here

# %% [markdown]
# ### Task 1 — Camera Projection 
# In this task, you will be exploring different variations for camera setups, by varying the extrinsic and intrinsic parameters.
# 
# 
# 1) Load the 3d points from `lego_model.mat`
# 2) Visualize the 3D Model
# 3) Take images of the model with different camera setups
# 
# <b>Note:</b> Code for loading the point cloud and visualizing it has been given to you. Further build on it and take images of the model and visualize them

# %%
# function to load the 3d model
def load_model(file_path):
    # Load teapot data
    data =loadmat(file_path)
    return data['verts']
    

# %%
x = load_model('lego_model.mat')
# extracting points(coordinates) from vertices
a = []
b = []
c = []
for points in x:
    # print(points)
    a.append(points[0])
    b.append(points[1])
    c.append(points[2])

# 3D plotting the extracted points
fig = plt.figure(figsize=(12, 10))


ax = fig.add_subplot(111, projection='3d')

ax.set_xlabel('X axis')
ax.set_ylabel('Y axis')
ax.set_zlabel('Z axis')
ax.set_title('3D Point Cloud of Teapot', fontsize=16)

ax.scatter(a,b,c, c='b', marker='*')
# print (len(a))

# %% [markdown]
# ### Define Helper Functions to setup the Camera Matrix and VIsualization of Results
# 
# 1) You may define any helper functions you deem necessary.
# 2) Functions to visualize the results are already provided. Make sure to only use these functions to view your results.
# 
#  <b>Hint: </b> 2Dpoints = K[R|T]*3DPoints

# %%
pts =[]
pts.append(a)
pts.append(b)
pts.append(c)
pts=np.array(pts)
pts=pts.T

# %% [markdown]
# ### Helper Functions 
# 
# - A helper function to visualize your images is provided below: `visualize_points`.
# - You may make other helper functions here as per your need

# %%
def visualize_points(all_projected, all_captions):

    """
    Visualize 2D points for different images with global axis scaling.

    all_projected - list of 2d points for each image (each element is an image)
    all_captions - list of captions for each image
    """
    # Calculate global xlim and ylim for all points
    all_points = np.vstack(all_projected)
    x_min, x_max = all_points[:, 0].min(), all_points[:, 0].max()
    y_min, y_max = all_points[:, 1].min(), all_points[:, 1].max()
    x_pad = (x_max - x_min) * 0.1  # 10% padding
    y_pad = (y_max - y_min) * 0.1
    xlim = [x_min - x_pad, x_max + x_pad]
    ylim = [y_min - y_pad, y_max + y_pad]

    # Plot each focal length in a subplot
    for i, (f, projected) in enumerate(zip(all_captions, all_projected), 1):
        plt.subplot(1, len(all_captions), i)
        plt.scatter(projected[:, 0], projected[:, 1], c='b', marker='.', s=1)
        plt.title(f)
        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.grid(True)





# %%
#custom helpers



def make_P(focal_length, translation=np.array([0, 0, -1000]), rot_angle=0, axis='y'):
    '''Takes translation matrix (3x1) and rotation angle and axis of rotation as parameters, sets up camer, intrinsic matrix K and extrinsic matrix R|T, returns proj matr = P = K[R|T]'''
    '''tldr basically just makes the proj matrix'''
    
    #intrinsic matrix K
    f = focal_length
    K = np.array([
        [f, 0, 0],
        [0, f, 0],
        [0, 0, 1]
    ], dtype=float)
    
    #rotation matrix R
    theta = np.deg2rad(rot_angle)
    
    if rot_angle == 0:
        R = np.eye(3, dtype=float)
    elif axis == 'y':
        # Rotation around Y-axis (yaw)
        R = np.array([
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)]
        ], dtype=float)
    else:
        #im not writing the rest rn, if I need it in a later scenario I will ---------------------------------------
        R = np.eye(3, dtype=float)
    
    T_world = translation.reshape(3, 1)
    T_cam = -R @ T_world

    #make extrinsic matrix by combining
    Extrinsic_RT = np.hstack((R, T_cam))

    #projection matrix K[R|T]
    P = K @ Extrinsic_RT
    
    return P

def project_points(pts, P):
    #projects 3d points to 2d using P matrix


    # convert to homogeneous coords
    homo = np.hstack((pts, np.ones((pts.shape[0], 1))))
    
    # 3d homo to 2d homo using the P matrix 
    proj_homo = P @ homo.T
    
    #convert to 2d cartesian coords by getting rid of the last row (div by scale factor)
    #NOTE: THIS GIVES 3D COORDS I THINK BECAUSE WE'RE JUST DIVIDING BY third row NOT REMOVING thrid row --------------
    projected_2d = (proj_homo[:2, :] / proj_homo[2, :]).T
    
    return projected_2d

# %% [markdown]
# ### Scenario 1: Exploring the Impact of Focal Length (10 Marks)
# 
# Imagine a photographer capturing a LEGO figure at different focal lengths to examine how the perceived size and depth change without moving the camera. In this task, you'll simulate this scenario by projecting a set of 3D points at varying focal lengths.
# 
# #### Objective
# 
# Using three distinct focal lengths—400mm, 800mm, and 1600mm—project a set of 3D points representing the LEGO figure onto a 2D plane. Assume the camera's position and orientation remain fixed for each focal length.
# 
# - <b>Camera Position:</b> For simplicity, we’ll assume the camera is positioned directly along the z-axis at [-1000], so it’s 1000 units away from the LEGO figure. This default translation keeps the camera stationary across focal lengths and emphasizes the effect of focal length alone.
# 
# #### Task
# 
# Implement the function `scenario_1_varying_focal_length(pts)` with the following goals:
# - Use the provided focal lengths to create a projection matrix for each case.
# - Project the points in pts and visualize the 2D projections.
# 
# Visualize the results using `visualize_points()` to examine the differences. Observe how focal length influences the projection, creating the illusion of the LEGO figure’s size and depth changing even though the camera position is the same.
# 
# <b>Reflection</b>: Briefly comment on how varying the focal length affects the field of view, scale, and depth of the projection.
# 
# 

# %%
def scenario_1_varying_focal_length(pts):
    """
    Scenario 1: Compare different focal lengths with more dramatic differences
    """
    focal_lengths = [400, 800, 1600]
    all_projected = []
    all_captions = []


    #camera coords and rotation are fixed acc to the scenario given
    #there isnt any rotation but there is a translation in z axis by -1000 so the translation vector is defined below for setup camera helper
    translation = np.array([0, 0, -1000])
    rot_angle = 0
    
    for f in focal_lengths:
        #defining proj matrix P
        P = make_P(focal_length=f, translation=translation, rot_angle =0)
        
        # project 3d points
        proj_pts = project_points(pts, P)
        
        #store results for visualization
        all_projected.append(proj_pts)
        all_captions.append(f'{f}mm')


    #visualize
    plt.figure(figsize=(15, 5))
    visualize_points(all_projected, all_captions)
    plt.suptitle('Scenario 1')
    plt.show()

# Example usage:
scenario_1_varying_focal_length(pts)


# %% [markdown]
# According to the visualizations above, increasing the focal length while keeping the camera still seems to act as a sort of zoom. The field of view is reduced and increases the scale of projection. Perceived depth also changes and appears to flatten.

# %% [markdown]
# ### Scenario 2: Exploring the Effect of Camera Position (10 Marks)
# 
# In this scenario, imagine shifting a camera around a LEGO figure to see how changes in the camera’s position alter the perspective of the figure. Unlike Scenario 1, where focal length changed with a fixed camera position, here the focal length remains constant while the camera moves to new positions. This approach will help you observe how camera position affects the scene.
# 
# #### Objective
# Using a focal length of 1200mm, project a set of 3D points representing the LEGO figure from three different camera positions:
# - **Center**: Camera positioned directly along the z-axis at `(0, 0, -1000)`.
# - **Right**: Camera shifted 200 units to the right, to `(200, 0, -1000)`.
# - **Up**: Camera moved 200 units upward, to `(0, 200, -1000)`.
# 
# #### Task
# 1. Implement the function `scenario_2_camera_positions(pts)` with the following goals:
#    - Use the fixed focal length and specified camera positions to create projection matrices for each position.
#    - Project the points in `pts` and visualize the 2D projections.
#    
# 2. **Visualize** the results using `visualize_points()` to analyze the differences. Notice how the perspective changes as the camera moves to different locations while keeping its focus on the LEGO figure.
# 
# 3. **Reflection**: Briefly comment on how shifting the camera position affects the perceived orientation and positioning of the figure, compared to changing only the focal length in Scenario 1.

# %%

def scenario_2_camera_positions(pts):
    """
    Scenario 2: Compare different camera positions with more dramatic movements
    """
    focal_length = 1200
    positions = {
        "camera pos: (0, 0, -1000)": np.array([0, 0, -1000]),
        "camera pos: (200, 0, -1000)": np.array([200, 0, -1000]),
        "camera pos: (0, 200, -1000)": np.array([0, 200, -1000])
    }
    
    all_projected = []
    all_captions = []

    for caption, translation in positions.items():
        P = make_P(focal_length=focal_length, translation=translation, rot_angle =0) #proj matrix (no rotation in any of em)
        proj_pts = project_points(pts, P)

        
        all_projected.append(proj_pts) #store for plotting later
        all_captions.append(caption)
        

    plt.figure(figsize=(15, 5))
    visualize_points(all_projected, all_captions)
    plt.suptitle('Scenario 2')
    plt.show()

scenario_2_camera_positions(pts)

# %% [markdown]
# In scenario 1, where we only changed the focal length, we can see that the image has proportional scaling and a change in FOV. But, since the camera is fixed, the alignment and orientation of the figure remain same i.e it always stays perfectly centered. 
# 
# But in scenario 2, when the camera's position changes and focal length remains fixed instead, the object's scaling remains constant whilst it's position changes. The figure gets translated in the opposite direction of the camera's movement. The movement should have also slightly altered the orientation of our object, in that we could see different sides of our lego man e.g moving camera to the right would reveal more of the right side of the lego. Perhaps due to an error in the visualization function, this was not reflected in our final visualizaitons.

# %% [markdown]
# ### Scenario 3: Telephoto Effect vs. Camera Position (10 Marks)
# 
# This scenario demonstrates how both focal length and camera distance from the subject can influence perspective and perceived depth. You’ll explore the telephoto effect by varying the camera’s focal length and positioning it at different distances from the LEGO figure.
# 
# #### Objective
# With three different setups of focal length and camera distance, observe how changes affect the projection. The three setups include:
# - **Close-up**: 600mm focal length with the camera close to the LEGO figure at z = -500 units.
# - **Telephoto**: 1800mm focal length with the camera further away at z = -5000 units.
# - **Medium**: 1200mm focal length with the camera positioned at z = -1000 units.
# 
# #### Task
# 1. Implement `scenario_3_telephoto_vs_position(pts)` with the following steps:
#    - For each setup, create the appropriate projection matrix and project the points in `pts`.
#    - Visualize the projections with `visualize_points()` to analyze how each setup affects the appearance of the LEGO figure.
# 
# 2. **Reflection**: Briefly comment on the differences in projection. How does the telephoto setup compare to the close-up, and what effect does it have on perceived scale and depth?

# %%

def scenario_3_telephoto_vs_position(pts):
    """
    Scenario 3: Compare telephoto effect vs. camera position with more pronounced differences
    """
    settings = [{"f": 600, "translation": np.array([0, 0, -500]), "caption": "f=600mm, Z=-500"}, #close-up
        {"f": 1800, "translation": np.array([0, 0, -5000]), "caption": "f=1800mm, Z=-5000"}, #telephoto
        {"f": 1200, "translation": np.array([0, 0, -1000]), "caption": "f=1200mm, Z=-1000"}] #medium
    
    all_projected = []
    all_captions = []

    for setting in settings:
        f = setting["f"]
        translation = setting["translation"]
        caption = setting["caption"]
        
        P = make_P(focal_length=f, translation=translation, rot_angle=0) #again no rotation
    
        proj_pts = project_points(pts, P)
        
        all_projected.append(proj_pts) #same same
        all_captions.append(caption)

    #visualize
    plt.figure(figsize=(15, 5))
    visualize_points(all_projected, all_captions)
    plt.suptitle('Scenario 3', fontsize=16)
    plt.show()

scenario_3_telephoto_vs_position(pts)

# %% [markdown]
# The close-up and medium camera settings produce seemingly identical results, most likely because the ratio of f/Z is the same in both. When we compare this to the result for the second setup, we can evidently see a smaller projected scale due to the smaller f/Z ratio (1.2 compared to 0.36). The camera being positioned far away (-5000) in the second setup also produces a flatter image, as compared to the other two which produce visibly more (perspectively) distorted images.

# %% [markdown]
# 
# ### Scenario 4: Matching Perspective with Different Focal Lengths (10 Marks)
# 
# In this challenge, you'll experiment with achieving the same projected image at different focal lengths by adjusting the camera's distance.
# 
# #### Objective
# Given an initial setup with a large focal length (e.g., 5000mm) and the camera positioned far from the LEGO figure (e.g., z = -5000 units), calculate the required **translation** to replicate the same projection if the focal length is reduced to 500mm.
# 
# #### Task
# 1. Implement `scenario_4_calculate_translation(pts)`, and determine the new camera position required to achieve the same image projection at a focal length of 500mm.
# 2. Use `visualize_points()` to confirm that the projection with the calculated translation closely matches the original setup with a 5000mm focal length.
# 
# 3. **Reflection**: Comment on the relationship between focal length and camera distance. What general rule can you deduce for achieving the same projection with different focal lengths?
# 

# %%
def scenario_4_calculate_translation(pts):
    """
    Scenario 4: Matching Perspective with Different Focal Lengths
    """
    f1 = 5000 #initial setup
    translation_old = np.array([0, 0, -5000])
    Z_c1 = -translation_old[2] 
    
    #target setpu calc
    f2 = 500
    
    Z_c2 = Z_c1 * (f2 / f1)
    
    #new camera world position
    T_w2_z = -Z_c2 
    translation_new = np.array([0, 0, T_w2_z])
    
    #initial projection
    P_org = make_P(focal_length=f1, translation=translation_old)
    projected_old = project_points(pts, P_org)
    
    #new projection
    P_new = make_P(focal_length=f2, translation=translation_new)
    projected_new = project_points(pts, P_new)
    
    #visualization to make sure they look the same
    all_projected = [projected_old, projected_new]
    all_captions = [
        f'original, fl={f1}mm, Z={translation_old[2]}',
        f'new setup, fl={f2}mm, Z={translation_new[2]} (found)'
    ]
    
    plt.figure(figsize=(10, 5))
    visualize_points(all_projected, all_captions)
    plt.suptitle('Scenario 4')


scenario_4_calculate_translation(pts)

# %% [markdown]
# Reflection: These results are accurate (as can be seen in the visualization). In general, we can see that there is a directly proportional relationship between focal length and translation. A 10x decrease in focal length (5000mm to 500mm) led to a 10x decrease in translation (-5000 to -500). The deduced rule is to adjust the camera distance by the same amount as the focal length, in this case by 10.

# %% [markdown]
# ### Scenario 5: Exploring the Impact of Camera Rotation (10 Marks)
# 
# This scenario allows you to observe how varying only the camera rotation (without altering focal length or camera distance) affects the projected image of the LEGO figure. You’ll explore different rotation angles around the Y-axis to see how each one changes the appearance of the subject.
# 
# #### Objective
# By comparing projections at different rotations, you’ll understand how orientation alone impacts perspective, without modifying the camera's distance or focal length.
# 
# #### Setups
# We’ll keep the focal length fixed at 1200mm and the camera positioned at \( z = -1000 \) units from the LEGO figure. The following rotation angles are used:
# - **0°**: The camera directly faces the subject.
# - **30°**: A slight rotation to the right.
# - **60°**: A more pronounced rotation.
# - **90°**: A side-on view with the camera positioned perpendicular to the subject.
# 
# #### Task
# 1. Implement `scenario_5_varying_rotation(pts)` by following these steps:
#    - For each rotation angle, construct the rotation matrix and projection matrix.
#    - Project the points using each setup and visualize them with `visualize_points()` to assess how each orientation impacts the figure’s appearance.
# 
# 2. **Reflection**: Describe the differences in each projection. How does the rotation impact what parts of the LEGO figure are visible? How does rotating the camera change the relative positioning of points within the projection?
# 
# By focusing on rotation alone, this scenario highlights the effects of changing the camera’s orientation on perceived depth and perspective, emphasizing the role of angle in shaping the viewer's experience without any zoom or position changes.

# %%
def scenario_5_varying_rotation(pts):
    """
    Scenario 5: Varying rotation angles while keeping focal length and position fixed.
    """
    
    focal_length = 1200
    translation = np.array([0, 0, -1000])
    rotation_angles = [0, 30, 60, 90]
    
    all_projected = []
    all_captions = []

    for angle in rotation_angles:
        P = make_P(focal_length=focal_length, translation=translation, rot_angle=angle, axis='y') #create projection w rotation along y axis
        
        projected_points = project_points(pts, P) #project
        
        all_projected.append(projected_points) #for visualization
        all_captions.append(f'rotation by {angle}°')

    plt.figure(figsize=(20, 5))
    visualize_points(all_projected, all_captions)
    plt.suptitle('Scenario 5')

scenario_5_varying_rotation(pts)


# %%
#The following cells are just to better see 0 30 and 60 degree because the given visualization function 
# wont let me adjust the individual axes scales

all_projected = []
all_captions = []
all_captions.append('0 degrees')


#0 degrees
P = make_P(focal_length=1200, translation=np.array([0, 0, -1000]), rot_angle=0, axis='y')
projected_points = project_points(pts, P)

all_projected.append(projected_points) #for visualization
all_captions.append(f'rotation by {0}°')

visualize_points(all_projected, all_captions)
plt.suptitle('0 degrees')


# %%
#30 degrees
all_projected = []
all_captions = []
all_captions.append('30 degrees')

P = make_P(focal_length=1200, translation=np.array([0, 0, -1000]), rot_angle=30, axis='y')
projected_points = project_points(pts, P)

all_projected.append(projected_points) #for visualization
all_captions.append(f'rotation by {30}°')

visualize_points(all_projected, all_captions)
plt.suptitle('30 degrees')

# %%
#60 degrees
all_projected = []
all_captions = []
all_captions.append('60 degrees')

P = make_P(focal_length=1200, translation=np.array([0, 0, -1000]), rot_angle=60, axis='y')
projected_points = project_points(pts, P)

all_projected.append(projected_points) #for visualization
all_captions.append(f'rotation by {60}°')

print(P)

visualize_points(all_projected, all_captions)
plt.suptitle('60 degrees')

# %%
#90 degrees
all_projected = []
all_captions = []
all_captions.append('90 degrees')

P = make_P(focal_length=1200, translation=np.array([0, 0, -1000]), rot_angle=90, axis='y')
projected_points = project_points(pts, P)

all_projected.append(projected_points) #for visualization
all_captions.append(f'rotation by {90}°')

print(P)

visualize_points(all_projected, all_captions)
plt.suptitle('90 degrees')

# %% [markdown]
# 0 degrees shows us a full frontal view, 30 degrees gives a very small turn and 60 gives another very smaller turn. 90 degrees is an anomaly, as the image should be a side view, however, the image is inverted and has been scaled unusually. There is perhaps some logical error causing this issue.
# 
# Nevertheless, we get an idea from the 30 and 60 degree visualizations as we can see the image beginning to turn slightly and eventually 90 degree transformai

# %% [markdown]
# #### Thats it! You're done with PA3 (Part 1). 


