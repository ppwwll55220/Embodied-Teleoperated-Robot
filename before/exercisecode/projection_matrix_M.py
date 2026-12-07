import math

import numpy as np

f=300
a=15
b=10
theta=90
cx=320
cy=240

theta_rad=math.radians(theta)


#Create the intransic matrix K
K=np.array([[f*a,-f*a/math.tan(theta_rad),cx],[0,f*b/math.sin(theta_rad),cy],[0,0,1]])
#create the rotaion matrix R
R=np.array([[0,-1,0],[1,0,0],[0,0,1]])
#create the translation matrix T
T=np.array([[1],[2],[3]])

#Create the projection matrix M

Extrinsic_martix=np.concatenate((R,T),axis=1)
M=K@Extrinsic_martix

#A function get the 3D point
def get_3D_point():
    x=float(input("Enter the x coordinate of the 3D point: "))
    y=float(input("Enter the y coordinate of the 3D point: "))
    z=float(input("Enter the z coordinate of the 3D point: "))
    return np.array([[x],[y],[z],[1]])

point=get_3D_point()

def project_to_pixel(point,M):
    #project the 3D point to the image plane
    point_2D=M@point                        
    return point_2D

homogeneous_point=project_to_pixel(point,M)
# 归一化并转为标量浮点数
u = float((homogeneous_point[0] / homogeneous_point[2]).item())
v = float((homogeneous_point[1] / homogeneous_point[2]).item())

# 输出为浮点数二维矩阵 (2, 1)
European_point = np.array([[u], [v]], dtype=float)          
print("The 2D point in the image plane is:")
print(European_point)
print(f"坐标值: u = {u:.2f}, v = {v:.2f}")  # 格式化输出浮点数