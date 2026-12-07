import time
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

#生成一个二进制数中1的个数的查找表
POPCOUNT_LUT=np.array([bin(i).count("1") for i in range(256)],dtype=np.uint8)

#获取图像并将其转化为灰度矩阵
def load_grayscale_vga(path:str,size=(640,480))->np.ndarray:
    """使用pillow读取图像并将其转化为灰度矩阵"""
    img=Image.open(path).convert("L")
    img=img.resize(size,Image.Resampling.BILINEAR)#双线性插值
    return np.array(img,dtype=np.float64)

#因为高斯核会让图像丢掉一部分细节，故而后续需要确认一个合适的高斯核，来保证提取角点的正确性
def gaussian_blur_5_5(img: np.ndarray)-> np.ndarray:
    """使用5*5高斯核对图像进行卷积"""
    kernel_1d=np.array([1.0,4.0,6.0,4.0,1.0],dtype=np.float64)/16.0
    padded=np.pad(img,2,mode="edge")

    #水平方向上做一维卷积，再在竖直方向做一维卷积，减小计算量
    temp=(
        kernel_1d[0]*padded[:,0:-4]+
        kernel_1d[1]*padded[:,1:-3]+
        kernel_1d[2]*padded[:,2:-2]+
        kernel_1d[3]*padded[:,3:-1]+
        kernel_1d[4]*padded[:,4:]
    )

    blurred=(
        kernel_1d[0]*temp[0:-4,:]+
        kernel_1d[1]*temp[1:-3,:]+
        kernel_1d[2]*temp[2:-2,:]+
        kernel_1d[3]*temp[3:-1,:]+
        kernel_1d[4]*temp[4:,:]
    )

    return blurred

#建立一个滑动窗口，计算每个像素周围像素点的总和，后续会应用在Shi-Tomasi角点检测当中

def box_filter_5_5(mat:np.ndarray)->np.ndarray:
    """先拓展边界，保证每一个像素均能得到求和的结果"""
    padded=np.pad(mat,2,mode="edge")
    horiz=(
        padded[:,0:-4]+
        padded[:,1:-3]+
        padded[:,2:-2]+
        padded[:,3:-1]+
        padded[:,4:]
    )

    vert=(
        horiz[0:-4,:]+
        horiz[1:-3,:]+
        horiz[2:-2,:]+
        horiz[3:-1,:]+
        horiz[4:,:]
    )

    return vert 

#计算拉普拉斯方差-初步判断图像清晰性，但是这种方法缺乏合理性，后续一定需要改进或者找到一个合适的阈值

def commute_sharpness_laplacian(img:np.ndarray)->float:
    lap=(
        img[0:-2,1:-1]+img[2:0,1:-1]+img[1:-1,0:-2]+img[1:-1,2:0]-4.0*img[1:-1,1:-1]
    )
    return np.var(lap)

"""
该函数会实现Shi-Tomasi角点检测算法，
并作边缘屏蔽加上非极大值抑制，
然后做网格均匀化，
使角点尽可能均匀分布，
并作亚像素精确定位
"""
def detect_subpixel_uniform_corners(img_grey:np.ndarray,
                                    grid_cols:int=8,
                                    grid_rows:int=6,
                                    max_per_cells:int=20,
                                    boarder_margin:int=20):
   # 1.定义一些参数
   h,w=img_grey.shape
   smooth=gaussian_blur_5_5(img_grey)

   # 2.计算图像梯度，使用差分法来计算离散梯度
   Ix=np.zeros_like(smooth)
   Iy=np.zeros_like(smooth)

   Ix[:,1:-1]=0.5*(smooth[:,2:]-smooth[:,0:-2])
   Iy[1:-1,:]=0.5*(smooth[2:,:]-smooth[0:-2,:])

   # 3.计算结构张量分量并在5*5窗口内积分
   Ixx=box_filter_5_5(Ix*Ix)
   Iyy=box_filter_5_5(Iy*Iy)
   Ixy=box_filter_5_5(Ix*Iy) 
   # 4.解析求解最小的特征值 lambda_min(Shi_Tomasi 角点响应)
   trace=Ixx+Iyy
   det_term=np.sqrt(np.maximum((Ixx-Iyy)**2+4.0*Ixy**2,0.0))
   response=0.5*(trace-det_term) 
   # 5.边缘区域屏蔽
   response[:boarder_margin, :] = 0.0
   response[-boarder_margin:, :] = 0.0
   response[:, :boarder_margin] = 0.0
   response[:, -boarder_margin:] = 0.0
   # 6.5*5局部非极大值抑制
   