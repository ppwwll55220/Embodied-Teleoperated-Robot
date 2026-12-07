# This is a code file for my start coding for my study with professor Li. I will be learning about camera geometry and how to implement it in Python.
#print("Hello, World!")

import numpy as np

#This is a function in pinhole camera model,the simplest model;
def project_to_pixel(x,y,z,f,cx,cy):
    """
    Based on the pinhole camera model,the
    camera coordinates are projected  onto the image coordinates;
    """
    if z<=0:
        raise ValueError("z must be greater than 0")
    
    u = f*x/z+cx
    v = f*y/z+cy

    return u,v

#Example is belowed:

f =800
cx=320
cy=240

x,y,z=1.0,1.5,5.0

u,v=project_to_pixel(x,y,z,f,cx,cy)

print(f"pixel:u={u:2f},v={v:2f}")

