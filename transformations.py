import cv2 as cv
import numpy as np


img = cv.imread('openCV/Photos/park.jpg')
cv.imshow('Boston', img)

# Translation
def translate(img, x, y):
    trans_mat = np.float32([[1, 0, x], [0, 1, y]])
    dimensions = (img.shape[1], img.shape[0])
    return cv.warpAffine(img, trans_mat, dimensions)   

# -x --> Left
# -y --> Up
# x --> Right
# y --> Down

# Rotation
def rotate(img, angle, rotPoint=None):
    (height, width) = img.shape[:2]

    if rotPoint is None:
        rotPoint = (width//2, height//2)

    rotMat = cv.getRotationMatrix2D(rotPoint, angle, 1.0)
    dimensions = (width, height)

    return cv.warpAffine(img, rotMat, dimensions)

# Flipping 
cv.flip(img, 0) # vertical
cv.flip(img, 1) # horizontal
cv.flip(img, -1) # both 


# translated = translate(img, 100, 100)
# cv.imshow('Translated', translated)

rotated = rotate(img, 45)
cv.imshow('Rotated', rotated)



cv.waitKey(0)