import cv2 as cv
import numpy as np 


img = cv.imread('openCV/Photos/cat.jpg')
cv.imshow('Cat', img)

gray = cv.cvtColor(img , cv.COLOR_BGR2GRAY)
cv.imshow('Gray', gray)

# blur = cv.GaussianBlur(gray , (5,5) , cv.BORDER_DEFAULT)

# canny = cv.Canny(blur , 150 , 200)
# cv.imshow('Canny', canny)


ret, thresh = cv.threshold(gray , 150 , 255 , cv.THRESH_BINARY)

contours , hierarchies = cv.findContours(thresh , cv.RETR_LIST , cv.CHAIN_APPROX_SIMPLE)
print(f'{len(contours)} contours found!')

cv.waitKey(0)
