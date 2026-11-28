import cv2 as cv
import numpy as np 

blank = np.zeros((500,500,3), dtype='uint8')
cv.imshow('Blank', blank)

# Draw Image
blank[200:300, 300:400] = 0,255,0
cv.imshow('Green', blank)
cv.waitKey(0)

# Draw Rectangle
cv.rectangle(blank, (0,0), (250,250), (0,255,0), thickness= 3)
cv.rectangle(blank, (0,0), (blank.shape[1]//2, blank.shape[0]//2), (0,255,0), thickness= 3)
cv.imshow('Rectangle', blank)

# Draw Circle
cv.circle(blank, (250,250), 40, (0,0,255), thickness=3)
cv.imshow('Circle', blank)

# Draw Line
cv.line(blank, (110,0), (250,170), (255,0,0), thickness=3)
cv.imshow('Line', blank)

# Add text
cv.putText(blank, 'Hello World', (100,250), cv.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), thickness=2)
cv.imshow('Text', blank)

cv.waitKey(0)


