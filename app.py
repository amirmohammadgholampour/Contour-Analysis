# Import required packages 
import cv2 as cv 
import numpy as np 
from matplotlib import pyplot as plt 

# Read image 
original_img = cv.imread("images/input.png") 
gray_img = cv.cvtColor(original_img, cv.COLOR_BGR2GRAY) # conver BGR image to gray 

# Blur image 
blur_img = cv.GaussianBlur(gray_img, (5, 5), 0)

# Binarize image 
binary_img = cv.adaptiveThreshold(blur_img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 21, 6)

# Morphology operations 
kernel_size = cv.getStructuringElement(cv.MORPH_CLOSE, (3, 3))
erosion = cv.erode(binary_img, kernel_size, iterations=1) 
dilation = cv.dilate(binary_img, kernel_size, iterations=1) 
opening = cv.morphologyEx(binary_img, cv.MORPH_OPEN, kernel_size) # Best result 
closing = cv.morphologyEx(binary_img, cv.MORPH_CLOSE, kernel_size) 
result_img = opening 

# Find contours 
contours, hierarchy = cv.findContours(result_img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE) 

# Draw contour 
output_img = cv.drawContours(original_img, contours, -1 , (255, 0, 0), 1) 
output_img = output_img.copy() # get copy from output image

# Getting the center of "numbers in image" 
for contour in contours: 
    M = cv.moments(contour) 
    if M["m00"] != 0: 
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv.circle(output_img, (cx, cy), 2, (0, 0, 255), -1) # Draw a circle in the center of the contour

        # Draw rectangle 
        [x, y, width, height] = cv.boundingRect(contour)
        cv.rectangle(output_img, (x,y), (x+width, y+height), (0, 255, 0), 2) 

# Show images 
images = [original_img, binary_img, opening, output_img] 
title_images = ["Original Image", "Binary Image", "Opening", "Output"]  
fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for ax, image, title in zip(axes.ravel(), images, title_images): 
    ax.imshow(image, cmap="gray") 
    ax.set_title(title) 
    ax.axis("off") 
plt.tight_layout() 
plt.show()