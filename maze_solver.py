import cv2 as cv
import numpy as np 
from collections import deque

clicked = []

def click_event(event, x, y, flags, param):
    global clicked
    
    if event == cv.EVENT_LBUTTONDOWN:
        if len(clicked) == 0:
            cv.circle(maze_grey, (x, y), 5, (0, 255, 0), -1)
            clicked.append((y, x))
            print(f"Start point selected at X:{x}, Y:{y}")
            cv.imshow('Select Start and End', maze_grey)
            
        elif len(clicked) == 1:
            cv.circle(maze_grey, (x, y), 5, (0, 0, 255), -1)
            clicked.append((y, x)) 
            print(f"End point selected at X:{x}, Y:{y}")
            cv.imshow('Select Start and End', maze_grey)
            print("Press any key to solve...")

def solve_maze_bfs(matrix, start, end):
    rows, cols = matrix.shape
    
    if matrix[start[0]][start[1]] == 0:
        # print(f"Error: Start coordinate {start} is on a wall (black pixel).")
        return None
    if matrix[end[0]][end[1]] == 0:
        # print(f"Error: End coordinate {end} is on a wall (black pixel).")
        return None

    queue = deque([(start, [start])])
    visited = set([start])
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    
    while queue:
        (r, c), path = queue.popleft()
        
        if (r, c) == end:
            return path
            
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and matrix[nr][nc] == 1 and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), path + [(nr, nc)]))
                
    return None 

def draw_solution(image, path):
    if len(image.shape) == 2:
        output = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    else:
        output = image.copy()
        
    for r, c in path:
        cv.circle(output, (c, r), 2, (0, 0, 255), -1)
        
    return output


img = cv.imread('openCV/Photos/maze2.jpeg')
img = cv.resize(img, (400, 400))


gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
_, thresh = cv.threshold(gray, 120, 255, cv.THRESH_BINARY)
blank = np.ones((3,3), np.uint8)
maze_image = cv.erode(thresh, blank, iterations=1)

maze_grey = cv.cvtColor(maze_image, cv.COLOR_GRAY2BGR)

cv.imshow('Select Start and End', maze_grey)
cv.setMouseCallback('Select Start and End', click_event)

# print(Click the start point")
# print("Click the end point")

cv.waitKey(0)
cv.destroyWindow('Select Start and End')

if len(clicked) == 2:
    start_point = clicked[0]
    end_point = clicked[1]
    
    matrix = (maze_image == 255).astype(int)
    
    print("Solving...")
    solution_path = solve_maze_bfs(matrix, start_point, end_point)
        
    if solution_path:
        print(f"Maze solved! Path length: {len(solution_path)} steps.")
        solved_image = draw_solution(maze_image, solution_path)
        cv.imshow('Solved Maze!', solved_image)
        cv.waitKey(0)
    else:
        print("could not find a valid path ")
else:
    print("Error: You must click exactly two points before pressing a key.")

cv.destroyAllWindows()