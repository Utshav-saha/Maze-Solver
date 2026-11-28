import cv2 as cv
import numpy as np
from collections import deque

clicked = []

def click_event(event, x, y, flags, param):
    global clicked

    if event == cv.EVENT_LBUTTONDOWN:
        if len(clicked) == 0:
            cv.circle(select_img, (x, y), 5, (0, 255, 0), -1)
            clicked.append((y, x)) #openCV uses (x, y) for coordinates, but we want (row, col) which is (y, x)
            print(f"Start point selected at X:{x}, Y:{y}")
            cv.imshow('Select Start and End', select_img)

        elif len(clicked) == 1:
            cv.circle(select_img, (x, y), 5, (0, 0, 255), -1)
            clicked.append((y, x))
            print(f"End point selected at X:{x}, Y:{y}")
            cv.imshow('Select Start and End', select_img)
            print("Press any key to solve...")

def get_walls(gray):
    blur = cv.GaussianBlur(gray, (5, 5), 0) # to soften image -> reduce noise
    block = max(15, (min(gray.shape) // 20) | 1) #neighborhood er pixel gula kemon -> thresholding er jonno
    walls = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, block, 10) # pixel ta jodi neighborhood theke darker hoy tale wall
    return cv.morphologyEx(walls, cv.MORPH_OPEN, np.ones((3, 3), np.uint8)) # remove small noise

# Ai banaise, i previously used a pretrained model to detect the maze 
def get_maze(walls):
    n, labels, stats, _ = cv.connectedComponentsWithStats(walls) # white pixel gular connected components ber korbe, jekhane n = number of components, labels = label for each pixel, stats = bounding box and area for each component
    areas = stats[:, cv.CC_STAT_AREA].astype(float)
    big = [i for i in range(1, n) if areas[i] >= 0.05 * areas[1:].max()]

    # dense pieces = maze walls, hollow rings = paper edge
    def score(i):
        hull = cv.convexHull(cv.findNonZero((labels == i).astype(np.uint8)))
        return areas[i] ** 2 / max(cv.contourArea(hull), 1)

    seed = max(big, key=score)
    x0, y0, w, h = stats[seed, :4]
    x1, y1 = x0 + w, y0 + h
    mx, my = 0.05 * w, 0.05 * h

    keep = []
    for i in big:
        x, y, w, h = stats[i, :4]
        overlaps = x < x1 + mx and x + w > x0 - mx and y < y1 + my and y + h > y0 - my
        surrounds = x < x0 - mx and y < y0 - my and x + w > x1 + mx and y + h > y1 + my
        if overlaps and not surrounds:
            keep.append(i)

    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)

def order_corners(points):
    # top-left has the smallest x + y, bottom-right the biggest
    # top-right has the smallest y - x, bottom-left the biggest
    top_left = min(points, key=lambda p: p[0] + p[1])
    bottom_right = max(points, key=lambda p: p[0] + p[1])
    top_right = min(points, key=lambda p: p[1] - p[0])
    bottom_left = max(points, key=lambda p: p[1] - p[0])
    return np.float32([top_left, top_right, bottom_right, bottom_left])

def line_intersection(p1, p2, p3, p4):
    # point where line (p1 -> p2) meets line (p3 -> p4)
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return [x1 + t * (x2 - x1), y1 + t * (y2 - y1)]

def find_corners(maze):
    hull = cv.convexHull(cv.findNonZero(maze))
    perimeter = cv.arcLength(hull, True)
    polygon = cv.approxPolyDP(hull, 0.02 * perimeter, True)
    points = polygon.reshape(-1, 2).astype(float)

    if len(points) < 4:
        box = cv.boxPoints(cv.minAreaRect(hull))
        return order_corners(box)

    sides = []
    for i in range(len(points)):
        start = points[i]
        end = points[(i + 1) % len(points)]
        length = np.linalg.norm(end - start)
        sides.append((length, i, start, end))

    # 4 longest sides are the maze edges, a short extra side means a corner was cut off by an opening
    longest = sorted(sides, key=lambda side: side[0], reverse=True)[:4]
    longest = sorted(longest, key=lambda side: side[1])

    corners = []
    for i in range(4):
        _, _, start1, end1 = longest[i]
        _, _, start2, end2 = longest[(i + 1) % 4]
        corners.append(line_intersection(start1, end1, start2, end2))

    return order_corners(corners)

def warp_maze(img, corners, size=600, pad=10):
    top_left, top_right, bottom_right, bottom_left = corners

    width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))

    ratio = size / max(width, height)
    width = int(width * ratio)
    height = int(height * ratio)

    new_corners = np.float32([
        [pad, pad],
        [pad + width, pad],
        [pad + width, pad + height],
        [pad, pad + height],
    ])
    M = cv.getPerspectiveTransform(corners, new_corners)

    paper_color = np.median(img.reshape(-1, 3), axis=0).tolist()
    warped = cv.warpPerspective(img, M, (width + 2 * pad, height + 2 * pad), borderValue=paper_color)
    return warped, M

def find_gaps(has_wall, min_length):
    gaps = []
    start = None

    for i in range(len(has_wall)):
        if not has_wall[i] and start is None:
            start = i
        elif has_wall[i] and start is not None:
            if i - start >= min_length:
                gaps.append((start, i - 1))
            start = None

    if start is not None and len(has_wall) - start >= min_length:
        gaps.append((start, len(has_wall) - 1))

    return gaps

def find_openings(walls, wall_thickness, pad=10):
    rows, cols = walls.shape
    depth = pad + int(1.5 * wall_thickness) + 1
    min_length = max(3, int(wall_thickness))

    # for every column / row along an edge: is there any wall pixel near that edge?
    top = walls[:depth, pad:cols - pad].any(axis=0)
    bottom = walls[rows - depth:, pad:cols - pad].any(axis=0)
    left = walls[pad:rows - pad, :depth].any(axis=1)
    right = walls[pad:rows - pad, cols - depth:].any(axis=1)

    openings = []

    for start, end in find_gaps(top, min_length):
        middle = pad + (start + end) // 2
        openings.append((end - start, (depth, middle)))

    for start, end in find_gaps(bottom, min_length):
        middle = pad + (start + end) // 2
        openings.append((end - start, (rows - 1 - depth, middle)))

    for start, end in find_gaps(left, min_length):
        middle = pad + (start + end) // 2
        openings.append((end - start, (middle, depth)))

    for start, end in find_gaps(right, min_length):
        middle = pad + (start + end) // 2
        openings.append((end - start, (middle, cols - 1 - depth)))

    # keep the 2 widest gaps
    openings = sorted(openings, reverse=True)[:2]
    return [point for length, point in openings]

def nearest_free(matrix, point):
    if matrix[point] == 1:
        return point
    rows, cols = np.nonzero(matrix)
    i = np.argmin((rows - point[0]) ** 2 + (cols - point[1]) ** 2)
    return (int(rows[i]), int(cols[i]))

def solve_maze_bfs(matrix, start, end):
    rows, cols = len(matrix), len(matrix[0])

    queue = deque([start])
    parent = {start: None}
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]

    while queue:
        r, c = queue.popleft()

        if (r, c) == end:
            path = []
            node = end
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and matrix[nr][nc] == 1 and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                queue.append((nr, nc))

    return None

def draw_solution(image, path, M):
    output = image.copy()

    points = np.float32([[c, r] for r, c in path]).reshape(-1, 1, 2)
    points = cv.perspectiveTransform(points, np.linalg.inv(M)).astype(np.int32)

    thickness = max(2, int(0.006 * max(image.shape[:2])))
    cv.polylines(output, [points], False, (0, 0, 255), thickness, cv.LINE_AA)
    cv.circle(output, tuple(points[0][0]), thickness * 3, (0, 255, 0), -1)
    cv.circle(output, tuple(points[-1][0]), thickness * 3, (255, 0, 0), -1)
    return output


img = cv.imread('openCV/Photos/maze2.jpeg')

scale = 1000 / max(img.shape[:2])
small = cv.resize(img, None, fx=scale, fy=scale)
maze = get_maze(get_walls(cv.cvtColor(small, cv.COLOR_BGR2GRAY)))
corners = find_corners(maze) / scale
warped, M = warp_maze(img, corners)

walls = get_walls(cv.cvtColor(warped, cv.COLOR_BGR2GRAY))
maze = get_maze(walls)
inside = np.zeros_like(walls)
cv.fillConvexPoly(inside, cv.convexHull(cv.findNonZero(maze)), 255)

dist = cv.distanceTransform(maze, cv.DIST_L2, 3)
wall_thickness = max(2, 2 * np.percentile(dist[maze > 0], 95))

k = max(1, int(wall_thickness // 2))
thick_walls = cv.dilate(walls, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
matrix = ((thick_walls == 0) & (inside > 0)).astype(int)

openings = find_openings(walls, wall_thickness)

if len(openings) < 2:
    print("Could not find start and end, click them manually")
    select_img = warped.copy()
    cv.imshow('Select Start and End', select_img)
    cv.setMouseCallback('Select Start and End', click_event)
    cv.waitKey(0)
    cv.destroyWindow('Select Start and End')
    openings = clicked

if len(openings) == 2:
    start_point = nearest_free(matrix, openings[0])
    end_point = nearest_free(matrix, openings[1])

    print("Solving...")
    solution_path = solve_maze_bfs(matrix.tolist(), start_point, end_point)

    if solution_path:
        print(f"Maze solved! Path length: {len(solution_path)} steps.")
        solved_image = draw_solution(img, solution_path, M)
        cv.namedWindow('Solved Maze!', cv.WINDOW_NORMAL)
        cv.imshow('Solved Maze!', solved_image)
        cv.waitKey(0)
    else:
        print("could not find a valid path ")
else:
    print("Error: You must click exactly two points before pressing a key.")

cv.destroyAllWindows()
