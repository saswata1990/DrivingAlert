import numpy as np


def distance(point1, point2):
    """Calculate the distance between two points."""
    return np.linalg.norm(np.array(point1) - np.array(point2))

def calculate_angle(a, b, c):
    """
    a = shoulder
    b = elbow
    c = wrist
    """

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (
        np.linalg.norm(ba) *
        np.linalg.norm(bc) + 1e-6
    )

    cosine = np.clip(cosine, -1, 1)

    angle = np.degrees(np.arccos(cosine))

    return angle

def point_inside_bbox(point, bbox):
    """Check if a point is inside a bounding box."""
    x,y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2