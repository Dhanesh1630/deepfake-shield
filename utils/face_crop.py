"""
Face detection and cropping utilities
"""

import cv2
import os
import numpy as np
from pathlib import Path


class FaceCropper:
    """Face detection and cropping utility"""
    
    def __init__(self):
        """Initialize face detector cascade"""
        self.cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.cascade = cv2.CascadeClassifier(self.cascade_path)
    
    def detect_faces(self, image):
        """
        Detect faces in an image
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            List of face rectangles
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces
    
    def crop_face(self, image, face_rect, padding=10):
        """
        Crop a face from an image with padding
        
        Args:
            image: Input image
            face_rect: Face rectangle (x, y, w, h)
            padding: Padding around face
        
        Returns:
            Cropped face image
        """
        x, y, w, h = face_rect
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        return image[y1:y2, x1:x2]


def crop_faces(frame_paths, output_dir='output/faces'):
    """
    Crop faces from frame images
    
    Args:
        frame_paths: List of frame image paths
        output_dir: Directory to save cropped faces
    
    Returns:
        List of cropped face paths
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    cropper = FaceCropper()
    face_paths = []
    
    for frame_path in frame_paths:
        image = cv2.imread(frame_path)
        if image is None:
            continue
        
        faces = cropper.detect_faces(image)
        
        for idx, face_rect in enumerate(faces):
            cropped = cropper.crop_face(image, face_rect)
            
            # Save cropped face
            frame_name = Path(frame_path).stem
            face_filename = os.path.join(output_dir, f'{frame_name}_face_{idx}.jpg')
            cv2.imwrite(face_filename, cropped)
            face_paths.append(face_filename)
    
    print(f"Cropped {len(face_paths)} faces from {len(frame_paths)} frames")
    return face_paths
