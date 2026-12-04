# Learning log

## Step 1: Webcam + hand skeleton
- Built: webcam window that draws both hands' skeletons
- Learned: OpenCV uses BGR colours; MediaPipe needs RGB and timestamps that always go up

## Step 2: Pinch rings
- Built: a ring between thumb and index that turns green when pinching, per hand
- Learned: divide by hand size so distance doesn't matter; two thresholds (hysteresis) stop flicker
- Broke: Left and right labels got switched

## Step 3: Textured globe with NumPy
- Built: a spinning, shaded Earth drawn over the webcam without any 3D engine
- Learned: z = sqrt(1 - x² - y²) turns a circle into a ball; arctan2/arcsin turn a point into longitude/latitude; NumPy works on every pixel at once