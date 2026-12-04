# Learning log

## Step 1: Webcam + hand skeleton
- Built: webcam window that draws both hands' skeletons
- Learned: OpenCV uses BGR colours; MediaPipe needs RGB and timestamps that always go up

## Step 2: Pinch rings
- Built: a ring between thumb and index that turns green when pinching, per hand
- Learned: divide by hand size so distance doesn't matter; two thresholds (hysteresis) stop flicker
