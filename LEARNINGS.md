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

## Step 4: Two-hand stretch
- Built: pinch both hands together and pull apart to create the Earth; move and resize it with both pinches
- Learned: draw order matters (globe first, hands on top); a simple state machine (armed → on) stops accidental triggers; smoothing with x += (target - x) * k

## Step 5: Swipe to spin with momentum
- Built: pinch + peace sign swipe spins the Earth; it slows down on its own; a two-hand pinch catches it
- Learned: momentum = keep a speed between frames; friction = multiply by a number just under 1; finger up = tip further from wrist than its joint

## Step 6: Split into files + tests
- Built: tracking.py, controls.py, earth.py, main.py, and 16 unit tests
- Learned: one job per file; keep maths separate from camera/drawing so it can be tested; fake data makes tests fast

## Step 7: Automatic tests (CI)
- Built: requirements.txt + a GitHub Actions workflow that runs the tests on every push and PR, and a README badge
- Learned: CI catches mistakes before merging; headless OpenCV for machines without a screen; keeping maths separate meant tests didn't need mediapipe
