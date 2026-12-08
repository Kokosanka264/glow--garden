# 🌸 Glowing Garden

An interactive, glowing garden you control with your hand in front of a webcam. Pinch your fingers in the grass, drag upwards and let go, and a flower grows out of the ground. The stem climbs while swaying from side to side, then a bud appears, and finally the petals open up in 3D.

Everything is drawn with code, with no image files: transparent, glass-like petals that glow on a black background, plus a mode where the whole garden is made of glowing ASCII characters.

## What's in the garden

- **3D lotuses**: three rings of pointed petals, golden stamens and three shades of pink.
- **3D lilies**: white-pink, with petals curled backwards, a pink stripe, spots and orange anthers.
- **3D lilies of the valley**: round glass bells with six pointed tips hanging from an arching stem, in pink, white-pink or violet, with dew drops on the rims.
- **Branching stems**: one stem can carry 1, 2 or 3 flowers.
- **3 color versions of every flower** (picked at random) and fair species choice: a counting table makes sure each species appears at most 2 times per round, and resets once every species has had its 2 turns.
- **3D leaves** that start wrapped around the stem and unfurl sideways.
- **A pond** with lily pads, floating water lilies, reflections in the water, a shimmering surface and ripples.
- **Soft grass and cattails** swaying in the wind.
- **Three visual styles**: ASCII with glow, ASCII only, or pure glow.

## How it works

| Gesture | What happens |
|---------|--------------|
| Pinch thumb and index finger in the grass, drag up, release | A random plant grows (lotus or lily with 1–3 flowers, or a lily of the valley) |
| Short pinch in the pond | A water lily floats up |
| Click on the grass (mouse) | A random plant of random height grows right there |
| Click in the pond (mouse) | A water lily floats up |

You can also plant with the mouse: just click the grass, or press, drag upwards and release to choose the height yourself.

**Keys:** `a` changes the style, `s` changes the ASCII character size (5×8, 6×10 or 4×7 px), `k` shows the camera image, `c` clears the garden, `q` quits.

## Installation

You need Python 3.10–3.12 and a webcam.

```bash
git clone https://github.com/Kokosanka264/glow--garden.git
cd glow--garden
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# MediaPipe hand tracking model (about 8 MB)
curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Running

```bash
python step6_garden.py
```

In VS Code you can also just press **F5** (the "Glowing Garden" launch configuration).

On macOS, the first time you run it you need to allow camera access: **System Settings → Privacy & Security → Camera**.

## Project structure

The project was built step by step, as a learning exercise. Each file is the next stage:

| File | What it does |
|------|--------------|
| `camera_test.py` | Webcam preview |
| `hand_test.py` | Tracking the 21 hand landmarks (MediaPipe) |
| `pinch_draw.py` | Drawing lines with a pinch gesture |
| `step1_petal.py` | A single glowing petal: shape from math, additive blending, bloom |
| `step2_lotus.py` | A whole lotus flower made of petal layers |
| `step3_garden.py` | Growth animation (easing, swaying), grass, leaves |
| `step4_hands.py` | Planting flowers with your hand |
| `step5_lotus3d.py` | A real 3D lotus: rotation, perspective, projection |
| `step6_flowers.py` | 3D flower engine, lilies, branching stems, 3D leaves |
| `step6_pond.py` | Pond, water lilies, grass, cattails, ASCII filter |
| `step7_valley.py` | Lily of the valley: 3D bells (surface of revolution), an arching stem |
| `step6_garden.py` | **Main program**: the whole garden controlled by hand |

## Tech

- [OpenCV](https://opencv.org/): drawing, blur (bloom), window and camera
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker): hand tracking
- [NumPy](https://numpy.org/): 3D geometry and image operations

## A few graphics tricks

- **Additive blending:** each petal is drawn on its own layer and added to the image instead of covering it. Overlapping petals get brighter, and there's no need to work out which one is in front.
- **Bloom:** a blurred copy of the image added back on top makes things glow. The blur runs on a downscaled image because that's much faster.
- **Tone mapping:** `1 - e^(-x)` softly limits brightness so nothing turns into flat, blown-out white.
- **Easing with overshoot (`ease_out_back`):** motion slightly overshoots its target and comes back, so it looks alive rather than mechanical.
- **ASCII filter:** the image is split into small cells (5×8 px by default), and each cell becomes a character (` . : - = + * # % @`) matching the brightness and color of that spot in the image.
