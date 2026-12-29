<div align="center">

![banner](assets/banner.svg)

# 🌍 World in Hand

Hold the Earth with hand gestures using your webcam, built in Python step by step.

![demo](assets/demo.gif)

Inspired by [chrisoh-zip/3d-globe](https://github.com/chrisoh-zip/3d-globe). My own build, documented in [LEARNINGS.md](LEARNINGS.md).

</div>

<details>
<summary><b>run it</b></summary>

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python main.py

Keys: R = reset, F = fullscreen, Q = quit

</details>

<details>
<summary><b>gestures</b></summary>

- 🤏🤏 Pinch both hands together, then pull apart: create the Earth
- 🤏🤏 Keep both pinched and move: move and resize it
- 🤏✌️ Pinch one hand, peace sign on the other, swipe: spin it
- Let go: it slows down. Pinch both hands: catch it

</details>

<details>
<summary><b>code</b></summary>

- `main.py`: main loop
- `tracking.py`: hand tracking and skeletons
- `controls.py`: gesture maths
- `earth.py`: drawing the globe with NumPy
- `tests/`: run with `python -m unittest`

Earth texture from the [Three.js examples](https://github.com/mrdoob/three.js/tree/dev/examples/textures/planets).

Press q to quit.

</details>
