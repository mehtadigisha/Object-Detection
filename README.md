# 🎯 Real-Time Object Detection on CPU (YOLOv8)
 
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
 
A **real-time object detection system** built with YOLOv8 and designed for **CPU-only machines** (Intel UHD Graphics, no CUDA). Most YOLO tutorials assume a GPU. This project shows how to get usable frame rates without one, using frame skipping, reduced inference size and the right model size.
 
---
 
## 🎬 Demo
 
**Input**
 
https://github.com/user-attachments/assets/59a4c141-e06a-41c4-8333-e5153c1e1a68
 
**Output**
 
https://github.com/user-attachments/assets/b4298d0b-e381-4533-b8e7-2f2f1bfc90a7
 
---
 
## 🔥 Features
 
- ✅ Runs on **CPU only**, no GPU required
- 🎥 **Webcam and video file** input
- ⚡ CPU optimisations: frame skipping and reduced inference size
- 📊 Live **FPS counter** and **detection count** overlay
- 💾 Optional output video saving
- 🎯 Choice of YOLOv8 models (`n`, `s`, `m`)
- ⌨️ Interactive prompts **or** command-line flags for automation
## ⚙️ How It Works
 
```
Video / Webcam → Resize → Frame-skip check → YOLOv8 inference (reduced size)
              → Draw boxes + labels → FPS & count overlay → Display / Save
```
 
On skipped frames, the last detections are reused, so the video stays smooth while the CPU does less work.
 
## 🧠 Tech Stack
 
Python · OpenCV · Ultralytics YOLOv8 · PyTorch (CPU build) · NumPy
 
---
 
## 📦 Installation
 
**1. Clone the repo**
 
```bash
git clone https://github.com/mehtadigisha/Object-Detection.git
cd Object-Detection
```
 
**2. Create a virtual environment**
 
```bash
# Windows
python -m venv venv
venv\Scripts\activate
 
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```
 
**3. Install CPU-only PyTorch first**
 
This avoids accidentally installing a CUDA build that fails on Intel UHD.
 
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
 
**4. Install the remaining dependencies**
 
```bash
pip install -r requirements.txt
```
 
**5. Verify the installation** (works on Windows, macOS and Linux)
 
```bash
python -c "import torch, cv2, ultralytics, numpy; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('opencv:', cv2.__version__); print('ultralytics:', ultralytics.__version__); print('numpy:', numpy.__version__)"
```
 
Example output:
 
```
torch: 2.3.1+cpu | CUDA: False
opencv: 4.10.0
ultralytics: 8.3.18
numpy: 2.0.1
```
 
---
 
## ▶️ Usage
 
```bash
python main.py
```
 
You will be prompted for:
 
```
Use webcam or video file? [webcam/video]:
Choose model size [n/s/m] (default=s):
Save output video? [y/n]:
Change performance settings? [y/n]:
```
 
### Command-line flags
 
```bash
# Webcam, nano model, no saving
python main.py --source 0 --model yolov8n.pt
 
# Video file, small model, save output
python main.py --source traffic.mp4 --model yolov8s.pt --save out.mp4
 
# Custom confidence and inference size
python main.py --source 0 --conf 0.5 --infer-size 320
 
# Process every 2nd frame (faster on slow CPUs)
python main.py --source 0 --frame-skip 1
```
 
| Flag | Default | Description |
|---|---|---|
| `--source` | *(prompt)* | `0` for webcam, or a path to a video |
| `--model` | *(prompt)* | `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt` |
| `--conf` | `0.45` | Detection confidence threshold (0–1) |
| `--infer-size` | `416` | Inference image size in pixels |
| `--frame-skip` | `0` | Number of frames to skip between inferences |
| `--save` | *(prompt)* | Output video path |
| `--display-width` | `960` | Maximum display width in pixels |
 
---
 
## ⚡ Performance Guide (Intel UHD, no discrete GPU)
 
| Use case | `--infer-size` | `--frame-skip` | Approx. FPS |
|---|---|---|---|
| Real-time webcam (720p) | 320 | 1 | ~18–25 |
| Balanced | 416 | 0 | ~10–18 |
| High accuracy | 640 | 0 | ~5–10 |
 
> FPS values are approximate and depend on your CPU, model size and background load.
 
**Tips**
 
1. **Use `yolov8n`**: the nano model is much faster than `s` on CPU, with a modest accuracy drop for common objects.
2. **Lower `--infer-size`**: 320 is enough for people and vehicles in typical scenes.
3. **Enable frame skipping**: `--frame-skip 1` runs inference on every other frame.
4. **Reduce `--display-width`**: a smaller display window lowers OpenCV rendering time.
5. **Close background apps**: CPU inference is memory-bandwidth bound.
6. **Cap CPU threads** if you see thermal throttling:
```bash
# Windows PowerShell
$env:OMP_NUM_THREADS = "4"; python main.py
 
# macOS / Linux
OMP_NUM_THREADS=4 python main.py
```
 
<details>
<summary>🏷 Detectable classes (COCO, 80 classes)</summary>
```
person bicycle car motorcycle airplane bus train truck boat
traffic light fire hydrant stop sign parking meter bench
bird cat dog horse sheep cow elephant bear zebra giraffe
backpack umbrella handbag tie suitcase frisbee skis snowboard
sports ball kite baseball bat baseball glove skateboard surfboard
tennis racket bottle wine glass cup fork knife spoon bowl
banana apple sandwich orange broccoli carrot hot dog pizza
donut cake chair couch potted plant bed dining table toilet
tv laptop mouse remote keyboard cell phone microwave oven
toaster sink refrigerator book clock vase scissors teddy bear
hair drier toothbrush
```
 
</details>
---
 
## 📚 What I Learned
 
- Why CPU inference is slow, and how image size and model size trade off against accuracy
- Using frame skipping to keep a real-time feel on limited hardware
- Managing CPU-only PyTorch installs and virtual environments
- Building a flexible CLI with both interactive and flag-based modes
## 🛣️ Future Improvements
 
- [ ] Export to **ONNX / OpenVINO** for faster Intel CPU inference
- [ ] Add **object tracking** (ByteTrack) with unique IDs
- [ ] Train on a **custom dataset** for a specific use case
- [ ] Build a **Streamlit** web interface
- [ ] Add benchmark results for each model size
## 📄 License
 
Released under the **MIT License**. YOLOv8 is © Ultralytics and licensed under AGPL-3.0.
 
## 👩‍💻 Author
 
**Digisha Mehta** · [GitHub](https://github.com/mehtadigisha) · [LinkedIn](https://www.linkedin.com/in/digishamehta10102003/)
 
⭐ If this helped you, please star the repo!
