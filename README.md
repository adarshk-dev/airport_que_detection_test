# Airport Passenger Logic

Python scripts for detecting passengers and staff in an airport image, counting detections inside a configured region of interest, and saving visualized output.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file with your Roboflow API key:

```text
ROBOFLOW_API_KEY=your_api_key_here
```

## Draw an ROI

```powershell
python roi_drawer.py --image path\to\image.jpg --output roi.json
```

Controls:

- Left click: add ROI point
- Right click: undo last point
- S: save ROI
- R: reset ROI
- Q: quit

## Run Detection

```powershell
python main.py --image path\to\image.jpg --roi roi.json --conf 0.25
```

Results are written to `output/roi_output.jpg` and `output/result.json`.
