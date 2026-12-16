# Document Scanner

A local Python application that turns photos and recorded videos of flat documents into cropped, perspective-corrected scans. Built with OpenCV, NumPy, Pillow, and a Tkinter desktop interface.

## Features

- Automatic page detection using brightness and color edges.
- Video frame selection based on sharpness, page coverage, glare, and corner movement.
- Manual corner adjustment, crop review, and 90-degree rotation.
- Color, grayscale, black-and-white, and shadow-reduction modes.
- PNG/JPEG export and multi-page A4 PDF export with page reordering.
- Desktop interface and command-line scanning.

## Quick start

Requires Python 3.10+ and Tkinter. Run from the project directory on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

On macOS/Linux, use `python3` to create the environment and `.venv/bin/python` for the remaining commands. Install your distribution's Tkinter package if needed.

Open a photo or video, select **Scan document**, review the crop, and save the result. Use **Add to PDF** to collect scans, then **PDF pages** to reorder and export them.

## Command line

```powershell
.\.venv\Scripts\python.exe scan.py image photo.jpg -o scan.png --mode shadow
.\.venv\Scripts\python.exe scan.py video clip.mp4 -o scan.png --every 3 --selection balanced
```

Available modes: `color`, `gray`, `bw`, and `shadow`. Video scanning produces one scan from the best sampled frame. Use `--every 1` to check every frame.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Keep all four page corners visible for best results. Scans and PDFs contain images; OCR is not included.
