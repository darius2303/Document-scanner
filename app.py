"""Desktop interface for the document scanner."""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Event, Thread
from tkinter import filedialog, font, messagebox, ttk
from typing import TypeVar

import cv2
from PIL import Image as PillowImage, ImageDraw, ImageTk

from pdf_export import PdfPage, export_pdf, queue_page
from scanner import (
    Corners, Image, Mode, PageDetection, ScanCancelled, ScanError, enhance, find_page, manual_corners, open_video,
    read_image, read_video_frame, scan_video, straighten, validate_output_path, write_image,
)

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg", ".mts", ".m2ts")
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
MODES: dict[str, Mode] = {"Color": "color", "Grayscale": "gray", "Black and white": "bw", "Reduce shadows": "shadow"}
CORNER_NAMES = ("top left", "top right", "bottom right", "bottom left")
ROTATIONS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)

BACKGROUND = "#f3f3f9"
PAPER = "#ffffff"
INK = "#202038"
MUTED = "#62647c"
BORDER = "#dcddeb"
ACCENT = "#5142cb"
HEADER = "#1c1c32"
HEADER_MUTED = "#b7b9d1"
STAGE = "#23253b"
STAGE_EDGE = "#18192b"
STAGE_TEXT = "#d0d2e8"
OUTLINE = "#69eed0"
REVIEW_OUTLINE = "#ffc86a"
REVIEW_TEXT = "#754500"

Point = tuple[float, float]
Result = TypeVar("Result")


@dataclass(frozen=True)
class PreviewScan:
    frame: Image
    corners: Corners
    straightened: Image
    output: Image
    frame_number: int | None = None
    review_reason: str | None = None


@dataclass(frozen=True)
class CornerDrag:
    index: int
    offset: Point


def render_scan(image: Image, mode: Mode, turns: int) -> Image:
    output = enhance(image, mode)
    rotation = ROTATIONS[turns]
    return output if rotation is None else cv2.rotate(output, rotation)


def load_preview(path: Path, is_video: bool) -> tuple[Image, int | None]:
    if not is_video:
        return read_image(path), None
    capture = open_video(path)
    try:
        ok, frame = capture.read()
        if not ok:
            raise ScanError("The video contains no readable frames.")
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        return frame, int(total) if isfinite(total) and total >= 1 else None
    finally:
        capture.release()


def size_window(window: tk.Tk | tk.Toplevel, preferred: tuple[int, int], minimum: tuple[int, int], scale: float) -> None:
    limits = window.maxsize()
    width, height = (min(round(size * scale), limit) for size, limit in zip(preferred, limits))
    window.geometry(f"{width}x{height}")
    window.minsize(*(min(round(size * scale), limit) for size, limit in zip(minimum, limits)))


def draw_preview_icon(canvas: tk.Canvas, x: float, y: float, *, photo: bool, color: str) -> None:
    if photo:
        canvas.create_rectangle(x - 11, y - 10, x + 11, y + 10, outline=color, width=2)
        canvas.create_oval(x + 2, y - 6, x + 6, y - 2, fill=color, outline="")
        canvas.create_line(x - 10, y + 5, x - 4, y - 1, x + 1, y + 4, x + 5, y + 1, x + 11, y + 7,
                           fill=color, width=2, joinstyle="round")
    else:
        for side in (-1, 1):
            for end in (-1, 1):
                canvas.create_line(x + 6 * side, y + 11 * end, x + 11 * side, y + 11 * end,
                                   x + 11 * side, y + 6 * end, fill=color, width=2, capstyle="round")
        for offset in (-4, 0, 4):
            canvas.create_line(x - 5, y + offset, x + 5, y + offset, fill=color, width=2, capstyle="round")


class ImagePreview(tk.Canvas):
    def __init__(self, parent: ttk.Frame, empty_message: str, *, is_source: bool = False):
        super().__init__(
            parent, width=1, height=1, background=STAGE, highlightthickness=1, highlightbackground=STAGE_EDGE,
        )
        self.empty_message = empty_message
        self.is_source = is_source
        self.image: Image | None = None
        self.photo: tk.PhotoImage | None = None
        self.bounds = (0, 0, 0, 0)
        self.points: list[Point] = []
        self.outline_color = OUTLINE
        self.bind("<Configure>", self.redraw)

    def show(self, image: Image | None) -> None:
        self.image = image
        self.points = []
        self.redraw()

    def mark(self, points: Sequence[Point] | Corners, *, review: bool = False) -> None:
        self.points = [(float(x), float(y)) for x, y in points]
        self.outline_color = REVIEW_OUTLINE if review else OUTLINE
        self.draw_outline()

    def redraw(self, _event: tk.Event | None = None) -> None:
        self.delete("all")
        self.photo = None
        canvas_width, canvas_height = self.winfo_width(), self.winfo_height()
        if self.image is None:
            center_x, center_y = canvas_width / 2, canvas_height / 2
            self.create_rectangle(center_x - 25, center_y - 41, center_x + 25, center_y + 9,
                                  fill="#33354e", outline="#484b68")
            draw_preview_icon(self, center_x, center_y - 16, photo=self.is_source, color="#c3bbff")
            self.create_text(
                center_x, center_y + 29, text=self.empty_message, fill=STAGE_TEXT,
                justify="center", width=max(1, canvas_width - 44), font="TkDefaultFont",
            )
            return

        height, width = self.image.shape[:2]
        scale = min(max(1, canvas_width - 20) / width, max(1, canvas_height - 20) / height)
        show_width, show_height = max(1, round(width * scale)), max(1, round(height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(self.image, (show_width, show_height), interpolation=interpolation)
        conversion = cv2.COLOR_GRAY2RGB if resized.ndim == 2 else cv2.COLOR_BGR2RGB
        rgb = cv2.cvtColor(resized, conversion)
        ppm = f"P6\n{show_width} {show_height}\n255\n".encode("ascii") + rgb.tobytes()
        self.photo = tk.PhotoImage(master=self, data=ppm, format="PPM")
        left, top = (canvas_width - show_width) // 2, (canvas_height - show_height) // 2
        self.bounds = left, top, show_width, show_height
        self.create_rectangle(left + 3, top + 4, left + show_width + 3, top + show_height + 4,
                              fill=STAGE_EDGE, outline="")
        self.create_image(left, top, image=self.photo, anchor="nw")
        self.draw_outline()

    def image_point(self, x: float, y: float, *, clamp: bool = False) -> Point | None:
        left, top, show_width, show_height = self.bounds
        if self.image is None or (not clamp and not (left <= x < left + show_width and top <= y < top + show_height)):
            return None
        height, width = self.image.shape[:2]
        px = (x - left) * width / show_width - 0.5
        py = (y - top) * height / show_height - 0.5
        return max(0, min(width - 1, px)), max(0, min(height - 1, py))

    def canvas_point(self, x: float, y: float) -> Point:
        height, width = self.image.shape[:2]
        left, top, show_width, show_height = self.bounds
        return left + (x + 0.5) * show_width / width, top + (y + 0.5) * show_height / height

    def draw_outline(self) -> None:
        self.delete("outline")
        if self.image is None or not self.points:
            return
        positions = [self.canvas_point(x, y) for x, y in self.points]
        line = positions + positions[:1] if len(positions) == 4 else positions
        if len(line) > 1:
            coordinates = [value for point in line for value in point]
            self.create_line(*coordinates, fill=INK, width=5, tags="outline")
            self.create_line(*coordinates, fill=self.outline_color, width=2, tags="outline")
        for x, y in positions:
            self.create_oval(x - 6, y - 6, x + 6, y + 6, fill=self.outline_color, outline=INK, width=2, tags="outline")


class PageReview(tk.Toplevel):
    def __init__(
        self, parent: ScannerApp, pages: list[PdfPage], changed: Callable[[], None], save: Callable[[Path], None],
    ):
        super().__init__(parent)
        self.pages, self.changed, self.save = pages, changed, save
        self.title("PDF pages")
        self.transient(parent)
        size_window(self, (820, 580), (630, 400), parent.display_scale)
        self.configure(background=BACKGROUND)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        body = ttk.Frame(self, style="Workspace.TFrame", padding=18)
        body.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        queue = ttk.Frame(body, style="Panel.TFrame", padding=12, relief="solid", borderwidth=1)
        queue.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        ttk.Label(queue, text="Page order", style="Section.TLabel").pack(anchor="w", pady=(0, 9))
        listing = ttk.Frame(queue, style="Surface.TFrame")
        listing.pack(fill="both", expand=True)
        self.page_list = tk.Listbox(
            listing, width=28, height=8, exportselection=False, activestyle="none", background=BACKGROUND,
            foreground=INK, selectbackground=ACCENT, selectforeground=PAPER, highlightcolor=ACCENT,
            borderwidth=0, highlightthickness=1, highlightbackground=BORDER, selectborderwidth=2,
        )
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self.page_list.yview)
        self.page_list.configure(yscrollcommand=scroll.set)
        self.page_list.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.page_list.bind("<<ListboxSelect>>", self.update_selection)

        preview_panel = ttk.Frame(body, style="Panel.TFrame", padding=12, relief="solid", borderwidth=1)
        preview_panel.grid(row=0, column=1, sticky="nsew")
        ttk.Label(preview_panel, text="Page preview", style="Section.TLabel").pack(anchor="w", pady=(0, 9))
        self.preview = ImagePreview(preview_panel, "No pages in the queue.")
        self.preview.pack(fill="both", expand=True)

        actions = ttk.Frame(body, style="Workspace.TFrame")
        actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        self.up = ttk.Button(actions, text="Move up", command=lambda: self.move(-1))
        self.down = ttk.Button(actions, text="Move down", command=lambda: self.move(1))
        self.remove = ttk.Button(actions, text="Remove", command=self.remove_page)
        for button in (self.up, self.down, self.remove):
            button.pack(side="left", padx=(0, 6))
        self.export = ttk.Button(actions, text="Export PDF…", command=self.choose_pdf, style="Primary.TButton")
        self.export.pack(side="right")
        ttk.Button(actions, text="Done", command=self.destroy).pack(side="right", padx=(0, 6))

        self.bind("<Escape>", lambda _: self.destroy())
        self.refresh(0)
        self.after_idle(self.grab_set)
        self.page_list.focus_set()

    def selected_index(self) -> int | None:
        selection = self.page_list.curselection()
        return selection[0] if selection else None

    def refresh(self, selected: int) -> None:
        self.page_list.delete(0, tk.END)
        for index, page in enumerate(self.pages, start=1):
            self.page_list.insert(tk.END, f"{index}. {page.title}")
        if self.pages:
            selected = min(selected, len(self.pages) - 1)
            self.page_list.selection_set(selected)
            self.page_list.activate(selected)
            self.page_list.see(selected)
        self.update_selection()

    def update_selection(self, _event: tk.Event | None = None) -> None:
        index = self.selected_index()
        self.up.configure(state="normal" if index is not None and index > 0 else "disabled")
        self.down.configure(state="normal" if index is not None and index < len(self.pages) - 1 else "disabled")
        self.remove.configure(state="normal" if index is not None else "disabled")
        self.export.configure(state="normal" if self.pages else "disabled")
        self.preview.show(self.pages[index].preview() if index is not None else None)

    def move(self, offset: int) -> None:
        index = self.selected_index()
        if index is not None and 0 <= index + offset < len(self.pages):
            self.pages.insert(index + offset, self.pages.pop(index))
            self.changed()
            self.refresh(index + offset)

    def remove_page(self) -> None:
        index = self.selected_index()
        if index is not None:
            self.pages.pop(index)
            self.changed()
            self.refresh(index)

    def choose_pdf(self) -> None:
        filename = filedialog.asksaveasfilename(
            parent=self, title="Export PDF", initialdir=str(self.pages[0].source.parent),
            initialfile="scanned-document", defaultextension=".pdf", filetypes=(("PDF document", "*.pdf"),),
        )
        if filename:
            self.destroy()
            self.save(Path(filename))


class ScannerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Document Scanner")
        self.display_scale = round(self.winfo_fpixels("1i")) / 96 if sys.platform == "win32" else 1.0
        size_window(self, (1160, 740), (760, 520), self.display_scale)
        self.configure(background=BACKGROUND)

        self.path: Path | None = None
        self.is_video = False
        self.frame_number: int | None = None
        self.frame_count: int | None = None
        self.busy = False
        self.cancel_event: Event | None = None
        self.picking: list[Point] | None = None
        self.drag: CornerDrag | None = None
        self.manual: Corners | None = None
        self.outline: Corners | None = None
        self.crop_review: str | None = None
        self.straightened: Image | None = None
        self.preview_mode: Mode | None = None
        self.turns = 0
        self.pdf_pages: list[PdfPage] = []

        self.source_name = tk.StringVar(value="No file selected")
        self.source_detail = tk.StringVar()
        self.output_detail = tk.StringVar()
        self.status = tk.StringVar(value="Ready")
        self.mode = tk.StringVar(value="Color")
        self.interval = tk.StringVar(value="3")
        self.frame_request = tk.StringVar(value="1")
        self.frame_position = tk.DoubleVar(value=1)
        self.frame_limit = tk.StringVar()
        self.configure_style()
        self.build_layout()
        self.refresh_controls()
        self.bind("<Control-o>", lambda _: self.open_file())
        self.bind("<Control-s>", lambda _: self.save_scan())
        self.bind("<Escape>", lambda _: self.toggle_corners() if self.picking is not None else None)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def pixels(self, size: int) -> int:
        return max(1, round(size * self.display_scale))

    def configure_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        default = font.nametofont("TkDefaultFont")
        installed = set(font.families(self))
        family = next((name for name in ("Segoe UI Variable", "Segoe UI") if name in installed), default.actual("family"))
        default.configure(family=family, size=10)
        self.style_images: list[ImageTk.PhotoImage] = []

        style.configure("Header.TFrame", background=HEADER)
        style.configure("Surface.TFrame", background=PAPER)
        style.configure("Workspace.TFrame", background=BACKGROUND)
        style.configure("Panel.TFrame", background=PAPER, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
        style.configure("TLabel", background=PAPER, foreground=INK, font=(family, 10))
        style.configure("Title.TLabel", background=HEADER, foreground=PAPER, font=(family, 17, "bold"))
        style.configure("Source.TLabel", background=HEADER, foreground=HEADER_MUTED, font=(family, 9))
        style.configure("Section.TLabel", font=(family, 12, "bold"))
        style.configure("Detail.TLabel", foreground=MUTED, font=(family, 9))
        style.configure("Review.TLabel", foreground=REVIEW_TEXT, font=(family, 9))
        style.configure("TButton", font=(family, 10, "bold"), width=0, padding=(self.pixels(12), self.pixels(7)))
        field_padding = self.pixels(7), self.pixels(5)
        style.configure("TEntry", padding=field_padding, bordercolor=BORDER, lightcolor=PAPER, darkcolor=PAPER)
        style.configure("TCombobox", padding=field_padding, bordercolor=BORDER, lightcolor=PAPER, darkcolor=PAPER,
                        background=BACKGROUND, arrowcolor=MUTED, arrowsize=self.pixels(12))
        style.map("TCombobox", fieldbackground=[("readonly", BACKGROUND), ("disabled", BACKGROUND)],
                  foreground=[("disabled", MUTED)], selectbackground=[("readonly", BACKGROUND)],
                  selectforeground=[("readonly", INK)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=BACKGROUND, bordercolor=BACKGROUND,
                        lightcolor=ACCENT, darkcolor=ACCENT)
        self.style_timeline(style)

        disabled = ("#f0f0f6", "#e4e4ee")
        self.style_button(style, "TButton", (PAPER, BORDER), ("#f0edff", "#c5bbf7"), disabled, INK, MUTED)
        self.style_button(style, "Primary.TButton", (ACCENT, ACCENT), ("#4434b8", "#4434b8"), disabled, PAPER, MUTED)
        self.style_button(style, "Header.TButton", ("#2b2c47", "#454764"), ("#3a3b59", "#66688a"),
                          (HEADER, "#373951"), PAPER, HEADER_MUTED, surface=HEADER)
        self.style_button(style, "HeaderPrimary.TButton", ("#5b4bd6", "#5b4bd6"), ("#695ae7", "#695ae7"),
                          ("#363351", "#484468"), PAPER, HEADER_MUTED, surface=HEADER)
        self.style_button(style, "Review.TButton", ("#fff2d6", "#ebc375"), ("#ffe8b5", "#d8a44f"),
                          disabled, REVIEW_TEXT, MUTED)

    def style_image(self, bitmap: PillowImage.Image, size: tuple[int, int]) -> ImageTk.PhotoImage:
        width, height = size
        resized = bitmap.resize((self.pixels(width), self.pixels(height)), PillowImage.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(resized, master=self)
        self.style_images.append(photo)
        return photo

    def style_timeline(self, style: ttk.Style) -> None:
        track = PillowImage.new("RGBA", (66, 66), PAPER)
        ImageDraw.Draw(track).rounded_rectangle((0, 27, 65, 38), radius=5, fill="#dedaf3")
        style.element_create("Timeline.trough", "image", self.style_image(track, (22, 22)),
                             border=(self.pixels(4), 0), sticky="ew")

        thumbs = []
        for color, ring in ((ACCENT, None), ("#6556dc", None), (ACCENT, "#c2b9f4"), (MUTED, None)):
            thumb = PillowImage.new("RGBA", (66, 66))
            draw = ImageDraw.Draw(thumb)
            if ring:
                draw.ellipse((2, 2, 63, 63), fill=ring)
            draw.ellipse((12, 12, 53, 53), fill=color)
            thumbs.append(self.style_image(thumb, (22, 22)))
        idle, hover, focused, disabled = thumbs
        style.element_create("Timeline.slider", "image", idle, ("disabled", disabled), ("focus", focused), ("active", hover))
        style.layout("Horizontal.TScale", [("Timeline.trough", {"sticky": "nswe", "children": [
            ("Timeline.slider", {"side": "left", "sticky": ""}),
        ]})])

    def style_button(
        self, style: ttk.Style, name: str, normal: tuple[str, str], active: tuple[str, str],
        disabled: tuple[str, str], foreground: str, disabled_text: str, *, surface: str = PAPER,
    ) -> None:
        images = []
        for fill, border in (normal, active, disabled, (normal[0], "#9181f0")):
            bitmap = PillowImage.new("RGBA", (96, 96))
            ImageDraw.Draw(bitmap).rounded_rectangle((0, 0, 95, 95), radius=24, fill=fill, outline=border, width=4)
            images.append(self.style_image(bitmap, (32, 32)))
        idle, hover, unavailable, focused = images
        element = f"{name}.background"
        style.element_create(element, "image", idle, ("disabled", unavailable), ("focus", focused), ("active", hover),
                             border=self.pixels(9), padding=0, sticky="nsew")
        style.layout(name, [(element, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]}),
        ]})])
        style.configure(name, background=surface)
        style.map(name, background=[("disabled", surface)], foreground=[("disabled", disabled_text), ("!disabled", foreground)])

    def build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        header = ttk.Frame(self, style="Header.TFrame", padding=(24, 13))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        logo = tk.Canvas(header, width=44, height=44, background=HEADER, highlightthickness=0)
        logo.create_oval(1, 1, 43, 43, fill=ACCENT, outline="#7868ea")
        draw_preview_icon(logo, 22, 22, photo=False, color=PAPER)
        logo.grid(row=0, column=0, rowspan=2, padx=(0, 12))
        ttk.Label(header, text="Document Scanner", style="Title.TLabel").grid(row=0, column=1, sticky="sw")
        ttk.Label(header, textvariable=self.source_name, style="Source.TLabel", width=1).grid(row=1, column=1, sticky="new")
        self.review_button = ttk.Button(header, style="Header.TButton", command=self.review_pdf_pages)
        self.review_button.grid(row=0, column=2, rowspan=2, padx=(12, 8))
        self.open_button = ttk.Button(header, text="Open file…", style="Header.TButton", command=self.open_file)
        self.open_button.grid(row=0, column=3, rowspan=2, padx=(0, 8))
        self.scan_button = ttk.Button(header, text="Scan document", style="HeaderPrimary.TButton", command=self.scan_or_cancel)
        self.scan_button.grid(row=0, column=4, rowspan=2)

        workspace = ttk.Frame(self, style="Workspace.TFrame", padding=(24, 18))
        workspace.grid(row=1, column=0, sticky="nsew")
        workspace.rowconfigure(1, weight=1)
        for column in (0, 1):
            workspace.columnconfigure(column, weight=1, uniform="preview")

        self.frame_controls = ttk.Frame(workspace, style="Panel.TFrame", padding=(12, 8), relief="solid", borderwidth=1)
        self.frame_controls.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        self.frame_controls.columnconfigure(1, weight=1)
        ttk.Label(self.frame_controls, text="Video frame", style="Section.TLabel").grid(row=0, column=0, padx=(0, 12))
        self.frame_slider = ttk.Scale(
            self.frame_controls, orient="horizontal", from_=1, to=1, variable=self.frame_position,
            command=lambda value: self.frame_request.set(str(round(float(value)))),
        )
        self.frame_slider.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self.frame_slider.bind("<ButtonRelease-1>", lambda _: self.open_frame())
        self.frame_slider.bind("<Return>", lambda _: self.open_frame())
        self.frame_entry = ttk.Entry(self.frame_controls, textvariable=self.frame_request, width=7)
        self.frame_entry.grid(row=0, column=2)
        self.frame_entry.bind("<Return>", lambda _: self.open_frame())
        ttk.Label(self.frame_controls, textvariable=self.frame_limit, style="Detail.TLabel").grid(row=0, column=3, padx=8)
        self.open_frame_button = ttk.Button(self.frame_controls, text="Open frame", command=self.open_frame)
        self.open_frame_button.grid(row=0, column=4)
        ttk.Separator(self.frame_controls, orient="vertical").grid(row=0, column=5, sticky="ns", padx=14, pady=4)
        ttk.Label(self.frame_controls, text="Check every").grid(row=0, column=6, padx=(0, 6))
        self.interval_picker = ttk.Combobox(self.frame_controls, textvariable=self.interval, values=(1, 3, 5, 10),
                                            width=3, state="readonly")
        self.interval_picker.grid(row=0, column=7)
        ttk.Label(self.frame_controls, text="frames").grid(row=0, column=8, padx=(6, 0))
        self.frame_controls.grid_remove()

        original, _ = self.make_card(workspace, 0, "Original", self.source_detail)
        self.original = ImagePreview(original, "Open a photo or video to begin.", is_source=True)
        self.original.grid(row=1, column=0, sticky="nsew")
        self.original.bind("<Button-1>", self.press_corner)
        self.original.bind("<B1-Motion>", self.move_corner)
        self.original.bind("<ButtonRelease-1>", self.release_corner)
        corner_actions = ttk.Frame(original, style="Surface.TFrame")
        corner_actions.grid(row=2, column=0, sticky="w", pady=(12, 0))
        self.corner_button = ttk.Button(corner_actions, text="Set corners…", command=self.toggle_corners)
        self.corner_button.pack(side="left", padx=(0, 8))
        self.reset_button = ttk.Button(corner_actions, text="Reset crop", command=self.reset_corners)
        self.reset_button.pack(side="left")

        output, output_heading = self.make_card(workspace, 1, "Scan preview", self.output_detail)
        self.mode_picker = ttk.Combobox(output_heading, textvariable=self.mode, values=tuple(MODES), width=16, state="readonly")
        self.mode_picker.grid(row=0, column=2, rowspan=2, sticky="e")
        ttk.Label(output_heading, text="Output", style="Detail.TLabel").grid(row=0, column=1, rowspan=2, padx=(6, 7))
        self.mode_picker.bind("<<ComboboxSelected>>", self.update_mode)
        self.output = ImagePreview(output, "Run a scan to see the corrected page.")
        self.output.grid(row=1, column=0, sticky="nsew")
        scan_actions = ttk.Frame(output, style="Surface.TFrame")
        scan_actions.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        self.rotate_button = ttk.Button(scan_actions, text="Rotate 90°", command=self.rotate_scan)
        self.rotate_button.pack(side="left", padx=(0, 6))
        self.add_page_button = ttk.Button(scan_actions, text="Add to PDF", command=self.add_pdf_page)
        self.add_page_button.pack(side="left")
        self.save_button = ttk.Button(scan_actions, text="Save scan…", style="Primary.TButton", command=self.save_scan)
        self.save_button.pack(side="right", padx=(6, 0))

        footer = ttk.Frame(self, style="Surface.TFrame", padding=(24, 7))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)
        footer.rowconfigure(0, minsize=32)
        self.status_icon = tk.Canvas(footer, width=12, height=12, background=PAPER, highlightthickness=0)
        self.status_dot = self.status_icon.create_oval(2, 2, 10, 10, fill=MUTED, outline="")
        self.status_icon.grid(row=0, column=0, padx=(0, 8))
        self.status_label = ttk.Label(footer, textvariable=self.status, style="Detail.TLabel", width=1)
        self.status_label.grid(row=0, column=1, sticky="ew")
        self.status_label.bind("<Configure>", lambda event: self.status_label.configure(wraplength=event.width))
        self.use_crop_button = ttk.Button(footer, text="Use this crop", style="Review.TButton", command=self.use_crop)
        self.use_crop_button.grid(row=0, column=2, padx=(12, 0))
        self.use_crop_button.grid_remove()
        self.progress = ttk.Progressbar(footer, length=110, mode="indeterminate")
        self.progress.grid(row=0, column=3, padx=(12, 0))
        self.progress.grid_remove()

    def make_card(self, parent: ttk.Frame, column: int, title: str, detail: tk.StringVar) -> tuple[ttk.Frame, ttk.Frame]:
        card = ttk.Frame(parent, style="Panel.TFrame", padding=12, relief="solid", borderwidth=1)
        card.grid(row=1, column=column, sticky="nsew", padx=(0, 7) if column == 0 else (7, 0))
        card.columnconfigure(0, weight=1)
        card.rowconfigure(1, weight=1)
        heading = ttk.Frame(card, style="Surface.TFrame")
        heading.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        heading.columnconfigure(0, weight=1)
        ttk.Label(heading, text=title, style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(heading, textvariable=detail, style="Detail.TLabel").grid(row=1, column=0, sticky="w")
        return card, heading

    def refresh_controls(self) -> None:
        ready = self.path is not None and not self.busy and self.drag is None
        picking = self.picking is not None
        can_cancel = self.cancel_event is not None and not self.cancel_event.is_set()
        self.open_button.configure(
            style="HeaderPrimary.TButton" if self.path is None else "Header.TButton",
            state="disabled" if self.busy or self.drag is not None else "normal",
        )
        self.scan_button.configure(
            text="Cancel scan" if self.cancel_event is not None else "Scan document",
            state="normal" if can_cancel or (ready and not picking) else "disabled",
        )
        has_preview = ready and not picking and self.output.image is not None and self.preview_mode == MODES[self.mode.get()]
        can_save = has_preview and self.crop_review is None
        self.save_button.configure(state="normal" if can_save else "disabled")
        self.rotate_button.configure(state="normal" if has_preview else "disabled")
        self.add_page_button.configure(state="normal" if can_save else "disabled")
        needs_review = has_preview and self.crop_review is not None
        if needs_review:
            self.use_crop_button.grid()
        else:
            self.use_crop_button.grid_remove()
        self.status_label.configure(style="Review.TLabel" if needs_review else "Detail.TLabel")
        self.status_icon.itemconfigure(self.status_dot, fill=REVIEW_TEXT if needs_review else ACCENT if self.busy or can_save else MUTED)
        self.review_button.configure(
            text=f"PDF pages ({len(self.pdf_pages)})",
            state="normal" if self.pdf_pages and not self.busy and not picking and self.drag is None else "disabled",
        )
        self.mode_picker.configure(state="disabled" if self.busy or picking or self.drag is not None else "readonly")
        self.interval_picker.configure(state="readonly" if ready and self.is_video else "disabled")
        can_seek = ready and self.is_video and not picking
        self.frame_slider.configure(state="normal" if can_seek and (self.frame_count or 0) > 1 else "disabled")
        self.frame_entry.configure(state="normal" if can_seek else "disabled")
        self.open_frame_button.configure(state="normal" if can_seek else "disabled")
        self.corner_button.configure(
            text="Cancel corners" if picking else "Set corners…",
            state="normal" if ready else "disabled",
        )
        self.reset_button.configure(state="normal" if ready and self.manual is not None and not picking else "disabled")
        self.original.configure(cursor="fleur" if self.drag is not None else "crosshair" if picking else "")

    def run_task(self, label: str, work: Callable[[], Result], done: Callable[[Result], None]) -> None:
        self.busy = True
        self.status.set(label)
        self.progress.grid()
        self.progress.start(12)
        self.refresh_controls()
        future: Future[Result] = Future()

        def run() -> None:
            try:
                future.set_result(work())
            except Exception as error:
                future.set_exception(error)

        def check() -> None:
            if not future.done():
                self.after(40, check)
                return
            cancel_event = self.cancel_event
            self.cancel_event = None
            self.busy = False
            self.progress.stop()
            self.progress.grid_remove()
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise ScanCancelled("Scan cancelled.")
                done(future.result())
            except ScanError as error:
                self.status.set(str(error))
            except Exception as error:
                self.status.set("Could not complete the operation.")
                messagebox.showerror("Document Scanner", str(error), parent=self)
            finally:
                self.refresh_controls()

        Thread(target=run, daemon=True).start()
        self.after(40, check)

    def open_file(self) -> None:
        if self.busy or self.drag is not None:
            return
        photos = tuple(f"*{suffix}" for suffix in PHOTO_SUFFIXES)
        videos = tuple(f"*{suffix}" for suffix in VIDEO_SUFFIXES)
        filename = filedialog.askopenfilename(
            parent=self, title="Open a photo or video",
            filetypes=(("Photos and videos", photos + videos), ("Photos", photos), ("Videos", videos), ("All files", "*")),
        )
        if not filename:
            return
        path = Path(filename)
        is_video = path.suffix.lower() in VIDEO_SUFFIXES

        def opened(preview: tuple[Image, int | None]) -> None:
            image, self.frame_count = preview
            self.path, self.is_video = path, is_video
            self.picking = self.manual = self.outline = None
            self.turns = 0
            self.source_name.set(path.name)
            if is_video:
                self.frame_slider.configure(to=self.frame_count or 1)
                self.frame_limit.set(f"of {self.frame_count}" if self.frame_count is not None else "")
                self.show_video_frame(image, 1)
                self.frame_controls.grid()
            else:
                self.frame_number = None
                self.frame_controls.grid_remove()
                self.source_detail.set(self.size_label(image))
                self.original.show(image)
            self.clear_output()
            self.status.set("Ready to scan video." if is_video else "Ready to scan photo.")

        self.run_task("Opening file…", lambda: load_preview(path, is_video), opened)

    def show_video_frame(self, image: Image, number: int, *, automatic: bool = False) -> None:
        self.frame_number = number
        self.frame_position.set(number)
        self.frame_request.set(str(number))
        self.original.show(image)
        self.source_detail.set(f"Selected frame {number}" if automatic else f"Frame {number}")

    def open_frame(self) -> None:
        if self.open_frame_button.instate(["disabled"]) or self.path is None:
            return
        try:
            requested = int(self.frame_request.get())
        except ValueError:
            self.status.set("Enter a whole frame number.")
            return
        if requested < 1 or (self.frame_count is not None and requested > self.frame_count):
            self.status.set(f"Enter a frame number from 1 to {self.frame_count}." if self.frame_count else "Enter frame 1 or higher.")
            return
        if requested == self.frame_number:
            if self.output.image is None:
                self.scan_current_frame(self.manual)
            return

        path = self.path

        def opened(image: Image) -> None:
            self.manual = self.outline = None
            self.clear_output()
            self.show_video_frame(image, requested)
            self.scan_current_frame(None)

        self.run_task(f"Opening frame {requested}…", lambda: read_video_frame(path, requested), opened)

    def scan_or_cancel(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status.set("Cancelling scan…")
            self.refresh_controls()
            return
        if self.busy or self.path is None or self.picking is not None or self.drag is not None:
            return
        if not self.is_video:
            self.scan_current_frame(self.manual)
            return

        path, interval = self.path, int(self.interval.get())
        mode, turns = MODES[self.mode.get()], self.turns
        cancel_event = Event()
        self.cancel_event = cancel_event

        def work() -> PreviewScan:
            selected = scan_video(path, interval, cancelled=cancel_event.is_set)
            straightened = straighten(selected.frame, selected.corners)
            return PreviewScan(
                selected.frame, selected.corners, straightened, render_scan(straightened, mode, turns), selected.frame_number,
                selected.review_reason,
            )

        self.run_task("Checking video frames…", work, lambda result: self.accept_scan(result, mode, None))

    def scan_current_frame(self, manual: Corners | None) -> None:
        image = self.original.image
        if image is None:
            return
        mode, turns = MODES[self.mode.get()], self.turns

        def work() -> PreviewScan:
            detection = PageDetection(manual) if manual is not None else find_page(image)
            if detection is None:
                raise ScanError("No page detected. Show all four corners or choose Set corners.")
            corners = detection.corners
            straightened = straighten(image, corners)
            return PreviewScan(
                image, corners, straightened, render_scan(straightened, mode, turns), review_reason=detection.review_reason,
            )

        self.run_task("Updating scan…", work, lambda result: self.accept_scan(result, mode, manual))

    def accept_scan(self, result: PreviewScan, mode: Mode, manual: Corners | None) -> None:
        if result.frame_number is not None:
            self.show_video_frame(result.frame, result.frame_number, automatic=True)
        self.manual = manual
        self.outline = result.corners
        self.crop_review = result.review_reason
        self.mark_crop()
        self.straightened = result.straightened
        self.show_output(result.output, mode)

    def press_corner(self, event: tk.Event) -> None:
        if self.busy or self.drag is not None:
            return
        if self.picking is not None:
            self.pick_corner(event)
        elif self.outline is not None:
            positions = [self.original.canvas_point(x, y) for x, y in self.outline]
            distance, index = min(
                ((event.x - x) ** 2 + (event.y - y) ** 2, i) for i, (x, y) in enumerate(positions)
            )
            if distance <= 13 ** 2:
                x, y = positions[index]
                self.drag = CornerDrag(index, (event.x - x, event.y - y))
                self.refresh_controls()

    def dragged_corners(self, event: tk.Event) -> Corners:
        corners = self.outline.copy()
        offset_x, offset_y = self.drag.offset
        corners[self.drag.index] = self.original.image_point(event.x - offset_x, event.y - offset_y, clamp=True)
        return corners

    def move_corner(self, event: tk.Event) -> None:
        if self.drag is not None:
            self.original.mark(self.dragged_corners(event), review=self.crop_review is not None)

    def release_corner(self, event: tk.Event) -> None:
        if self.drag is None:
            return
        corners = self.dragged_corners(event)
        self.drag = None
        self.mark_crop()
        self.refresh_controls()
        if (corners == self.outline).all():
            return
        try:
            manual = manual_corners(self.original.image, corners.ravel().tolist())
        except ScanError:
            self.status.set("Keep the handles in order around the edge of the page.")
            return
        self.scan_current_frame(manual)

    def toggle_corners(self) -> None:
        if self.busy or self.path is None:
            return
        if self.picking is None:
            self.picking = []
            self.original.mark([])
            self.status.set("Click the top left corner of the page.")
        else:
            self.picking = None
            self.mark_crop()
            if self.output.image is not None:
                self.show_crop_status()
            else:
                self.status.set("Ready to scan video." if self.is_video else "Ready to scan photo.")
        self.refresh_controls()

    def pick_corner(self, event: tk.Event) -> None:
        if self.busy or self.picking is None or self.original.image is None:
            return
        point = self.original.image_point(event.x, event.y)
        if point is None:
            return
        self.picking.append(point)
        self.original.mark(self.picking)
        if len(self.picking) < 4:
            self.status.set(f"Click the {CORNER_NAMES[len(self.picking)]} corner.")
            return
        coordinates = [value for corner in self.picking for value in corner]
        try:
            manual = manual_corners(self.original.image, coordinates)
        except ScanError:
            self.picking.clear()
            self.original.mark([])
            self.status.set("Pick four corners clockwise, starting again at the top left.")
            return
        self.picking = None
        self.mark_crop()
        self.scan_current_frame(manual)

    def reset_corners(self) -> None:
        self.scan_current_frame(None)

    def clear_output(self) -> None:
        self.straightened = self.preview_mode = None
        self.crop_review = None
        self.output_detail.set("")
        self.output.show(None)

    def update_mode(self, _event: tk.Event) -> None:
        if not self.busy and MODES[self.mode.get()] != self.preview_mode:
            self.update_preview(self.turns)

    def rotate_scan(self) -> None:
        self.update_preview((self.turns + 1) % len(ROTATIONS))

    def update_preview(self, turns: int) -> None:
        image, mode = self.straightened, MODES[self.mode.get()]
        if image is None:
            return

        def updated(output: Image) -> None:
            self.turns = turns
            self.show_output(output, mode)

        self.run_task("Updating preview…", lambda: render_scan(image, mode, turns), updated)

    def show_output(self, output: Image, mode: Mode) -> None:
        self.output.show(output)
        self.preview_mode = mode
        self.output_detail.set(self.size_label(output))
        self.show_crop_status()

    def mark_crop(self) -> None:
        self.original.mark(self.outline if self.outline is not None else [], review=self.crop_review is not None)

    def show_crop_status(self) -> None:
        if self.crop_review is None:
            self.status.set("Ready to save. Drag the handles on the original to adjust the crop.")
        else:
            self.status.set(f"Review crop. {self.crop_review} Drag the handles to adjust.")

    def use_crop(self) -> None:
        self.crop_review = None
        self.mark_crop()
        self.show_crop_status()
        self.refresh_controls()

    @staticmethod
    def size_label(image: Image) -> str:
        height, width = image.shape[:2]
        return f"{width} × {height} px"

    def save_scan(self) -> None:
        image = self.output.image
        if self.save_button.instate(["disabled"]) or image is None or self.path is None:
            return
        filename = filedialog.asksaveasfilename(
            parent=self, title="Save scan", initialdir=str(self.path.parent),
            initialfile=f"{self.path.stem}-scan", defaultextension=".png",
            filetypes=(("PNG image", "*.png"), ("JPEG image", ("*.jpg", "*.jpeg"))),
        )
        if not filename:
            return
        path = Path(filename)
        try:
            validate_output_path(self.path, path)
            write_image(path, image)
        except (ScanError, OSError, cv2.error) as error:
            messagebox.showerror("Could not save scan", str(error), parent=self)
        else:
            self.status.set(f"Saved {path.name}")

    def add_pdf_page(self) -> None:
        path, image = self.path, self.output.image
        if self.add_page_button.instate(["disabled"]) or path is None or image is None:
            return
        title = f"{path.name} · {self.source_detail.get()}" if self.is_video else path.name

        def added(page: PdfPage) -> None:
            self.pdf_pages.append(page)
            self.status.set(f"Added page {len(self.pdf_pages)}. Open PDF pages to review or export.")

        self.run_task("Adding page…", lambda: queue_page(path, title, image), added)

    def review_pdf_pages(self) -> None:
        if self.pdf_pages and self.review_button.instate(["!disabled"]):
            PageReview(self, self.pdf_pages, self.refresh_controls, self.save_pdf)

    def save_pdf(self, path: Path) -> None:
        pages = tuple(self.pdf_pages)
        self.run_task("Exporting PDF…", lambda: export_pdf(path, pages), lambda _: self.status.set(f"Saved {path.name}"))

    def close(self) -> None:
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.destroy()


if __name__ == "__main__":
    if sys.platform == "win32":
        from ctypes import windll

        # Tk 8.6 uses the Windows system DPI. Set it before creating the first window.
        windll.user32.SetProcessDPIAware()
    ScannerApp().mainloop()
