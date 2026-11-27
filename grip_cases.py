"""Touchscreen button for collecting grip test cases with the Orbbec Gemini 336L.

    DISPLAY=:0 .venv/bin/python grip_cases.py

Fullscreen window: on the left the live colour image (cropped to the belt), on the right the grips
planned for the last picture. **Take picture** saves the last DEPTH_FRAMES aligned depth frames
(per-pixel median) and the newest colour frame into grip_runs/cases/<time>/ (grip3d.py's case
format: colour.png, depth_mm.npy, camera.json), then runs grip3d.plan on it (grips.png,
grips_topdown.png, grips.json, summary.txt). The belt must stand still: the depth is a median over
~0.7 s. **Empty belt** (clear and stop the belt first) records grip3d.REF_FRAMES new depth frames as
the empty-belt reference in grip_runs/belt_refs/<time>/; every later case names the newest one in
belt_ref.txt and is planned against it. Retake it whenever the camera moved.
Quit closes it (the camera is free again). Needs the camera free: close OrbbecViewer first.
"""

import collections
import datetime
import queue
import threading
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

import grip3d

CASES = Path(__file__).resolve().parent / "grip_runs" / "cases"
DEPTH_FRAMES = 10    # depth frames in the median (15 fps -> ~0.7 s)
BELT_PAD_PX = 60     # shown on each side of the belt (colour pixels)
PANEL_W = 530        # each image panel's width on the 1080 px wide screen


def belt_columns(colour: np.ndarray) -> tuple[int, int]:
    """Columns of the colour image to show: where the blue belt is (>30 % of a column), padded."""
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 1] > 120)
    cols = np.nonzero(blue.mean(axis=0) > 0.3)[0]
    if len(cols) < 50:
        return 0, colour.shape[1]
    return max(0, int(cols[0]) - BELT_PAD_PX), min(colour.shape[1], int(cols[-1]) + BELT_PAD_PX)


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("grip cases")
        self.root.configure(bg="black")
        self.root.attributes("-fullscreen", True)
        self.lock = threading.Lock()
        self.colour = None
        self.depths = collections.deque(maxlen=DEPTH_FRAMES)
        self.crop = None
        self.predict = None
        self.busy = False
        self.collect = None   # list while recording reference frames
        self.stop = threading.Event()
        self.ui = queue.Queue()   # callables to run on the Tk thread

        top = tk.Frame(self.root, bg="black")
        top.pack(fill="x")
        self.status = tk.Label(top, text="starting camera ...", fg="white", bg="black", font=("DejaVu Sans", 20),
                               anchor="w", justify="left", wraplength=880)
        self.status.pack(side="left", padx=10, pady=10, fill="x", expand=True)
        tk.Button(top, text="Quit", font=("DejaVu Sans", 20), command=self.quit).pack(side="right", padx=10, pady=10)
        self.ref_button = tk.Button(top, text="Empty belt", font=("DejaVu Sans", 20), command=self.empty_belt)
        self.ref_button.pack(side="right", padx=10, pady=10)
        images = tk.Frame(self.root, bg="black")
        images.pack()
        self.live = tk.Label(images, bg="black")
        self.live.pack(side="left", padx=5)
        self.blank = ImageTk.PhotoImage(Image.new("RGB", (PANEL_W, 1000), (25, 25, 25)))
        self.result = tk.Label(images, bg="black", fg="white", font=("DejaVu Sans", 18), text="no picture yet",
                               image=self.blank, compound="center")
        self.result.pack(side="left", padx=5)
        self.button = tk.Button(self.root, text="Take picture", font=("DejaVu Sans", 40, "bold"), height=2,
                                bg="#2a7", fg="white", activebackground="#3b8", command=self.take)
        self.button.pack(fill="x", padx=20, pady=15)
        self.summary = tk.Label(self.root, text="", fg="white", bg="black", font=("DejaVu Sans Mono", 15),
                                anchor="nw", justify="left", wraplength=1040)
        self.summary.pack(fill="both", expand=True, padx=10)

        threading.Thread(target=self.camera_loop, daemon=True).start()
        threading.Thread(target=self.load_model, daemon=True).start()
        self.root.after(100, self.tick)

    def camera_loop(self):
        try:
            pipe, align, self.cam = grip3d.open_camera()
        except Exception as e:
            self.ui.put(lambda: self.status.config(text=f"camera failed: {e}\n(close OrbbecViewer or other camera programs)"))
            return
        self.ui.put(lambda: self.status.config(text="camera on; loading the detector ..." if self.predict is None else "ready"))
        try:
            while not self.stop.is_set():
                pair = grip3d.read_pair(pipe, align)
                if pair is None:
                    continue
                with self.lock:
                    self.colour = pair[0]
                    self.depths.append(pair[1])
                    if self.collect is not None:
                        self.collect.append(pair[1])
                    if self.crop is None:
                        self.crop = belt_columns(pair[0])
        finally:
            pipe.stop()

    def load_model(self):
        import live
        try:
            self.outline = grip3d.load_outliner()
            self.predict = live.load_rfdetr(sam=False)[0]
            ref = grip3d.latest_reference()
            hint = f"belt reference {ref.name}" if ref else "NO empty-belt reference yet: clear the belt, press Empty belt"
            self.ui.put(lambda: self.status.config(text=f"ready ({hint}): arrange the belt (stopped), then Take picture"))
        except Exception as e:
            self.ui.put(lambda: self.status.config(text=f"detector failed to load: {e}"))

    def panel(self, bgr: np.ndarray) -> ImageTk.PhotoImage:
        x0, x1 = self.crop or (0, bgr.shape[1])
        img = bgr[:, x0:x1]
        scale = PANEL_W / img.shape[1]
        img = cv2.resize(img, (PANEL_W, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))

    def tick(self):
        while not self.ui.empty():
            self.ui.get()()
        with self.lock:
            colour = None if self.colour is None else self.colour.copy()
        if colour is not None:
            self.live_img = self.panel(colour)
            self.live.config(image=self.live_img)
        self.root.after(100, self.tick)

    def take(self):
        if self.busy:
            return
        with self.lock:
            if self.colour is None or len(self.depths) < DEPTH_FRAMES:
                self.status.config(text="no camera frames yet")
                return
            colour, depths = self.colour.copy(), list(self.depths)
        self.busy = True
        self.button.config(text="Working ...", bg="#777")
        folder = CASES / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        threading.Thread(target=self.work, args=(folder, colour, depths), daemon=True).start()

    def work(self, folder, colour, depths):
        try:
            depth = grip3d.save_case(folder, colour, depths, self.cam)
            self.ui.put(lambda: self.status.config(text=f"saved {folder.name} (depth {(depth > 0).mean():.0%}); planning grips ..."))
            while self.predict is None and not self.stop.is_set():
                self.stop.wait(0.5)
            lines = grip3d.plan(folder, self.predict, self.outline)
            shown = cv2.imread(str(folder / "grips.png"))

            def show():
                self.result_img = self.panel(shown)
                self.result.config(image=self.result_img, text="")
                self.summary.config(text="\n".join(lines))
                self.status.config(text=f"{folder.name}: done (saved in grip_runs/cases/)")
            self.ui.put(show)
        except Exception as e:
            err = f"{folder.name}: failed: {e}"
            self.ui.put(lambda: self.status.config(text=err))
        finally:
            def ready():
                self.busy = False
                self.button.config(text="Take picture", bg="#2a7")
            self.ui.put(ready)

    def empty_belt(self):
        if self.busy:
            return
        self.busy = True
        self.ref_button.config(text="Recording ...")
        threading.Thread(target=self.record_reference, daemon=True).start()

    def record_reference(self):
        folder = grip3d.REFS / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        try:
            with self.lock:
                self.collect = []
            while not self.stop.is_set():
                with self.lock:
                    if len(self.collect) >= grip3d.REF_FRAMES:
                        depths, colour, self.collect = self.collect, self.colour.copy(), None
                        break
                self.stop.wait(0.1)
            else:
                return
            info = grip3d.make_reference(folder, colour, depths, self.cam)
            text = (f"belt reference {folder.name}: {info['distance_mm']:.0f} mm away, depth on {info['belt_valid']:.0%} "
                    f"of the belt, off the plane {info['off_plane_p1_p99_mm']} mm, after the camera correction "
                    f"{info['off_bowl_p1_p99_mm']} mm (1-99 %), {info['above_obj_ref_pct']} % of the empty belt "
                    f"above {grip3d.OBJ_REF_MM} mm")
            self.ui.put(lambda: (self.summary.config(text=text), self.status.config(text="empty-belt reference saved")))
        except Exception as e:
            err = f"reference failed: {e}"
            self.ui.put(lambda: self.status.config(text=err))
        finally:
            with self.lock:
                self.collect = None

            def ready():
                self.busy = False
                self.ref_button.config(text="Empty belt")
            self.ui.put(ready)

    def quit(self):
        self.stop.set()
        self.root.after(300, self.root.destroy)


if __name__ == "__main__":
    App().root.mainloop()
