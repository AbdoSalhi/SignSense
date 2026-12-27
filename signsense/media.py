"""Capture helpers: camera decoding continually replaces a single recent frame."""
import threading
import time
import cv2


class LatestCamera:
    def __init__(self,index):
        self.capture=cv2.VideoCapture(index,cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            self.capture.release(); raise RuntimeError(f"Camera {index} unavailable; check permissions or another app")
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE,1)
        self.lock=threading.Lock(); self.event=threading.Event()
        self.frame=None; self.error=None; self.sequence=0
        self.thread=threading.Thread(target=self._read,daemon=True); self.thread.start()

    def _read(self):
        try:
            failures=0
            while not self.event.is_set():
                ok,frame=self.capture.read()
                if not ok:
                    failures+=1
                    if failures>=10: raise RuntimeError("Camera disconnected or unreadable")
                    self.event.wait(.05); continue
                failures=0
                with self.lock:
                    self.frame=frame; self.sequence+=1
        except Exception as exc: self.error=exc
        finally: self.capture.release()

    def read(self,last_sequence=-1,stop=None):
        began=time.monotonic()
        while not self.event.is_set() and not (stop and stop.is_set()):
            if self.error: raise self.error
            with self.lock:
                if self.frame is not None and self.sequence!=last_sequence:
                    return self.frame.copy(),self.sequence
            if time.monotonic()-began>5: raise RuntimeError("Camera frame timeout")
            self.event.wait(.005)
        return None,last_sequence

    def release(self):
        self.event.set(); self.thread.join(timeout=1.)
        if self.thread.is_alive():
            # Some Windows camera drivers block read; release to unblock before final join.
            self.capture.release(); self.thread.join(timeout=1.)


def video_writer(path,fps,width,height):
    if not 1<=fps<=240: fps=25.
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(width,height))
    if not writer.isOpened():
        writer.release(); raise RuntimeError(f"Cannot create video: {path}")
    return writer
