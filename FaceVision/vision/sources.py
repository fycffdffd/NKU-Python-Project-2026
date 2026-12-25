"""相机和文件共用帧迭代器。只有显式传入相机索引时才请求摄像头。"""
from contextlib import contextmanager
import sys
import time
import math

import cv2
import numpy as np


def read_image(path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"图片解码失败：{path}")
    return frame


@contextmanager
def open_stream(source):
    camera = isinstance(source, int)
    choices = ([cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
               if camera and sys.platform == "win32" else [cv2.CAP_ANY])
    for backend in choices:
        cap = cv2.VideoCapture(source if camera else str(source), backend)
        try:
            if not cap.isOpened():
                continue
            if camera:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, first = cap.read()
            if not ok or first is None:
                continue
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or not 1 <= fps <= 240:
                fps = 30.
            yield _frames(cap, first, camera, fps), fps
            return
        finally:
            cap.release()
    raise OSError("摄像头没有返回画面，请检查隐私权限、占用和设备编号。" if camera else
                  f"无法解码视频，请检查文件与编码：{source}")


def _frames(cap, frame, camera, fps):
    started = time.monotonic()
    last = -1
    index = 0
    while True:
        if camera:
            stamp = int((time.monotonic()-started)*1000)
        else:
            pos = cap.get(cv2.CAP_PROP_POS_MSEC)
            stamp = round(pos) if math.isfinite(pos) and pos > last else round(1000*index/fps)
        last = max(stamp, last+1)
        yield last, frame
        index += 1
        for _ in range(5 if camera else 1):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            if not camera:
                return
            time.sleep(.03)
        else:
            raise OSError("连续 5 次读取失败，请检查摄像头连接。")
