# SPDX-License-Identifier: GPL-3.0-or-later
"""
LcdAm01s —— turing-smart-screen-python 的 Ayaneo AM01S 副屏后端。

通过外部包 am01_dash 独占 /dev/dri/card0（ms912x 内核驱动 + udev 隔离），
把 turing 框架渲染出来的每一帧 PIL Image 直接 modeset + flip 到副屏。

设计要点 - 帧节流：
  turing 框架的每个 stat 单独调用 DisplayPILImage()，一帧画面可能触发
  10+ 次调用。如果每次都真推到 USB，ms912x 端点会过载导致花屏/掉线。
  本类维护一个"待 commit 标志"，由后台线程按固定 FPS 真正 commit。

需要先把 am01_dash 包加入 PYTHONPATH 或安装它：
    export PYTHONPATH=/path/to/am01_dash:$PYTHONPATH
"""
import atexit
import os
import signal
import sys
import threading
import time

from library.lcd.lcd_comm import *

# am01_dash 包，独占 DRM 设备
try:
    from am01_dash import DrmDevice, Surface
except ImportError as e:
    raise ImportError(
        "am01_dash 包没找到。请确认 PYTHONPATH 包含 "
        "/home/garrod/Projects/am01_screen/am01_dash"
    ) from e


# 真正推帧到 USB 的最高频率。
# USB 2.0 整屏推送的理论上限挺高，实际由 ms912x 芯片处理速度决定。
# 60fps 留给原生 60fps 视频；30fps 视频不会因此变快。
MAX_COMMIT_FPS = 60
MIN_COMMIT_INTERVAL = 1.0 / MAX_COMMIT_FPS


class LcdAm01s(LcdComm):
    """
    AM01S 副屏后端，960x400 横屏。

    com_port / display_width / display_height 参数兼容 LcdComm 签名，
    但实际值固定由 DRM modeset 决定（不可配置）。
    """

    DRM_PATH = "/dev/dri/card0"

    def __init__(self, com_port: str = "AUTO",
                 display_width: int = 400, display_height: int = 960,
                 update_queue: Optional[queue.Queue] = None):
        """
        自适应等比缩放策略：
          turing 按主题 native 尺寸（display_width × display_height，竖屏存储约定）
          画到 self.screen_image，commit 时再等比缩放 + 居中 + 黑边补全 → 推到
          物理 960×400 副屏。
          这样可以兼容 turing 自带的所有主题（480×320 / 800×480 / 320×480 ...）
          而不会因为坐标越界 crash。
        """
        # 行业惯例：display_width = 短边（竖屏存储）；如果传反就 swap
        if display_width > display_height:
            display_width, display_height = display_height, display_width

        LcdComm.__init__(self, com_port, display_width, display_height, update_queue)

        # 打开 DRM + 取 master + modeset
        self.drm = DrmDevice(self.DRM_PATH)
        self.drm.open()
        try:
            self.drm.modeset()
        except Exception:
            self.drm.close()
            raise

        # 硬件物理尺寸（横屏）
        self.hw_w = self.drm.width   # 960
        self.hw_h = self.drm.height  # 400

        # turing 框架画布尺寸 = 主题 native（已经按竖屏存了）
        # orientation 由 SetOrientation 触发；默认按竖屏跑
        self.orientation = Orientation.PORTRAIT

        # 创建 Surface 并先黑屏一次
        self.surface = Surface(self.drm)
        self.surface.clear((0, 0, 0))
        self.surface.commit()

        # turing 框架用 screen_image 作为完整画布（RGB 模式，主题 native 尺寸）
        self.screen_image = Image.new(
            "RGB", (self.get_width(), self.get_height()), (0, 0, 0)
        )

        # 帧节流：DisplayPILImage 只 mark dirty，由后台线程真正 commit。
        # 避免 turing 同一帧的 10+ 次 stat 调用打爆 USB 端点导致花屏/掉线。
        self._dirty = False
        self._last_commit_t = 0.0
        self._commit_lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._commit_thread = threading.Thread(
            target=self._commit_loop, name="LcdAm01s-commit", daemon=True
        )
        self._commit_thread.start()

        # 进程异常退出时也要释放 DRM master，否则后续启动会被锁死
        atexit.register(self._atexit_cleanup)

        # 任何线程里出 unhandled exception → 直接退出整个进程
        # (turing 把每个 stat 放在 Timer 线程里，默认线程崩了主进程不死，
        #  导致 DRM master 一直被占。AM01S 后端我们不能容忍这种泄漏)
        def _kill_on_thread_error(args):
            logger.error("线程崩溃 %s: %s\n%s", args.thread.name if args.thread else "?",
                         args.exc_value, "".join(__import__('traceback').format_exception(
                             args.exc_type, args.exc_value, args.exc_traceback)))
            # 触发主线程清理 + 退出
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except Exception:
                pass
        threading.excepthook = _kill_on_thread_error

        logger.info(
            "LcdAm01s 已初始化 (display_w=%d display_h=%d, get_w=%d get_h=%d) on %s",
            self.display_width, self.display_height,
            self.get_width(), self.get_height(), self.DRM_PATH
        )

    def __del__(self):
        try:
            self.closeSerial()
        except Exception:
            pass

    @staticmethod
    def auto_detect_com_port() -> Optional[str]:
        # 永远走 DRM_PATH，无需"自动检测 COM port"
        return None

    def closeSerial(self):
        # 1) 停止 commit 线程
        if hasattr(self, "_stop_flag"):
            self._stop_flag.set()
            if hasattr(self, "_commit_thread") and self._commit_thread.is_alive():
                self._commit_thread.join(timeout=2.0)
        # 2) 黑屏 + 释放 DRM
        if hasattr(self, "drm") and self.drm and self.drm.fd >= 0:
            try:
                self.surface.clear((0, 0, 0))
                self.surface.commit()
            except Exception:
                pass
            self.drm.close()

    def _atexit_cleanup(self):
        """进程异常退出时的兜底清理，避免下一次启动拿不到 DRM master。"""
        try:
            self.closeSerial()
        except Exception:
            pass

    # ---- LcdComm 抽象方法 (这块硬件大多没意义，做空实现) ----
    def InitializeComm(self):
        pass

    def Reset(self):
        # 清屏
        with self.update_queue_mutex:
            self.screen_image = Image.new(
                "RGB", (self.get_width(), self.get_height()), (0, 0, 0)
            )
            self._push_to_drm()

    def Clear(self):
        self.Reset()

    def ScreenOff(self):
        # 简单实现：填黑
        self.Reset()

    def ScreenOn(self):
        pass  # 已经是开的

    def SetBrightness(self, level: int = 25):
        # ms912x 没有亮度控制（面板自己管），忽略
        pass

    def SetBackplateLedColor(self, led_color: Tuple[int, int, int] = (255, 255, 255)):
        pass  # 无 LED

    def SetOrientation(self, orientation: Orientation = Orientation.LANDSCAPE):
        # 接受主题指定的任何 orientation。物理屏永远是 960×400 横屏，
        # commit 时会把任意比例的 native canvas 等比缩放 + 居中铺到上面。
        self.orientation = orientation
        with self.update_queue_mutex:
            self.screen_image = Image.new(
                "RGB", (self.get_width(), self.get_height()), (0, 0, 0)
            )
            self._dirty = True

    # ---- 真正的画面输出 ----
    def DisplayPILImage(
            self,
            image: Image.Image,
            x: int = 0, y: int = 0,
            image_width: int = 0,
            image_height: int = 0
    ):
        # 沿用 LcdSimulated 的 crop 逻辑
        if not image_height:
            image_height = image.size[1]
        if not image_width:
            image_width = image.size[0]
        if image.size[1] > self.get_height():
            image_height = self.get_height()
        if image.size[0] > self.get_width():
            image_width = self.get_width()
        if image_width != image.size[0] or image_height != image.size[1]:
            image = image.crop((0, 0, image_width, image_height))

        assert x <= self.get_width(),  'Image X coordinate must be <= display width'
        assert y <= self.get_height(), 'Image Y coordinate must be <= display height'
        assert image_height > 0, 'Image height must be > 0'
        assert image_width > 0,  'Image width must be > 0'

        with self.update_queue_mutex:
            self.screen_image.paste(image, (x, y))
            self._push_to_drm()

    def _push_to_drm(self):
        """标记需要推帧，不立即推。由 _commit_loop 节流后真正推到 USB。"""
        self._dirty = True

    def _fit_to_hw(self, src: Image.Image) -> Image.Image:
        """
        把 turing 渲染的"主题 native 尺寸"画面等比缩放后居中铺到
        硬件物理尺寸 (hw_w × hw_h = 960×400) 上，四周补黑边。
        """
        sw, sh = src.size
        if (sw, sh) == (self.hw_w, self.hw_h):
            return src  # 完美匹配

        # 等比缩放
        scale = min(self.hw_w / sw, self.hw_h / sh)
        new_w = max(1, int(sw * scale))
        new_h = max(1, int(sh * scale))
        scaled = src.resize((new_w, new_h), Image.LANCZOS)

        # 居中铺到 960×400 黑底
        out = Image.new("RGB", (self.hw_w, self.hw_h), (0, 0, 0))
        ox = (self.hw_w - new_w) // 2
        oy = (self.hw_h - new_h) // 2
        out.paste(scaled, (ox, oy))
        return out

    def _commit_loop(self):
        """
        后台线程：以 MAX_COMMIT_FPS 为上限合并推帧。
        在 dirty 标志被置位时才推；推帧本身要持锁，避免与 closeSerial 竞争。
        """
        while not self._stop_flag.is_set():
            time.sleep(MIN_COMMIT_INTERVAL)
            if not self._dirty:
                continue
            if self.drm is None or self.drm.fd < 0:
                continue
            with self._commit_lock:
                self._dirty = False
                try:
                    snapshot = self.screen_image.copy()
                    # 关键：把 native 尺寸缩放/居中到硬件物理尺寸
                    final = self._fit_to_hw(snapshot)
                    self.surface.image = final
                    self.surface.commit()
                    self._last_commit_t = time.monotonic()
                except Exception as e:
                    logger.warning("LcdAm01s commit 失败: %s", e)
