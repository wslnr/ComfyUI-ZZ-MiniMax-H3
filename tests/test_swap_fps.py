import importlib.util
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _load_mod():
    """按「伪包」方式加载 nodes_character_swap（跳过 __init__ 的服务器路由）。"""
    try:
        import importlib
        import types
        sys.path.insert(0, r"Z:\AI_work\ComfyUI")
        import folder_paths  # noqa: F401
    except Exception:
        return None
    import importlib
    import types
    if "jzlswap" not in sys.modules:
        pkg = types.ModuleType("jzlswap")
        pkg.__path__ = [_ROOT]
        sys.modules["jzlswap"] = pkg
    try:
        return importlib.import_module("jzlswap.nodes_character_swap")
    except Exception:
        return None


_MOD = _load_mod()


@unittest.skipIf(_MOD is None or torch is None, "需要 ComfyUI 环境才能加载 nodes_character_swap")
class SourceFpsTest(unittest.TestCase):
    """验证源 FPS 解析、帧数保留与音频切片使用同一时间轴。"""

    @staticmethod
    def _aud(sec, sr=32000):
        return {"waveform": torch.zeros(1, 2, int(sec * sr)), "sample_rate": sr}

    def test_explicit_fps_takes_precedence(self):
        fps, dur = _MOD._detect_source_fps(300, self._aud(10.0), requested_fps=29.97)
        self.assertAlmostEqual(fps, 29.97, places=3)
        self.assertAlmostEqual(dur, 10.0, places=3)

    def test_infer_fps_from_matching_audio(self):
        for frames, sec, want in ((120, 10.0, 12.0), (240, 10.0, 24.0),
                                  (300, 10.0, 30.0), (240, 8.0, 30.0)):
            fps, dur = _MOD._detect_source_fps(frames, self._aud(sec))
            self.assertAlmostEqual(fps, want, places=3)
            self.assertAlmostEqual(dur, sec, places=3)

    def test_fallback_without_audio_or_explicit_fps(self):
        fps, dur = _MOD._detect_source_fps(120, None)
        self.assertEqual(fps, 24.0)
        self.assertIsNone(dur)

    def test_audio_slice_uses_source_fps(self):
        audio = self._aud(10.0)
        one_second = _MOD._slice_audio(audio, 30, 30, fps=30.0)
        self.assertEqual(int(one_second["waveform"].shape[-1]), 32000)

    def test_segment_length_uses_requested_fps_and_grid(self):
        frames = _MOD._resolve_length(10.0, fps=30.0)
        self.assertEqual(frames % 17, 5)
        self.assertGreaterEqual(frames, 300)


if __name__ == "__main__":
    unittest.main()
