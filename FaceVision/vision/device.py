"""Windows 下按 DXGI 顺序定位 NVIDIA 显卡。可用环境变量覆盖。"""
import ctypes as ct
import os
import sys
import uuid


def nvidia_id():
    if sys.platform != "win32":
        return None
    # IDXGIFactory::EnumAdapters 和 IDXGIAdapter::GetDesc。
    ptr = ct.c_void_p

    def method(obj, index, *types):
        table = ct.cast(obj, ct.POINTER(ct.POINTER(ptr))).contents
        return ct.WINFUNCTYPE(ct.c_long, ptr, *types)(table[index])

    factory = ptr()
    guid = uuid.UUID("7b7166ec-21c7-44ae-b21a-c9ae321ae369").bytes_le
    if ct.WinDLL("dxgi.dll").CreateDXGIFactory(guid, ct.byref(factory)) != 0:
        return None
    try:
        enum = method(factory, 7, ct.c_uint, ct.POINTER(ptr))
        for idx in range(32):
            adapter = ptr()
            if enum(factory, idx, ct.byref(adapter)) != 0:
                break
            try:
                desc = ct.create_string_buffer(512)
                if method(adapter, 8, ptr)(adapter, desc) == 0:
                    name = ct.wstring_at(desc)
                    if "NVIDIA" in name.upper():
                        return idx
            finally:
                method(adapter, 2)(adapter)
    finally:
        method(factory, 2)(factory)
    return None


def runtime(data):
    requested = os.getenv("FACEVISION_DEVICE", "auto").lower()
    if requested == "opencv":
        return None, "OpenCV CPU"
    try:
        import onnxruntime as ort
    except ImportError:
        return None, "OpenCV CPU"
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if requested != "cpu" and "DmlExecutionProvider" in ort.get_available_providers():
        try:
            idx = nvidia_id() if requested == "auto" else int(requested)
            if idx is not None:
                providers.insert(0, ("DmlExecutionProvider", {"device_id":str(idx)}))
        except (ValueError, OSError, AttributeError):
            pass
    try:
        session = ort.InferenceSession(data, options, providers=providers)
        if "DmlExecutionProvider" in session.get_providers():
            return session, f"DirectML GPU {idx}"
        return session, "ONNX CPU"
    except Exception as e:
        print(f"ONNX Runtime 启动失败，改用 OpenCV CPU：{e}")
        return None, "OpenCV CPU"
