from pathlib import Path
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

MODELS_DIR = Path(__file__).parent / "models"


def pack_fp16(src_name: str, dst_name: str) -> None:
    src_path = MODELS_DIR / src_name
    dst_path = MODELS_DIR / dst_name
    model = onnx.load(str(src_path), load_external_data=True)
    model_fp16 = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model_fp16, str(dst_path), save_as_external_data=False)

    # Remove old split files
    src_path.unlink(missing_ok=True)
    Path(str(src_path) + ".data").unlink(missing_ok=True)
    size_mb = dst_path.stat().st_size / (1024 * 1024)
    print(f"Saved {dst_name}: {size_mb:.2f} MB")


if __name__ == "__main__":
    pack_fp16("segformer_b2.onnx", "segformer_b2_fp16.onnx")
    pack_fp16("depth_anything_v2.onnx", "depth_anything_v2_fp16.onnx")