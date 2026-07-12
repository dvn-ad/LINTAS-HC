from pathlib import Path
import logging
import os

# Prevent infinite ioctl loop / allocation hangs on some GPUs
os.environ["FLAGS_allocator_strategy"] = "naive_best_fit"

logger = logging.getLogger(__name__)

import threading

try:
    from paddleocr import PaddleOCRVL
except ImportError:
    PaddleOCRVL = None


_pipeline_cache = {}
_rapid_ocr_instance = None
_lock = threading.Lock()


def run_paddleocr(source):
    # output_dir = Path("./output")
    # output_dir.mkdir(parents=True, exist_ok=True)

    # NVIDIA GPU
    # pipeline = PaddleOCRVL()
    # Kunlunxin XPU
    # pipeline = PaddleOCRVL(device="xpu")
    # Hygon DCU
    # pipeline = PaddleOCRVL(device="dcu")
    # MetaX GPU
    # pipeline = PaddleOCRVL(device="metax_gpu")
    # Apple Silicon
    # pipeline = PaddleOCRVL(device="cpu")
    # Huawei Ascend NPU 
    # Huawei Ascend NPU please refer to Chapter 3 for inference using PaddlePaddle + vLLM

    # pipeline = PaddleOCRVL(use_doc_orientation_classify=True) # Use use_doc_orientation_classify to enable/disable document orientation classification model
    # pipeline = PaddleOCRVL(use_doc_unwarping=True) # Use use_doc_unwarping to enable/disable document unwarping module
    # pipeline = PaddleOCRVL(use_layout_detection=False) # Use use_layout_detection to enable/disable layout analysis module

    if PaddleOCRVL is not None:
        try:
            # Check if PaddlePaddle itself is compiled with CUDA and has GPUs available
            use_gpu = False
            try:
                import paddle
                if paddle.is_compiled_with_cuda() and len(paddle.static.cuda_places()) > 0:
                    use_gpu = True
            except Exception:
                pass

            device = "gpu" if use_gpu else "cpu"
            global _pipeline_cache
            if device not in _pipeline_cache:
                logger.info(f"Initializing PaddleOCRVL on {device} (first time)...")
                _pipeline_cache[device] = PaddleOCRVL(
                    device=device,
                    use_doc_orientation_classify=True,
                    use_doc_unwarping=True,
                    use_layout_detection=False
                )

            pipeline = _pipeline_cache[device]
            output = pipeline.predict(source)
            for res in output:
                res.save_to_json(save_path='output/paddle.json')
            return output
        except Exception as e:
            logger.warning(f"PaddleOCRVL creation or prediction failed: {e}. Falling back to RapidOCR.")
            # Let the code fall through to the else (RapidOCR) block
    
    if True:  # Run the RapidOCR fallback if PaddleOCRVL was None or failed
        # Fallback to RapidOCR
        from rapidocr import RapidOCR, EngineType
        import json
        import os

        global _rapid_ocr_instance
        if _rapid_ocr_instance is None:
            with _lock:
                if _rapid_ocr_instance is None:
                    _rapid_ocr_instance = RapidOCR(params={
                        'Det.engine_type': EngineType.TORCH,
                        'Cls.engine_type': EngineType.TORCH,
                        'Rec.engine_type': EngineType.TORCH
                    })

        result = _rapid_ocr_instance(source)
        
        # Handle different RapidOCR version return types
        if isinstance(result, tuple) or isinstance(result, list):
            res_data = result[0]
        else:
            res_data = result

        boxes, txts, scores = None, None, None
        if hasattr(res_data, 'boxes'):
            boxes = res_data.boxes
            txts = res_data.txts
            scores = res_data.scores
        elif isinstance(res_data, dict):
            boxes = res_data.get('boxes')
            txts = res_data.get('txts')
            scores = res_data.get('scores')

        ocr_results = []
        if boxes is not None and txts is not None:
            # Check if scores is available, otherwise default to 1.0
            scores_list = scores if scores is not None else [1.0] * len(txts)
            for box, text, score in zip(boxes, txts, scores_list):
                # box can be [ [x1, y1], [x2, y2], [x3, y3], [x4, y4] ]
                try:
                    xs = [pt[0] for pt in box]
                    ys = [pt[1] for pt in box]
                    xmin = min(xs)
                    ymin = min(ys)
                    xmax = max(xs)
                    ymax = max(ys)
                    ocr_results.append({
                        "text": str(text),
                        "box": [float(xmin), float(ymin), float(xmax), float(ymax)],
                        "confidence": float(score)
                    })
                except Exception:
                    # Fallback for alternative box formats
                    ocr_results.append({
                        "text": str(text),
                        "box": [0.0, 0.0, 0.0, 0.0],
                        "confidence": float(score)
                    })

        os.makedirs('output', exist_ok=True)
        with open('output/paddle.json', 'w') as f:
            json.dump(ocr_results, f, indent=2)
        return ocr_results