import threading
from docling.document_converter import DocumentConverter
import json

_converter_instance = None
_lock = threading.Lock()

def run_docling(source):
    global _converter_instance
    if _converter_instance is None:
        with _lock:
            if _converter_instance is None:
                _converter_instance = DocumentConverter()
    result = _converter_instance.convert(source)
    

    # return result.document.export_to_markdown()  # output: "## Docling Technical Report[...]"
    return json.dumps(result.document.export_to_dict())  # output: "## Docling Technical Report[...]"
