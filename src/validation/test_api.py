import os
import sys
from unittest.mock import patch

# Ensure the root of the project is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from fastapi.testclient import TestClient
from src.validation.api import app
from src.validation.extract_pipeline import ExtractError

client = TestClient(app)

def test_extract_documents_fixture():
    # Use mode=fixture to bypass the ML pipeline
    response = client.post(
        "/api/extract?mode=fixture",
        files={
            "commercial_invoice": ("invoice.pdf", b"mock content", "application/pdf"),
            "packing_list": ("packing.pdf", b"mock content", "application/pdf"),
            "bill_of_lading": ("bol.pdf", b"mock content", "application/pdf"),
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "extraction_id" in data
    assert "documents" in data

def test_extract_documents_live():
    # Test our live mock (which bypasses OCR but runs the pipeline return)
    response = client.post(
        "/api/extract",
        files={
            "commercial_invoice": ("invoice.pdf", b"mock content", "application/pdf"),
            "packing_list": ("packing.pdf", b"mock content", "application/pdf"),
            "bill_of_lading": ("bol.pdf", b"mock content", "application/pdf"),
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "extraction_id" in data
    assert "documents" in data
    assert data["documents"]["commercial_invoice"]["invoice_number"] == "IV-200114-1"
    assert data["documents"]["commercial_invoice"]["importer_name"] == "PT. INDOMAKMUR SUKSES MANDIRI"
    assert data["documents"]["commercial_invoice"]["total_value"] == 34224.0
    assert data["documents"]["bill_of_lading"]["bl_number"] == "CKCOSHA2031403"

def test_extract_documents_invalid_file_type():
    # Test invalid file type raises 400
    response = client.post(
        "/api/extract",
        files={
            "commercial_invoice": ("invoice.txt", b"mock content", "text/plain"),
            "packing_list": ("packing.pdf", b"mock content", "application/pdf"),
            "bill_of_lading": ("bol.pdf", b"mock content", "application/pdf"),
        }
    )
    assert response.status_code == 400
    data = response.json()
    assert data["error_code"] == "INVALID_FILE_TYPE"

def test_extract_documents_missing_field():
    # Test missing one of the required fields raises 400
    response = client.post(
        "/api/extract",
        files={
            "commercial_invoice": ("invoice.pdf", b"mock content", "application/pdf"),
            "bill_of_lading": ("bol.pdf", b"mock content", "application/pdf"),
        }
    )
    assert response.status_code == 400
    data = response.json()
    assert data["error_code"] == "MISSING_FIELD"

@patch("src.validation.api.run_pipeline")
def test_extract_documents_pipeline_generic_exception(mock_run):
    # Mock run_pipeline to raise a generic Exception to verify the TypeError is resolved
    mock_run.side_effect = RuntimeError("Something went wrong in the pipeline")
    
    response = client.post(
        "/api/extract",
        files={
            "commercial_invoice": ("invoice.pdf", b"mock content", "application/pdf"),
            "packing_list": ("packing.pdf", b"mock content", "application/pdf"),
            "bill_of_lading": ("bol.pdf", b"mock content", "application/pdf"),
        }
    )
    assert response.status_code == 500
    data = response.json()
    assert data["error_code"] == "OCR_PIPELINE_FAILURE"
    assert "Something went wrong in the pipeline" in data["message"]

@patch("src.validation.api.run_pipeline")
def test_extract_documents_pipeline_extract_error(mock_run):
    # Mock run_pipeline to raise an ExtractError
    mock_run.side_effect = ExtractError("PIPELINE_ERROR", "Pipeline failed specifically", status_code=422)
    
    response = client.post(
        "/api/extract",
        files={
            "commercial_invoice": ("invoice.pdf", b"mock content", "application/pdf"),
            "packing_list": ("packing.pdf", b"mock content", "application/pdf"),
            "bill_of_lading": ("bol.pdf", b"mock content", "application/pdf"),
        }
    )
    assert response.status_code == 422
    data = response.json()
    assert data["error_code"] == "PIPELINE_ERROR"
    assert data["message"] == "Pipeline failed specifically"

def main():
    print("Running API Unit Tests...")
    tests = [
        test_extract_documents_fixture,
        test_extract_documents_live,
        test_extract_documents_invalid_file_type,
        test_extract_documents_missing_field,
        test_extract_documents_pipeline_generic_exception,
        test_extract_documents_pipeline_extract_error,
    ]
    
    success = True
    for test in tests:
        test_name = test.__name__
        try:
            print(f"Running {test_name}... ", end="", flush=True)
            test()
            print("PASSED")
        except Exception as e:
            print("FAILED")
            import traceback
            traceback.print_exc()
            success = False
            
    if not success:
        sys.exit(1)
    print("All tests passed successfully!")

if __name__ == "__main__":
    main()
