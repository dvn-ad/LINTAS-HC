# AI-Powered Customs Declaration Automation Platform

This project automates the extraction and validation of Indonesian customs workflows. It combines PaddleOCR, Docling, LayoutLMv3, TableTransformer, and Ollama for extracting text from trade documents (Commercial Invoice, Packing List, Bill of Lading) and pipes it into an **Explainable ML Validation Intelligence Layer** to predict CEISA rejection risks based on Permendag rules.

---

## Repository Layout

| Part | Location | Owner / Role |
| :--- | :--- | :--- |
| **Frontend** (Next.js dashboard) | `dashboard/` — see [`dashboard/README.md`](dashboard/README.md) | Frontend Client UI |
| **Backend API / Routing** | [`src/validation/api.py`](file:///D:/LINTAS-HC/src/validation/api.py) | FastAPI Validation Server |
| **Validation Layer** | [`src/validation/`](file:///D:/LINTAS-HC/src/validation/) | XGBoost Model, Rule Engine, Cross-Doc Validator |
| **OCR / ML Pipeline** | [`src/module/`](file:///D:/LINTAS-HC/src/module/) | Docling, PaddleOCR, LayoutLMv3, TableTransformer, Ollama |

The frontend dashboard communicates with the backend validation server through a single unified contract defined in `docs/API_CONTRACT.md`.

---

## Prerequisites & Setup

### 1. Requirements
* Python 3.11+
* Running [Ollama](https://ollama.com/) instance (with `qwen3.5:9b` or `qwen3.5:2b` loaded)

### 2. Manual Installation
Create and activate a virtual environment, then install the dependencies:

```bash
# Create and activate a virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# Install all required dependencies
pip install -r requirements.txt
```

### 3. Model Training
Generate the synthetic customs dataset and train the XGBoost risk classifier model before running the application:

```bash
# Train the XGBoost risk model
python src/validation/train_model.py
```
*(This saves the trained model to `src/validation/xgboost_risk_model.json`).*

---

## Running the Platform

### Running the FastAPI Server
To start the backend validation engine REST API on port `8000`:

```bash
uvicorn src.validation.api:app --host 0.0.0.0 --port 8000
```
Visit **http://localhost:8000/docs** to interact with the Swagger UI and test endpoints directly.

### Running the Engine Test Suite
To execute a validation check using a mock payload simulating OCR output and print the risk scoring & SHAP predictions:

```bash
python src/validation/test_engine.py
```

---

## API Endpoints & Contract

### 1. Document Extraction (`POST /api/extract`)
Uploads the `commercial_invoice`, `packing_list`, and `bill_of_lading` files (PDF, PNG, or JPG) to execute the end-to-end extraction pipeline:
* **OCR (PaddleOCR/RapidOCR):** Extracts text tokens and bounding boxes.
* **Layout Parsing (LayoutLMv3):** Labels semantic regions (Headers, Totals, Line Items).
* **Table Extraction (TableTransformer):** Extracts structured table rows.
* **Semantic Structuring (Ollama):** Maps layout context into Pydantic models.
* **Confidence Engine:** Computes OCR field confidence levels.

### 2. Document Validation (`POST /api/validate`)
Runs the structured validation checks on the extracted documents:
* **Permendag Rule Engine:** Evaluates mandatory fields and HS Code restrictions.
* **Cross-Document Consistency:** Compares weights and quantities across files.
* **XGBoost Risk Scorer:** Predicts the probability of CEISA rejection.
* **SHAP Explainer:** Returns the top contributing features for the risk level.

### 3. HS Code Prediction (`POST /api/predict-hs-code`)
Predicts a 6-10 digit HS Code based on description, country of origin, and unit of measure using the live `qwen3.5` LLM. If Ollama is offline, this endpoint returns a `503 Model Unavailable` status.

### 4. CEISA Submission (`POST /api/submit-ceisa`)
Simulates document submission to CEISA, returning a stable registration number and PIB number derived from the validation ID, WIB timezone metadata, and PPN (11% Indonesian VAT) calculation.

### 5. Health Check (`GET /api/health`)
Returns the availability and status of critical pipeline components:
* `ollama`, `paddleocr`, `docling`, and `xgboost_model`

---

## Expected Validation Output

The validation engine outputs a structured JSON response containing compliance scores, risk levels, detailed warning descriptions with suggested fixes, and SHAP features:

```json
{
  "validation_id": "val_7a9e7626",
  "confidence_score": 54.33,
  "compliance_score": 75.0,
  "risk_level": "High",
  "ml_risk_probability": 99.95,
  "warnings": [
    {
      "severity": "high",
      "rule_id": "PI_BESI_BAJA",
      "message": "Item Besi Baja Coil (HS 720810): Import Permit PI_Besi_Baja required for HS 72.",
      "affected_fields": ["items[0].hs_code"],
      "suggested_fix": "Attach PI_Besi_Baja document or update HS code."
    },
    {
      "severity": "medium",
      "rule_id": "WEIGHT_MISMATCH",
      "message": "Gross weight differs between Packing List (2500 kg) and Bill of Lading (2550 kg).",
      "affected_fields": [
        "packing_list.total_gross_weight",
        "bill_of_lading.total_gross_weight"
      ],
      "suggested_fix": "Confirm correct gross weight with shipper before submission."
    }
  ],
  "shap_top_features": [
    {
      "feature": "weight_mismatch_flag",
      "value": 2.3783,
      "label": "Weight mismatch across documents"
    },
    {
      "feature": "hs_code_invalid_flag",
      "value": 2.3139,
      "label": "Invalid or restricted HS Code detected"
    }
  ]
}
```

---

## Docker Setup

You can run the FastAPI validation server in a containerized environment:

```bash
# 1. Build the Docker image
docker build -t customs-ai .

# 2. Run the FastAPI validation server (exposed on port 8000)
docker run -p 8000:8000 customs-ai
```
