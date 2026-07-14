import os
# Configure thread limits before importing any ML modules to prevent thread deadlocks and thrashing in uvicorn/asyncio
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional

import uvicorn
from fastapi.concurrency import run_in_threadpool

from fastapi import FastAPI, HTTPException, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .schema import ExtractedDocuments
from .hs_code_predictor import predict_hs_code
from .confidence_engine import ConfidenceEngine
from . import store
from .extract_pipeline import (
    ExtractError,
    REQUIRED_FIELDS,
    fixture_with_cache_note,
    load_canonical_extract,
    load_fixture_extract,
    run_pipeline,
    validate_upload,
)

app = FastAPI(title="Validation Intelligence Layer API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3005"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

engine = ConfidenceEngine()

def _error_response(error_code: str, message: str, details: Optional[dict] = None, status_code: int = 400):
    return JSONResponse(
        status_code=status_code,
        content={"error_code": error_code, "message": message, "details": details or {}},
    )

class ValidationRequest(BaseModel):
    extraction_id: str
    documents:ExtractedDocuments

class PredictHsCodeRequest(BaseModel):
    item_description: str
    country_of_origin: Optional[str] = None
    unit_of_measure: Optional[str] = None

class SubmitCeisaRequest(BaseModel):
    validation_id: str

@app.post("/api/extract")
async def extract_documents(commercial_invoice: Optional[UploadFile] = File(None),
                            packing_list: Optional[UploadFile] = File(None),
                            bill_of_lading: Optional[UploadFile] = File(None),
                            mode: Optional[str] = Query(None),
                            cached: bool = Query(False)):
    
    uploads = {
        "commercial_invoice": commercial_invoice,
        "packing_list": packing_list,
        "bill_of_lading": bill_of_lading
    }

    files: dict = {}
    try:
        for field in REQUIRED_FIELDS:
            upload = uploads[field]
            filename = upload.filename if upload is not None else None
            data = await upload.read() if upload is not None else b""
            validate_upload(field, filename, data)
            files [field] = (filename, data)
    except ExtractError as e:
        return _error_response(e.error_code, e.message, e.details, e.status_code)
    
    if mode == "fixture":
        response = load_fixture_extract()
        store.extractions[response["extraction_id"]] = response["documents"]
        return response
    
    if cached:
        canonical = load_canonical_extract()
        if canonical is not None:
            store.extractions[canonical["extraction_id"]] = canonical["documents"]
            return canonical
        
        response = fixture_with_cache_note()
        store.extractions[response["extraction_id"]] = response["documents"]
        return response
    
    try:
        return await run_in_threadpool(run_pipeline, files)
    except ExtractError as e:
        return _error_response(e.error_code, e.message, e.details, e.status_code)
    except Exception as e:
        return _error_response("OCR_PIPELINE_FAILURE", str(e), status_code=500)
    



@app.post("/api/validate")
async def validate_declaration(payload: ValidationRequest):
    try:
        result = engine.process_declaration(payload.documents, extraction_id=payload.extraction_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/predict-hs-code")
async def predict_hs_code_endpoint(payload: PredictHsCodeRequest):
    try:
        return predict_hs_code(
            payload.item_description, 
            payload.country_of_origin or "", 
            payload.unit_of_measure or "",
        )
    except RuntimeError as e:
        return _error_response("MODEL_UNAVAILABLE", str(e), status_code=503)

@app.post("/api/submit-ceisa")
async def submit_ceisa(payload: SubmitCeisaRequest):
    record = store.validations.get(payload.validation_id)
    if record is None:
        return _error_response(
            "VALIDATION_NOT_FOUND",
            f"No validation found for validation_id '{payload.validation_id}'.",
            {"validation_id": payload.validation_id},
            status_code=404,
        )
    
    documents = record["documents"]
    result = record["result"]

    # Helper function to dynamically read values from both dictionary and object formats safely
    def get_val(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    ci = None
    pl = None
    bl = None
    if documents:
        if isinstance(documents, dict):
            ci = documents.get("commercial_invoice")
            pl = documents.get("packing_list")
            bl = documents.get("bill_of_lading")
        else:
            ci = getattr(documents, "commercial_invoice", None)
            pl = getattr(documents, "packing_list", None)
            bl = getattr(documents, "bill_of_lading", None)

    invoice_number = get_val(ci, "invoice_number", "IV-200114-1")
    importer_name = get_val(ci, "importer_name", "PT. INDOMAKMUR SUKSES MANDIRI")
    importer_tax_id = get_val(ci, "importer_tax_id", "72.394.238.9-036.000")
    currency = get_val(ci, "currency", "USD")
    total_value = get_val(ci, "total_value", 34224.00)

    items = get_val(ci, "items", [])
    first_item = items[0] if items else None
    hs_code = get_val(first_item, "hs_code", "390720")
    if hs_code:
        hs_code = str(hs_code).replace(".", "")

    pl_number = get_val(pl, "pl_number", "IV-200114-1")
    total_gross_weight = get_val(pl, "total_gross_weight", 20480.0)

    bl_number = get_val(bl, "bl_number", "CKCOSHA2031403")
    shipper_name = get_val(bl, "shipper_name", "SHANGHAI DONGDA POLYURETHANE CO., LTD")

    now = datetime.now(timezone(timedelta(hours=7)))    # Time zone WIB
    digest = hashlib.sha256(payload.validation_id.encode()).hexdigest()
    registration_no = str(int(digest[:6], 16) % 1_000_000).zfill(6)
    
    # 26 digit alphanumeric number matching ^[A-Za-z0-9]{26}$
    kode_kantor = "0403"
    kode_dokumen = "20"
    kode_perusahaan = "".join(filter(str.isalnum, importer_tax_id))[:6].zfill(6)
    tanggal_aju = now.strftime("%Y%m%d")
    sequence = str(int(digest[:6], 16) % 1000000).zfill(6)
    nomor_aju = f"{kode_kantor}{kode_dokumen}{kode_perusahaan}{tanggal_aju}{sequence}"

    pib_number = f"PIB-{now.year}-{digest[:6]}"

    DEMO_FIX_RATE_IDR_PER_USD = 18000
    cif_idr = round((total_value or 34224.00) * DEMO_FIX_RATE_IDR_PER_USD)
    ppn = round(cif_idr * 0.11)

    ceisa_payload = {
        "asalData": "S",
        "asuransi": 0.0,
        "bruto": float(total_gross_weight or 20480.0),
        "cif": float(total_value or 34224.00),
        "disclaimer": "1",
        "kodeJenisProsedur": "1",
        "kodeJenisImpor": "1",
        "flagVd": "T",
        "fob": float(total_value or 34224.00),
        "freight": 0.0,
        "hargaPenyerahan": 0.0,
        "idPengguna": "USER123",
        "jabatanTtd": "Direktur",
        "jumlahKontainer": 1,
        "jumlahTandaPengaman": 0,
        "kodeAsuransi": "LN",
        "kodeCaraBayar": "1",
        "kodeDokumen": "20",
        "kodeIncoterm": "CIF",
        "kodeJenisNilai": "05",
        "kodeKantor": "040300",
        "kodePelMuat": "CNSHA",
        "kodePelTujuan": "IDTPP",
        "kodeTps": "TPS1",
        "kodeTutupPu": "11",
        "kodeValuta": currency or "USD",
        "kotaTtd": "Jakarta",
        "namaTtd": "Nama Penandatangan",
        "ndpbm": float(DEMO_FIX_RATE_IDR_PER_USD),
        "netto": 18400.0,
        "nilaiBarang": float(total_value or 34224.00),
        "nilaiIncoterm": float(total_value or 34224.00),
        "nilaiMaklon": 0.0,
        "nomorAju": nomor_aju,
        "nomorBc11": "000123",
        "posBc11": "0001",
        "seri": 1,
        "subposBc11": "00000001",
        "tanggalAju": now.strftime("%Y-%m-%d"),
        "tanggalBc11": now.strftime("%Y-%m-%d"),
        "tanggalTiba": now.strftime("%Y-%m-%d"),
        "tanggalTtd": now.strftime("%Y-%m-%d"),
        "totalDanaSawit": 0.0,
        "volume": 25.0,
        "vd": 0.0,
        "biayaTambahan": 0.0,
        "biayaPengurang": 0.0,
        "barang": [
            {
                "asuransi": 0.0,
                "bruto": float(total_gross_weight or 20480.0),
                "cif": float(total_value or 34224.00),
                "cifRupiah": float(cif_idr),
                "diskon": 0.0,
                "fob": float(total_value or 34224.00),
                "freight": 0.0,
                "hargaEkspor": 0.0,
                "hargaPatokan": 0.0,
                "hargaPenyerahan": 0.0,
                "hargaPerolehan": 0.0,
                "hargaSatuan": float(get_val(first_item, "unit_price", 1.86) or 1.86),
                "hjeCukai": 0.0,
                "isiPerKemasan": 1.0,
                "jumlahBahanBaku": 0,
                "jumlahDilekatkan": 0,
                "jumlahKemasan": 80.0,
                "jumlahPitaCukai": 0,
                "jumlahRealisasi": 0.0,
                "jumlahSatuan": float(get_val(first_item, "quantity", 18400.0) or 18400.0),
                "kapasitasSilinder": 0,
                "kodeJenisKemasan": "DR",
                "kodeKondisiBarang": "1",
                "kodeNegaraAsal": "CN",
                "kodeSatuanBarang": "KGM",
                "kodeBarang": "BRG001",
                "merk": "DONGDA",
                "ndpbm": float(DEMO_FIX_RATE_IDR_PER_USD),
                "netto": 18400.0,
                "nilaiBarang": float(total_value or 34224.00),
                "nilaiDanaSawit": 0.0,
                "nilaiDevisa": float(total_value or 34224.00),
                "nilaiTambah": 0.0,
                "pernyataanLartas": "T",
                "persentaseImpor": 100.0,
                "posTarif": f"{hs_code}00" if hs_code and len(hs_code) == 6 else (hs_code or "39072000"),
                "saldoAkhir": 0.0,
                "saldoAwal": 0.0,
                "seriBarang": 1,
                "seriBarangDokAsal": 0,
                "seriIjin": 0,
                "tahunPembuatan": 2020,
                "tarifCukai": 0.0,
                "tipe": get_val(first_item, "description", "Blend Polyols"),
                "uraian": get_val(first_item, "description", "Blend Polyols"),
                "volume": 25.0,
                "metodePenentuanNilai": "Metode 1",
                "alasanMetodePenentuanNilai": None,
                "statementPerbedaanHarga": "T",
                "barangTarif": [
                    {
                        "kodeJenisTarif": "1",
                        "jumlahSatuan": float(get_val(first_item, "quantity", 18400.0) or 18400.0),
                        "kodeFasilitasTarif": "1",
                        "kodeJenisPungutan": "BM",
                        "nilaiBayar": float(round(cif_idr * 0.05, 2)),
                        "seriBarang": 1,
                        "tarif": 5.0,
                        "tarifFasilitas": 100.0,
                        "nilaiFasilitas": 0.0
                    }
                ],
                "barangDokumen": [
                    {
                        "seriDokumen": "1"
                    }
                ],
                "barangSpekKhusus": [],
                "barangVd": [],
                "barangPemilik": [
                    {
                        "seriBarang": 1,
                        "seriBarangPemilik": 1,
                        "seriEntitas": 2
                    }
                ]
            }
        ],
        "entitas": [
            {
                "alamatEntitas": get_val(ci, "importer_address", "APL Tower Central Park, 19th Floor Unit T7, Jalan S. Parman Kav.28, Kel. Tanjung Duren Selatan, Kec. Grogol Petamburan, Jakarta Barat 11470, Indonesia"),
                "kodeEntitas": "1",
                "kodeJenisApi": "02",
                "kodeJenisIdentitas": "5",
                "kodeStatus": "1",
                "namaEntitas": importer_name,
                "nibEntitas": "1234567890123",
                "nomorIdentitas": "".join(filter(str.isalnum, importer_tax_id)),
                "seriEntitas": 1
            },
            {
                "alamatEntitas": get_val(ci, "importer_address", "APL Tower Central Park, 19th Floor Unit T7, Jalan S. Parman Kav.28, Kel. Tanjung Duren Selatan, Kec. Grogol Petamburan, Jakarta Barat 11470, Indonesia"),
                "kodeEntitas": "7",
                "kodeJenisIdentitas": "5",
                "namaEntitas": importer_name,
                "nomorIdentitas": "".join(filter(str.isalnum, importer_tax_id)),
                "seriEntitas": 2,
                "kodeAfiliasi": "TAH"
            },
            {
                "alamatEntitas": "No.307 Shanning Rd, Shanyang Town, Jinshan, Shanghai, China",
                "kodeEntitas": "9",
                "kodeNegara": "CN",
                "namaEntitas": shipper_name,
                "seriEntitas": 3
            },
            {
                "alamatEntitas": "No.307 Shanning Rd, Shanyang Town, Jinshan, Shanghai, China",
                "kodeEntitas": "10",
                "kodeNegara": "CN",
                "namaEntitas": shipper_name,
                "seriEntitas": 4
            }
        ],
        "kemasan": [
            {
                "jumlahKemasan": 80,
                "kodeJenisKemasan": "DR",
                "merkKemasan": "DONGDA",
                "seriKemasan": 1
            }
        ],
        "kontainer": [
            {
                "kodeJenisKontainer": "8",
                "kodeTipeKontainer": "1",
                "kodeUkuranKontainer": "20",
                "nomorKontainer": "GAOU2019182",
                "seriKontainer": 1
            }
        ],
        "dokumen": [
            {
                "idDokumen": "DOC1",
                "kodeDokumen": "380",
                "nomorDokumen": invoice_number,
                "tanggalDokumen": "2020-02-18",
                "seriDokumen": 1
            },
            {
                "idDokumen": "DOC2",
                "kodeDokumen": "271",
                "nomorDokumen": pl_number,
                "tanggalDokumen": "2020-02-18",
                "seriDokumen": 2
            },
            {
                "idDokumen": "DOC3",
                "kodeDokumen": "705",
                "nomorDokumen": bl_number,
                "tanggalDokumen": "2020-02-18",
                "seriDokumen": 3
            }
        ],
        
        # Legacy/compatibility keys for dashboard frontend
        "registration_no": registration_no,
        "nomor_aju": nomor_aju,
        "pib": pib_number,
        "hs_code": hs_code or "390720",
        "cif_idr": cif_idr,
        "ppn": ppn,
        "status": "RECEIVED",
        "mode": "SIMULATED"
    }

    lane_map = {"Low": "GREEN", "Medium": "YELLOW", "High": "RED"}
    lane = lane_map.get(result.get("risk_level"), "YELLOW")

    return {
        "simulated": True,
        "ceisa_payload": ceisa_payload,
        "ceisa_ack": {
            "status": "RECEIVED",
            "pib_number": pib_number,
            "received_at": now.isoformat(),
            "estimated_clearance_lane": lane,
            "response_code": "200",
            "response_message": "Request diterima (request accepted)",
            "registration_no": registration_no,
        },
    }

@app.get("/api/health")
async def healt():
    checks = {}
    try:
        import ollama as ollama_client
        ollama_client.list()
        checks["ollama"] = "reachable"
    except Exception:
        checks["ollama"] = "unreachable"

    try:
        import paddleocr  # noqa: F401
        checks["paddleocr"] = "loaded"
    except Exception:
        checks["paddleocr"] = "not_loaded"

    try:
        import docling  # noqa: F401
        checks["docling"] = "loaded"
    except Exception:
        checks["docling"] = "not_loaded"

    try:
        from ..module.layoutlm_module import LayoutLMModule
        checks["layoutlmv3"] = "loaded"
    except Exception:
        checks["layoutlmv3"] = "not_loaded"

    try:
        from ..module.table_transformer_module import TableTransformerModule
        checks["table_transformer"] = "loaded"
    except Exception:
        checks["table_transformer"] = "not_loaded"

    checks["xgboost_model"] = "loaded" if engine.risk_scorer.explainer is not None else "not_loaded"

    critical_ok = (
        checks["ollama"] == "reachable"
        and checks["paddleocr"] == "loaded"
        and checks["docling"] == "loaded"
        and checks["xgboost_model"] == "loaded"
    )

    if critical_ok:
        return {"status": "healthy", "checks": checks, "version": "0.1.0"}

    if checks["ollama"] == "unreachable":
        recommendation = "Run with ?mode=fixture until Ollama is restarted"
    else:
        recommendation = "Run with ?mode=fixture until backend dependencies are restored"

    return JSONResponse(
        status_code=503,
        content={"status": "degraded", "checks": checks, "recommendation": recommendation},
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
