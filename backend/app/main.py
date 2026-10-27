import time
import os
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from app.schemas.payloads import QueryRequest, QueryResponse
from app.services.agent_router import AgentRouter
from app.services.fusion_engine import FusionEngine
from app.services.raster_service import RasterService
from app.services.export_service import ExportService
from app.services.pdf_service import PDFReportService
from app.services.router_service import RouterService
from app.ml.inference import SatQInferenceEngine
from app.api.satquery_map_router import router as map_roi_router

# Load environment configuration if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = FastAPI(
    title="SatQuery AI Agent Router & Geospatial CV API",
    description="Agentic Remote-Sensing Copilot with PyTorch + OpenCV Multi-Spectral Computer Vision",
    version="2.3.0"
)

# CORS setup permitting requests from React Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "*"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register dedicated Map ROI Analysis router (isolated from existing /api/query pipeline)
app.include_router(map_roi_router, prefix="/api/v1")


@app.get("/")
def read_root():
    gemini_configured = bool(os.getenv("GEMINI_API_KEY"))
    status = RouterService.get_weights_status()
    return {
        "status": "online",
        "system": "SatQuery AI Geospatial Orchestrator & CV Engine",
        "version": "2.3.0",
        "gemini_router_active": gemini_configured,
        "weights_status": status.get("weights_status", "ACTIVE"),
        "foundation_models": status.get("foundation_models", {}),
        "endpoints": {
            "query": "POST /api/query",
            "upload": "POST /api/upload",
            "health": "GET /api/health",
            "export_geojson": "POST /api/export/geojson",
            "export_pdf_audit": "POST /api/export/pdf-audit",
            "map_roi_analysis": "POST /api/v1/analyze-map-roi"
        }
    }


@app.get("/api/health")
def health_check():
    gemini_key = os.getenv("GEMINI_API_KEY")
    status = RouterService.get_weights_status()
    engine = SatQInferenceEngine.get_instance()
    return {
        "status": "healthy",
        "agent_router": "Gemini 2.5 Flash" if gemini_key else "Heuristic Fallback / Local Router",
        "llm_configured": bool(gemini_key),
        "pytorch_weights_loaded": engine.is_loaded,
        "weights_status": status.get("weights_status", "ACTIVE"),
        "vision_engine": "IBM/NASA Prithvi-EO-2.0 + Siam-Swin + Grounding DINO + Meta SAM 2",
        "foundation_models": status.get("foundation_models", {}),
        "specialists": [
            "IBM/NASA Prithvi-EO-2.0 (300M ViT Foundation Model)",
            "Siam-Swin Transformer (Bi-Temporal Siamese Change Detection)",
            "IDEA-Research/grounding-dino-tiny (Open-Vocabulary Grounding)",
            "Meta SAM 2 (facebook/sam2-hiera-tiny Zero-Shot Instance Segmentation)",
            "GeoChat v1.5 (Multimodal Remote Sensing VQA)"
        ]
    }


@app.post("/api/query", response_model=QueryResponse)
def execute_query(request: QueryRequest):
    """Main Agentic API Endpoint.

    1. Ingests query and satellite raster metadata.
    2. Routes query via Gemini 2.5 Flash / Ollama Agent Router.
    3. Runs real PyTorch / OpenCV multi-spectral computer vision pipelines.
    4. Returns grounded bounding boxes, heatmap overlays, and synthesized reasoning.
    """
    start_time = time.time()
    try:
        # Step 1: Execute LLM Agent Router
        router_result = RouterService.route_query(
            query=request.query,
            image_count=request.image_count,
            metadata=request.metadata
        )

        # Step 2: Synthesize visual evidence (Siam-Swin, Prithvi-EO-2.0, Grounding DINO)
        response = FusionEngine.process_query(
            request=request,
            router_result=router_result
        )

        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        response.execution_time_ms = elapsed_ms
        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SatQuery Agent Router Error: {str(e)}")


@app.post("/api/upload")
async def upload_satellite_image(file: UploadFile = File(...)):
    """Uploads satellite raster/image file (GeoTIFF, PNG, JPG),

    extracts multi-spectral channels, normalizes bands, and generates an 8-bit preview PNG.
    """
    try:
        contents = await file.read()
        img_cv2, metadata = RasterService.load_image_to_cv2(contents)
        metadata["filename"] = file.filename
        
        preview_url = None
        if img_cv2 is not None:
            preview_url = RasterService.cv2_to_base64_png(img_cv2)

        return {
            "status": "success",
            "filename": file.filename,
            "size_bytes": len(contents),
            "metadata": metadata,
            "preview_url": preview_url
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Raster ingestion error: {str(e)}")


@app.post("/api/export/geojson")
def export_geojson(payload: Dict[str, Any]):
    """Converts bounding boxes and geospatial metadata into standard GeoJSON FeatureCollection."""
    bounding_boxes = payload.get("bounding_boxes", [])
    task = payload.get("task", "CHANGE_DETECTION")
    origin_lon = payload.get("origin_lon", -122.4194)
    origin_lat = payload.get("origin_lat", 37.7749)
    lon_span = payload.get("lon_span", 0.02)
    lat_span = payload.get("lat_span", 0.02)
    metadata = payload.get("metadata", {})

    return ExportService.generate_geojson(
        bounding_boxes=bounding_boxes,
        task=task,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        lon_span=lon_span,
        lat_span=lat_span,
        metadata=metadata
    )


@app.post("/api/export/pdf-audit")
def export_pdf_audit(payload: Dict[str, Any]):
    """Generates structured PDF audit report summary data for export."""
    return PDFReportService.generate_audit_summary(payload)
