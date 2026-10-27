"""
SatQuery AI — Dynamic Map ROI Analysis Router
==============================================
Dedicated FastAPI router for map-based bounding box spatial analysis.
Completely isolated from the existing /api/query image upload pipeline.

Endpoints:
  POST /api/v1/analyze-map-roi

Models:
  Gemini 2.5 Flash (Agentic Controller) → Prithvi-EO-1.0-100M → Meta SAM 2
"""

import time
import re
from typing import List, Optional, Dict, Any, Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.services.map_fusion_engine import execute_prithvi_sam2_map_pipeline


router = APIRouter(tags=["Map ROI Analysis"])


# ---------------------------------------------------------------------------
# Pydantic Request / Response Schemas
# ---------------------------------------------------------------------------

class MapRoiAnalysisRequest(BaseModel):
    """Input schema for dynamic map ROI analysis."""

    mode: Literal["single_scene", "bi_temporal"] = Field(
        ...,
        description="Analysis mode: 'single_scene' for single date or 'bi_temporal' for change detection between two dates"
    )
    bbox: List[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box coordinates [ymin, xmin, ymax, xmax] in WGS84 (EPSG:4326)"
    )
    date: Optional[str] = Field(
        default=None,
        description="ISO 8601 date string for single-scene mode (e.g. '2025-06-15')"
    )
    date_t1: Optional[str] = Field(
        default=None,
        description="ISO 8601 baseline date for bi-temporal mode (e.g. '2024-01-10')"
    )
    date_t2: Optional[str] = Field(
        default=None,
        description="ISO 8601 target date for bi-temporal mode (e.g. '2025-06-15')"
    )
    query: str = Field(
        ...,
        min_length=3,
        description="Natural language analysis query (e.g. 'Detect water bodies and land cover')"
    )

    # -- Validators ----------------------------------------------------------

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, v: List[float]) -> List[float]:
        ymin, xmin, ymax, xmax = v

        # Auto-normalize longitudes to [-180, 180]
        def norm_lng(lng: float) -> float:
            return ((lng % 360) + 540) % 360 - 180

        xmin = norm_lng(xmin)
        xmax = norm_lng(xmax)

        if not (-90.0 <= ymin <= 90.0 and -90.0 <= ymax <= 90.0):
            raise ValueError(f"Latitude values must be between -90 and 90. Got ymin={ymin}, ymax={ymax}")
        if ymin >= ymax:
            ymin, ymax = ymax, ymin  # Auto-swap
        if xmin >= xmax:
            xmin, xmax = xmax, xmin  # Auto-swap (handles antimeridian edge case)
        return [ymin, xmin, ymax, xmax]

    @field_validator("date", "date_t1", "date_t2")
    @classmethod
    def validate_date_format(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", v):
                raise ValueError(f"Date must be in ISO 8601 format YYYY-MM-DD. Got '{v}'")
        return v


class AuditSummary(BaseModel):
    """Structured audit trace for the map ROI analysis pipeline."""

    selected_task: str = Field(..., description="High-level task classification")
    backbone_engine: str = Field(default="Prithvi-EO + Meta SAM 2")
    coordinate_reference_system: str = Field(default="EPSG:4326 (WGS84)")
    execution_path: str = Field(default="Gemini 2.5 Flash -> Prithvi-EO -> SAM 2 Vector Engine")
    target_classes: List[str] = Field(default_factory=list, description="Land-cover classes targeted by the query")
    reasoning_trace: List[str] = Field(default_factory=list, description="Step-by-step reasoning trace")
    foundation_models: Optional[Dict[str, str]] = Field(default=None, description="Active foundation model weights breakdown")


class MapRoiAnalysisResponse(BaseModel):
    """Output schema for map ROI analysis results."""

    status: str = Field(default="success")
    mode: str = Field(..., description="Analysis mode that was executed")
    task: str = Field(default="GROUNDING", description="Identified task classification")
    answer: str = Field(..., description="Synthesized natural language insight and geospatial evidence summary")
    model_used: str = Field(default="Prithvi-EO + Meta SAM 2 + Spectral Ensemble", description="Primary specialist model engine")
    geojson: Dict[str, Any] = Field(..., description="GeoJSON FeatureCollection of detected regions")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall pipeline confidence score")
    preview_url: Optional[str] = Field(default=None, description="Base64 Data URI of satellite image with detected red polygon overlay")
    satellite_image_url: Optional[str] = Field(default=None, description="Base64 Data URI of raw satellite image")
    mask_url: Optional[str] = Field(default=None, description="Base64 Data URI of segmentation mask")
    audit_summary: AuditSummary = Field(..., description="Structured audit trace")
    execution_time_ms: Optional[float] = Field(default=None, description="Total execution time in milliseconds")


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.post("/analyze-map-roi", response_model=MapRoiAnalysisResponse)
def analyze_map_roi(request: MapRoiAnalysisRequest):
    """Execute Dynamic Map ROI Analysis.

    Accepts a drawn bounding box from the satellite map UI, a natural language
    query, and date parameter(s). Routes through the Prithvi-EO + SAM 2
    map fusion engine and returns GeoJSON FeatureCollections for overlay.
    """
    start_time = time.time()

    try:
        # Validate mode-specific date requirements
        if request.mode == "single_scene" and not request.date:
            raise HTTPException(
                status_code=422,
                detail="Single-scene mode requires 'date' parameter"
            )
        if request.mode == "bi_temporal":
            if not request.date_t1 or not request.date_t2:
                raise HTTPException(
                    status_code=422,
                    detail="Bi-temporal mode requires both 'date_t1' and 'date_t2' parameters"
                )

        # Execute the dedicated Map ROI fusion pipeline
        result = execute_prithvi_sam2_map_pipeline(
            mode=request.mode,
            bbox=request.bbox,
            query=request.query,
            date=request.date,
            date_t1=request.date_t1,
            date_t2=request.date_t2,
        )

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        return MapRoiAnalysisResponse(
            status="success",
            mode=request.mode,
            task=result.get("task", "Map ROI Spatial Grounding"),
            answer=result.get("answer", "Geospatial feature grounding complete."),
            model_used=result.get("model_used", "Prithvi-EO + Meta SAM 2 Ensemble"),
            geojson=result["geojson"],
            confidence=result["confidence"],
            preview_url=result.get("preview_url"),
            satellite_image_url=result.get("satellite_image_url"),
            mask_url=result.get("mask_url"),
            audit_summary=AuditSummary(**result["audit_summary"]),
            execution_time_ms=elapsed_ms,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Map ROI Analysis Pipeline Error: {str(e)}"
        )
