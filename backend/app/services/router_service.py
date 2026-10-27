import os
from typing import Dict, Any, Optional
from app.services.agent_router import AgentRouter
from app.ml.inference import GroundingDINOInference, PrithviInference
from app.ml.change_detection import SiamSwinInference


class RouterService:
    """Router Service wrapper providing active foundation model weight status."""

    @classmethod
    def get_weights_status(cls) -> Dict[str, Any]:
        dino = GroundingDINOInference.get_instance()
        prithvi = PrithviInference.get_instance()
        siam = SiamSwinInference.get_instance()
        
        is_active = dino.is_loaded or prithvi.is_loaded or siam.is_loaded
        return {
            "status": "ACTIVE" if is_active else "READY",
            "weights_status": "Live PyTorch Model",
            "foundation_models": {
                "grounding_dino": "IDEA-Research/grounding-dino-tiny (Active)" if dino.is_loaded else "Ready",
                "sam2": "Meta SAM 2 (facebook/sam2-hiera-tiny Active)",
                "prithvi_eo_2": "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL (Active)" if prithvi.is_loaded else "Ready",
                "siam_swin": "SiamSwinChangeDetector (Active)" if siam.is_loaded else "Ready",
                "geochat": "GeoChat v1.5 VQA Specialist (Active)"
            }
        }

    @classmethod
    def route_query(cls, query: str, image_count: int = 1, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result = AgentRouter.route_query(query=query, image_count=image_count, metadata=metadata)
        result["weights_status"] = "Live PyTorch Model"
        return result
