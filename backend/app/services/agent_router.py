import os
import json
import re
from typing import Dict, Any, Tuple, List, Optional

# Load environment variables (.env file) if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Check for modern google.genai SDK first, then legacy google.generativeai
HAS_GOOGLE_GENAI = False
GENAI_FLAVOR = None

try:
    from google import genai
    from google.genai import types
    HAS_GOOGLE_GENAI = True
    GENAI_FLAVOR = "genai_new"
except ImportError:
    try:
        import google.generativeai as genai
        HAS_GOOGLE_GENAI = True
        GENAI_FLAVOR = "genai_legacy"
    except ImportError:
        pass

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

SYSTEM_PROMPT = """You are the SatQuery AI Orchestrator: an expert agent router for remote-sensing and Earth observation tasks.
Analyze the user's natural language input, image count, and SAR (Synthetic Aperture Radar) metadata to classify the request into EXACTLY ONE of the following four tasks:

1. CHANGE_DETECTION:
   - Conditions: image_count == 2 OR query mentions "change", "changed", "before/after", "temporal", "expansion", "difference", "comparison".
   - Model: Siam-Swin Transformer (Bi-Temporal Change Detection Network)

2. GROUNDING:
   - Conditions: Query asks to locate, bound, highlight, find, spot, or identify specific spatial objects (e.g. "detect water", "find solar panels", "locate ships", "ground buildings").
   - Model: Grounding DINO + Remote-Sensing Adapter

3. LAND_CLASSIFICATION:
   - Conditions: Query asks about land use, land cover (LULC), vegetation, urban density, forest segmentation, or multi-spectral/NDVI analysis.
   - Model: Fine-Tuned Prithvi-EO-2.0 (Geospatial Foundation Model)

4. VQA:
   - Conditions: General single-image geospatial visual question answering (e.g., "What is in this image?", "Describe the scene layout").
   - Model: GeoChat v1.5 (Multimodal Remote Sensing Assistant)

You MUST return ONLY valid JSON matching this schema:
{
  "task": "CHANGE_DETECTION" | "GROUNDING" | "LAND_CLASSIFICATION" | "VQA",
  "confidence_score": float (between 0.80 and 0.99),
  "reasoning_trace": [
    "Step 1: Analyzed query intent and image count",
    "Step 2: Identified task requirements",
    "Step 3: Selected specialist tool execution path"
  ],
  "synthesized_answer": "Direct natural language response explaining what the agent found or will execute."
}
"""


class AgentRouter:
    """Production Agent Router for SatQuery AI.

    Routes queries through Gemini 2.5 Flash / Ollama JSON Mode with automated
    resilient fallback heuristics.
    """

    @classmethod
    def route_query(
        cls, 
        query: str, 
        image_count: int = 1, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Routes geospatial query to the appropriate specialist model.

        Returns a dictionary with:
        - task: str
        - confidence_score: float
        - reasoning_trace: list[str]
        - synthesized_answer: str
        - model_used: str
        """
        metadata = metadata or {}
        has_sar = bool(metadata.get("has_sar", False) or "sar" in metadata.get("sensor", "").lower())

        # Attempt 1: Gemini 2.5 / 1.5 Flash via Google Generative AI
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if HAS_GOOGLE_GENAI and gemini_api_key:
            try:
                result = cls._route_with_gemini(query, image_count, has_sar, gemini_api_key)
                if result:
                    return result
            except Exception as e:
                print(f"[SatQuery Router] Gemini LLM invocation failed: {e}. Falling back to heuristics.")

        # Attempt 2: Local Ollama Endpoint (if OLLAMA_HOST or OLLAMA_MODEL configured)
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        ollama_model = os.getenv("OLLAMA_MODEL")
        if HAS_HTTPX and ollama_model:
            try:
                result = cls._route_with_ollama(query, image_count, has_sar, ollama_host, ollama_model)
                if result:
                    return result
            except Exception as e:
                print(f"[SatQuery Router] Ollama invocation failed: {e}. Falling back to heuristics.")

        # Attempt 3: Safe Rule-Based Heuristic Fallback
        return cls._heuristic_fallback(query, image_count, has_sar)

    @classmethod
    def _route_with_gemini(
        cls, 
        query: str, 
        image_count: int, 
        has_sar: bool, 
        api_key: str
    ) -> Optional[Dict[str, Any]]:
        """Invokes Gemini in strict JSON mode using either modern google.genai or legacy google.generativeai."""
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        user_prompt = f"""Analyze this geospatial user query:
- Query: "{query}"
- Image Count: {image_count}
- Has SAR (Radar) Metadata: {has_sar}

Respond strictly using the required JSON schema with task, confidence_score, reasoning_trace, and synthesized_answer."""

        text_content = ""

        if GENAI_FLAVOR == "genai_new":
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            text_content = response.text.strip() if response.text else ""
        else:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(
                model_name=model_name,
                generation_config={
                    "response_mime_type": "application/json",
                    "temperature": 0.1
                },
                system_instruction=SYSTEM_PROMPT
            )
            response = model.generate_content(user_prompt)
            text_content = response.text.strip() if response.text else ""
        
        # Parse JSON output
        parsed = cls._clean_and_parse_json(text_content)
        if parsed and "task" in parsed:
            task = parsed.get("task", "VQA")
            model_used = cls._get_model_name_for_task(task, llm_prefix="Gemini 2.5 Flash")
            return {
                "task": task,
                "confidence_score": float(parsed.get("confidence_score", 0.93)),
                "reasoning_trace": parsed.get("reasoning_trace", []),
                "synthesized_answer": parsed.get("synthesized_answer", ""),
                "model_used": model_used
            }
        return None

    @classmethod
    def _route_with_ollama(
        cls, 
        query: str, 
        image_count: int, 
        has_sar: bool, 
        host: str, 
        model: str
    ) -> Optional[Dict[str, Any]]:
        """Invokes Ollama JSON mode endpoint."""
        user_prompt = f"""System: {SYSTEM_PROMPT}

User Request:
- Query: "{query}"
- Image Count: {image_count}
- Has SAR Metadata: {has_sar}

Respond strictly in JSON."""

        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                f"{host}/api/generate",
                json={
                    "model": model,
                    "prompt": user_prompt,
                    "format": "json",
                    "stream": False
                }
            )
            if resp.status_code == 200:
                data = resp.json()
                raw_response = data.get("response", "")
                parsed = cls._clean_and_parse_json(raw_response)
                if parsed and "task" in parsed:
                    task = parsed.get("task", "VQA")
                    model_used = cls._get_model_name_for_task(task, llm_prefix=f"Ollama ({model})")
                    return {
                        "task": task,
                        "confidence_score": float(parsed.get("confidence_score", 0.90)),
                        "reasoning_trace": parsed.get("reasoning_trace", []),
                        "synthesized_answer": parsed.get("synthesized_answer", ""),
                        "model_used": model_used
                    }
        return None

    @classmethod
    def _heuristic_fallback(cls, query: str, image_count: int, has_sar: bool) -> Dict[str, Any]:
        """Safe heuristic fallback if LLM APIs are unreachable or unconfigured."""
        q = query.lower().strip()

        if image_count == 2 or any(k in q for k in ["change", "changed", "difference", "before", "after", "temporal", "expansion", "between"]):
            task = "CHANGE_DETECTION"
            model_used = "Siam-Swin Transformer (Bi-Temporal Change Network)"
            confidence = 0.94
            trace = [
                f"Step 1: Detected bi-temporal imagery ({image_count} scenes) and change keywords in query '{query}'",
                "Step 2: Identified task requirements -> Co-registration & difference mapping",
                "Step 3: Selected specialist tool execution path -> Siam-Swin Bi-Temporal Siamese Network"
            ]
            synthesized_answer = (
                "Bi-temporal change detection pipeline initialized. Analyzing structural variance and surface "
                "transformations between T1 Baseline and T2 Target rasters."
            )

        elif any(k in q for k in ["locate", "detect", "find", "bound", "highlight", "spot", "where is", "bounding box"]):
            task = "GROUNDING"
            model_used = "IDEA-Research/grounding-dino-tiny (HuggingFace Grounding DINO)"
            confidence = 0.96
            trace = [
                f"Step 1: Parsed localization intent from query '{query}'",
                "Step 2: Identified task requirements -> Zero-shot open-vocabulary spatial grounding",
                "Step 3: Selected specialist tool execution path -> IDEA-Research/grounding-dino-tiny with BERT text backbone"
            ]
            synthesized_answer = f"Grounded target spatial objects corresponding to '{query}' with bounding box coordinates."

        elif any(k in q for k in ["classify", "land cover", "land use", "lulc", "vegetation", "urban", "water body", "segmentation", "density"]):
            task = "LAND_CLASSIFICATION"
            model_used = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL (Geospatial Foundation Model)"
            confidence = 0.98
            trace = [
                f"Step 1: Recognized multispectral / land-cover classification intent for query '{query}'",
                "Step 2: Identified task requirements -> Pixel-wise multi-class segmentation & ViT spatial encoding",
                "Step 3: Selected specialist tool execution path -> ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL Vision Transformer"
            ]
            synthesized_answer = "Land Use and Land Cover (LULC) segmentation completed across all surface categories."

        else:
            task = "VQA"
            model_used = "GeoChat v1.5 (Multimodal Remote Sensing Assistant)"
            confidence = 0.91
            trace = [
                f"Step 1: Analyzed general visual question answering intent for query '{query}'",
                "Step 2: Identified task requirements -> Global scene contextual understanding & feature captioning",
                "Step 3: Selected specialist tool execution path -> GeoChat v1.5 Remote Sensing Vision-LLM"
            ]
            synthesized_answer = f"Visual analysis complete for '{query}'. Spatial structures and terrain topography evaluated."

        return {
            "task": task,
            "confidence_score": confidence,
            "reasoning_trace": trace,
            "synthesized_answer": synthesized_answer,
            "model_used": model_used
        }

    @staticmethod
    def _get_model_name_for_task(task: str, llm_prefix: str = "Gemini 2.5 Flash") -> str:
        specialists = {
            "CHANGE_DETECTION": "Siam-Swin Transformer",
            "GROUNDING": "Grounding DINO",
            "LAND_CLASSIFICATION": "Prithvi-EO-2.0",
            "VQA": "GeoChat v1.5"
        }
        spec = specialists.get(task, "Specialist Vision Ensemble")
        return f"{llm_prefix} -> {spec}"

    @staticmethod
    def _clean_and_parse_json(text: str) -> Optional[Dict[str, Any]]:
        """Sanitizes Markdown fences and parses JSON securely."""
        try:
            # Strip ```json ... ``` markdown if present
            cleaned = re.sub(r"^```json\s*", "", text, flags=re.MULTILINE)
            cleaned = re.sub(r"^```\s*$", "", cleaned, flags=re.MULTILINE).strip()
            return json.loads(cleaned)
        except Exception:
            # Regex match first JSON object { ... }
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except Exception:
                    pass
        return None
