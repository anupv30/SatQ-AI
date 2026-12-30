
<div align="center">

# 🛰️ SatQ AI

### Agentic Remote-Sensing Copilot

**Turning natural-language questions into geospatial intelligence.**

Analyze satellite imagery, identify geographical features, explore land-cover patterns and extract geospatial insights — all through natural language.

<br/>

[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

<br/>

<img src="https://skillicons.dev/icons?i=react,vite,tailwind,python,fastapi,pytorch,opencv,docker,nginx,git" alt="Technology Stack" />

<br/><br/>

[Features](#-features) ·
[Architecture](#-system-architecture) ·
[AI Pipeline](#-ai--computer-vision) ·
[Tech Stack](#-technology-stack) ·
[Installation](#-getting-started) ·
[API](#-api-reference)

</div>

---

## 🌍 Overview

**SatQ AI (Satellite Query AI)** is an AI-powered remote-sensing application designed to simplify satellite image analysis.

Traditional satellite image analysis often requires GIS expertise, specialized software and complex image-processing workflows. SatQ AI brings these capabilities together into a single application where users can simply upload satellite imagery or select a geographical location, ask questions in plain English and explore the resulting analysis.

By combining **Large Language Models, Computer Vision, Deep Learning components and Geospatial Processing**, SatQ AI provides an interactive environment for exploring satellite imagery and extracting meaningful geographical information.

### Two Analysis Workspaces

<table>
<tr>
<td width="50%" valign="top">

### 🖼️ Image Upload Analysis

Upload your own satellite imagery and analyze it using natural-language queries.

- GeoTIFF, PNG and JPG support
- Single-image analysis
- Bi-temporal image comparison
- Object detection and localization
- Land-cover classification
- Segmentation and heatmap overlays
- GeoJSON export
- Printable audit reports

</td>
<td width="50%" valign="top">

### 🗺️ Dynamic Map Analysis

Explore the world through an interactive satellite map and analyze selected geographical regions.

- Esri World Imagery integration
- Interactive map navigation
- Rectangle-based ROI selection
- Location search
- Satellite image retrieval
- Land-cover and feature analysis
- Geographical polygon generation
- Area estimation and GeoJSON export

</td>
</tr>
</table>

---

## ✨ Features

| Feature | Description |
|:---|:---|
| 💬 Natural Language Queries | Ask questions about satellite imagery without writing GIS scripts. |
| 🛰️ Satellite Image Processing | Upload and process GeoTIFF, PNG and JPG imagery. |
| 🎯 Object Detection | Identify objects and structures using text-based descriptions. |
| 🌱 Land Cover Classification | Explore water, vegetation, urban areas, agriculture and bare soil. |
| 🔄 Change Detection | Compare two uploaded satellite images to identify potential changes. |
| 🗺️ Interactive Map | Explore satellite imagery using a geographical interface. |
| 📍 ROI Analysis | Select and analyze specific regions anywhere on the map. |
| 🎨 Visual Evidence | View bounding boxes, segmentation overlays and change heatmaps. |
| 📊 Area Estimation | Calculate approximate geographical coverage in km² and hectares. |
| 📦 GeoJSON Export | Export detected geographical features for GIS applications. |
| 📄 Audit Reports | Generate printable reports containing analysis results and visual evidence. |

---

## 🧠 System Architecture

SatQ AI follows an agentic orchestration approach.

Instead of sending every request through the same image-processing algorithm, the application first interprets the user's query, identifies the intended task and routes it to a specialized analysis pipeline.

### High-Level Architecture

```mermaid
flowchart TD
    A["User"] --> B["React Frontend"]

    B --> C{"Analysis Workspace"}

    C --> D["Image Upload Analysis"]
    C --> E["Dynamic Map ROI Analysis"]

    D --> F["FastAPI Backend"]
    E --> F

    F --> G["Agent Router"]
    G --> H["Task Classification"]

    H --> I["Change Detection"]
    H --> J["Object Grounding"]
    H --> K["Land Cover Classification"]
    H --> L["Visual Question Answering"]

    I --> M["Analysis & Geospatial Processing"]
    J --> M
    K --> M
    L --> M

    M --> N["Structured Results"]
    N --> O["Visual Overlays"]
    N --> P["GeoJSON / Audit Report"]

    O --> B
    P --> B
```

### How a Query Is Processed

1. **Input:** The user uploads satellite imagery or selects a geographical region on the map.
2. **Query Understanding:** Gemini interprets the natural-language request and identifies its intent.
3. **Task Routing:** The Agent Router classifies the request into an appropriate analysis category.
4. **Specialized Processing:** The request is forwarded to the corresponding computer-vision pipeline.
5. **Geospatial Transformation:** Detected regions are converted into geographical coordinates where applicable.
6. **Result Generation:** The backend returns structured results, visual evidence and analytical information.
7. **Visualization:** React presents the results through interactive overlays, maps and analysis panels.

---

## 🤖 AI & Computer Vision

SatQ AI combines language understanding with specialized computer-vision components.

### AI Components

| Technology | Role |
|:---|:---|
| Google Gemini 2.5 Flash | Natural-language understanding and task classification |
| Ollama | Optional local LLM fallback |
| Grounding DINO | Open-vocabulary object detection |
| Segment Anything Model 2 | Prompt-based image segmentation |
| Prithvi-inspired Architecture | Custom satellite-image segmentation architecture |
| Siamese Vision Transformer | Feature extraction component in image comparison |
| OpenCV | Image processing and spectral/texture-based analysis |
| PyTorch | Deep-learning model architecture and training support |
| Hugging Face Transformers | Model loading and inference integration |

### Intelligent Task Routing

The query router supports four major categories:

- **Change Detection:** Identify potential differences between uploaded images.
- **Object Grounding:** Locate objects using natural-language descriptions.
- **Land Cover Classification:** Identify major land-cover categories.
- **Visual Question Answering:** Process general questions about satellite imagery.

### Multi-Level Fallback Architecture

SatQ AI incorporates fallback mechanisms to maintain functionality when certain AI services or model weights are unavailable.

```mermaid
flowchart TD
    A["Natural Language Query"] --> B["Gemini 2.5 Flash"]
    B --> C{"Available?"}
    C -->|Yes| D["Structured Task Classification"]
    C -->|No| E["Ollama"]
    E --> F{"Available?"}
    F -->|Yes| D
    F -->|No| G["Keyword Heuristics"]
    G --> D

    D --> H["Specialized Analysis Pipeline"]
    H --> I["AI Model / Computer Vision"]
    I --> J["Fallback Processing if Required"]
    J --> K["Analysis Results"]
```

> **Implementation transparency:** The application contains integrations for Grounding DINO and SAM 2, with fallback processing when pretrained models cannot be loaded. The current Prithvi inference path uses OpenCV-based spectral and texture heuristics rather than pretrained Prithvi weights. The Siamese change-detection implementation also includes conventional image-difference processing and an untrained feature encoder. See the implementation notes below.

---

## 🗺️ Geospatial Processing

Geospatial processing allows detected image regions to be translated into real-world geographical information.

| Component | Purpose |
|:---|:---|
| Rasterio | GeoTIFF reading and metadata extraction |
| EPSG:4326 (WGS84) | Geographic latitude and longitude coordinates |
| EPSG:3857 (Web Mercator) | Map projection for satellite imagery |
| Leaflet | Interactive geographical visualization |
| Esri World Imagery | Satellite imagery source |
| OpenStreetMap Nominatim | Location search and geocoding |
| GeoJSON | Structured geographical feature representation |

### Pixel-to-Geographical Transformation

For map ROI analysis, the application converts the selected geographical bounding box into the appropriate map projection, retrieves satellite imagery and maps detected pixel contours back into geographical coordinates.

The resulting features can contain:

- Polygon geometries
- Geographic coordinates
- Estimated area in square kilometres
- Estimated area in hectares
- Feature information for map visualization and export

---

## 🧰 Technology Stack

<div align="center">

### Frontend

<img src="https://skillicons.dev/icons?i=react,vite,tailwind,js,html,css" />

### Backend

<img src="https://skillicons.dev/icons?i=python,fastapi" />

### AI & Machine Learning

<img src="https://skillicons.dev/icons?i=pytorch" />

### Infrastructure & Development

<img src="https://skillicons.dev/icons?i=docker,nginx,git,github,vscode" />

</div>

| Category | Technologies |
|:---|:---|
| Frontend | React 18, JavaScript, Vite, Tailwind CSS, React Router |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic |
| AI & LLM | Google Gemini API, Ollama |
| Deep Learning | PyTorch, Hugging Face Transformers, Grounding DINO, SAM 2 |
| Computer Vision | OpenCV, Pillow, NumPy |
| Geospatial | Rasterio, Shapely, GeoJSON |
| Mapping | Leaflet, React-Leaflet, Leaflet-Draw, Esri |
| Deployment | Docker, Docker Compose, Nginx |

---

## ⚙️ Getting Started

Follow these instructions to run SatQ AI locally.

### Prerequisites

- Python 3.11
- Node.js 20 or later
- npm
- Git
- Docker Desktop (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/satQai.git
cd satQai
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the backend directory.

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# Optional local LLM configuration
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=your_ollama_model
```

Get your Gemini API key from:

[Google AI Studio](https://aistudio.google.com/)

**Important:** Never commit your actual API keys, tokens or `.env` files to GitHub.

### 4. Start the Backend

From the backend directory:

```bash
uvicorn app.main:app --reload --port 8000
```

Backend:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

### 5. Start the Frontend

Open another terminal:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Frontend:

`http://localhost:5173`

---

## 🐳 Docker Deployment

SatQ AI supports containerized deployment using Docker Compose.

From the project root:

```bash
docker compose up --build
```

The application runs through separate frontend and backend services.

| Service | Local Address |
|:---|:---|
| Frontend | `http://localhost:5173` |
| Backend | `http://localhost:8000` |
| API Documentation | `http://localhost:8000/docs` |

Docker Compose manages the application services and their networking.

---

## 🔌 API Reference

The FastAPI backend exposes REST endpoints for image processing, analysis and exporting results.

| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/` | Backend status and version information |
| `GET` | `/api/health` | Backend health and model status |
| `POST` | `/api/upload` | Upload satellite imagery |
| `POST` | `/api/query` | Execute natural-language image analysis |
| `POST` | `/api/export/geojson` | Export geographical features |
| `POST` | `/api/export/pdf-audit` | Generate structured audit report data |
| `POST` | `/api/v1/analyze-map-roi` | Analyze a selected map region |

Explore the interactive API documentation at:

**http://localhost:8000/docs**

---

## 📁 Project Structure

```text
satQai/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── agent_router.py
│   │   ├── fusion_engine.py
│   │   ├── map_fusion_engine.py
│   │   ├── inference.py
│   │   ├── change_detection.py
│   │   ├── raster_service.py
│   │   ├── export_service.py
│   │   ├── pdf_service.py
│   │   └── ml/
│   │       ├── model.py
│   │       ├── dataset.py
│   │       └── train.py
│   │
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── App.jsx
│   │   └── main.jsx
│   │
│   ├── package.json
│   └── Dockerfile
│
├── docker-compose.yml
├── Dockerfile
└── README.md
```

*Simplified representation of the project structure.*

---

## 🌐 Real-World Applications

| Domain | Potential Application |
|:---|:---|
| Flood Monitoring | Identifying water bodies and exploring potential inundated regions |
| Urban Planning | Exploring built-up areas and comparing satellite imagery |
| Environmental Monitoring | Analyzing vegetation and land-cover distribution |
| Agriculture | Differentiating vegetation and exposed soil |
| Infrastructure | Searching for structures and geographical assets |
| LULC Analysis | Exploring land-use and land-cover categories |
| GIS & Education | Demonstrating natural-language-driven geospatial workflows |

---

## 🔍 Implementation Notes & Current Limitations

SatQ AI is an ongoing development project. The following distinctions are important when interpreting its current capabilities:

<details>
<summary><b>AI model implementation details</b></summary>

- Grounding DINO uses Hugging Face model loading, with fallback detection when unavailable.
- SAM 2 provides prompt-based segmentation when its model is available. Some processing paths use OpenCV thresholding as a fallback.
- The Prithvi-inspired architecture is present in the codebase, but the current LULC inference path primarily uses OpenCV-based processing.
- The Siamese Vision Transformer components are not currently a fully trained change-detection model.
- The Gemini integration can fall back to Ollama and keyword-based classification.

</details>

<details>
<summary><b>Change detection limitations</b></summary>

- Uploaded image pairs are processed using image and feature differences.
- Map ROI bi-temporal analysis currently does not retrieve historical satellite imagery for the selected dates.
- The current map implementation uses a single imagery composite and generates simulated change-region indicators.

</details>

<details>
<summary><b>Deployment and export limitations</b></summary>

- The frontend contains offline mock responses when the backend is unavailable.
- Audit reports are generated as printable HTML pages and can be saved as PDFs through the browser.
- Some development paths use local backend URLs and require configuration adjustments for remote production deployment.
- Geospatial accuracy depends on the source imagery, available metadata and processing approach.

</details>

SatQ AI is designed as an exploratory remote-sensing assistant. Its outputs should not be treated as independently validated scientific measurements or operational decisions.

---

## 🚀 Future Scope

Potential improvements and extensions include:

- Integration of additional pretrained Earth Observation foundation models.
- Improved semantic segmentation using real-world annotated datasets.
- Genuine historical satellite imagery retrieval.
- More advanced multi-temporal change detection.
- Support for additional satellite sensors and spectral bands.
- Quantitative model evaluation and validation.
- Improved deployment scalability and production readiness.

---

## 🙌 Acknowledgements

SatQ AI builds upon the work of open-source communities and research initiatives in artificial intelligence, computer vision and Earth observation.

Some of the technologies and projects used include:

- [Google Gemini](https://ai.google.dev/)
- [Hugging Face](https://huggingface.co/)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [Segment Anything](https://github.com/facebookresearch/sam2)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://opencv.org/)
- [Rasterio](https://rasterio.readthedocs.io/)
- [Leaflet](https://leafletjs.com/)
- [Esri](https://www.esri.com/)
- [OpenStreetMap](https://www.openstreetmap.org/)

---

## 📄 License

No license has been specified yet. Please refer to the repository's licensing information before using, modifying or redistributing the project.

---

<div align="center">

### 🛰️ SatQ AI

**Making satellite intelligence accessible through natural language.**

*Explore. Analyze. Understand.*

</div>
