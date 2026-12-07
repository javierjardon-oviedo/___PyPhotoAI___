# PyPhotoAI

**AI-powered photo management and semantic search using Python, Microsoft Foundry and Azure AI Search.**

PyPhotoAI is a personal R&D project exploring the practical application of generative AI to photo management, image understanding and natural-language search.

The application combines local image processing, structured metadata management and cloud-based AI services to document photographs and make them searchable through natural-language queries.

## Objectives

- Extract and manage image metadata (EXIF).
- Generate AI-powered descriptions and structured classifications of photographs.
- Identify people appearing in photographs.
- Maintain a structured photo catalogue using Excel.
- Enable semantic search through natural-language queries.
- Integrate Python applications with Microsoft Foundry and Azure AI Search.

## Technology stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| AI platform | Microsoft Foundry |
| Generative AI | Azure-hosted AI models |
| Search and retrieval | Azure AI Search |
| Image processing | Pillow / EXIF |
| Data management | Pandas / Excel / JSON |
| Cloud storage | Azure Blob Storage |
| Version control | Git / GitHub |

## Functional architecture

The core application consists of two main Streamlit applications and two supporting Python modules.

**1. Photo documentation — `PyPhotoAI_documentar.py`**

Main application for managing and documenting the photo catalogue.

Capabilities include:

- Image preprocessing and thumbnail generation.
- EXIF extraction and management.
- AI-powered image descriptions and structured classification.
- Manual identification of people.
- Catalogue maintenance through the Excel data repository.
- Generation of the JSON dataset used to populate the AI search index.
- Azure AI Search index reconstruction and updating.

**2. Photo search — `PyPhotoAI_buscar.py`**

Streamlit application for searching the photo collection using natural language.

It integrates with Azure AI Search and Microsoft Foundry to retrieve relevant photographs using descriptions, identified people and structured image metadata.

**3. Search index reconstruction — `PyPhotoAI_index_mod.py`**

Supporting module responsible for rebuilding the Azure AI Search index.

It loads the EXIF and catalogue information from Excel and recreates the index and its associated resources.

**4. Knowledge base and AI metadata — `PyPhotoAI_knowledgebase_mod.py`**

Supporting module responsible for enriching the search index with AI-generated metadata.

It processes the JSON dataset, adds the corresponding structured fields, loads the AI information and creates the Knowledge Source and Knowledge Base used by the search application.

The two supporting modules are invoked by the documentation application when rebuilding Azure AI Search.

## Repository structure

```text
PyPhotoAI/
├── app/
│   ├── PyPhotoAI_documentar.py
│   ├── PyPhotoAI_buscar.py
│   ├── PyPhotoAI_index_mod.py
│   ├── PyPhotoAI_knowledgebase_mod.py
│   └── prompts/
│
├── azure_function/
│
├── datos/
│   ├── PyPhotosAI.xlsx
│   └── rag_fotos.json
│
├── imagenes/
│   ├── originales/
│   └── reducidas/
│
├── documentación/
│
├── .gitignore
└── README.md
```

## Data and configuration

The Excel workbook (`PyPhotosAI.xlsx`) is the central repository for the photo catalogue and its structured metadata.

The JSON file (`rag_fotos.json`) is generated from the catalogue by the documentation application and provides the data required to enrich the Azure AI Search index.

Azure service endpoints, credentials and environment-specific settings are configured separately through environment variables.

## Data privacy

Original photographs, thumbnails, local datasets, credentials and environment-specific configuration are excluded from version control.

Sensitive information must remain outside the public repository.

## Development approach

PyPhotoAI is an evolving experimental project developed incrementally.

Its main purpose is to explore the practical integration of image processing, generative AI, structured metadata, semantic search and cloud-based knowledge retrieval in a working application.

The emphasis is on building an end-to-end solution, understanding the interaction between its components and progressively improving its architecture.

## Project status

**Active development — experimental / R&D project.**

Features and architecture are subject to ongoing refinement as new capabilities are tested and integrated.

---

**Author:** Javier Jardón  
Business & Operations Transformation Consultant | AI Solutions

[LinkedIn](https://www.linkedin.com/) · [GitHub](https://github.com/javierjardon-oviedo)