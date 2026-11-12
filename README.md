# PyPhotoAI

**AI-powered photo management and semantic search using Python, Microsoft Foundry and Azure.**

PyPhotoAI is a personal R&D project exploring how generative AI, intelligent agents and retrieval-augmented generation (RAG) can be integrated into a practical photo management solution.

The project combines local image processing with cloud-based AI services to enrich photographs with structured metadata and enable more advanced search capabilities.

## Objectives

- Extract and manage image metadata (EXIF).
- Generate AI-powered descriptions and structured information from photographs.
- Organize and retrieve images using metadata and natural-language queries.
- Explore agent orchestration, semantic indexing and RAG architectures.
- Develop an end-to-end AI application integrating Python and Azure services.

## Technology stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| AI platform | Microsoft Foundry |
| Generative AI | Azure-hosted AI models |
| Search and retrieval | Azure AI Search |
| Agent orchestration | Microsoft Foundry / Python |
| Serverless integration | Azure Functions |
| Image processing | Pillow / EXIF |
| Data management | Pandas / Excel / JSON |
| Version control | Git / GitHub |

## Functional architecture

PyPhotoAI is organized around several complementary capabilities:

**1. Image preprocessing**

Local processing of photographs, including EXIF extraction, image orientation correction and thumbnail generation.

**2. AI-powered documentation**

Image analysis using AI models to produce descriptions and structured metadata.

**3. Indexing and knowledge retrieval**

Integration with Azure AI Search to explore semantic indexing, knowledge sources and RAG-based retrieval.

**4. Search and agent orchestration**

Experimentation with natural-language search, specialized agents and orchestration strategies.

**5. User interface**

Streamlit applications for image management, documentation and search.

## Repository structure

```text
PyPhotoAI/
├── app/
│   ├── PyPhotoAI_documentar.py
│   ├── PyPhotoAI_buscar.py
│   ├── PyPhotoAI_index_mod.py
│   ├── PyPhotoAI_knowledgebase_mod.py
│   ├── orquestador.py
│   ├── prompts/
│   └── ...
├── azure_function/
│   ├── function_app.py
│   ├── host.json
│   └── requirements.txt
├── documentación/
└── .gitignore
```

## Development approach

PyPhotoAI is an evolving experimental project, developed incrementally to consolidate practical experience with AI application architecture, Microsoft Foundry, Azure AI Search and Python.

The emphasis is on understanding how the different components interact, from local data preparation to agent-based processing and knowledge retrieval.

## Data privacy

Original photographs, thumbnails, local datasets, credentials and environment-specific settings are excluded from version control.

AI services and Azure resources must be configured separately.

## Project status

**Active development — experimental / learning project.**

Features and architecture are subject to ongoing refinement as new capabilities are tested and integrated.

---

**Author:** Javier Jardón  
Business & Operations Transformation Consultant | AI Solutions  
[LinkedIn](https://www.linkedin.com/) · [GitHub](https://github.com/javierjardon-oviedo)
