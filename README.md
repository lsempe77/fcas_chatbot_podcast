---
title: Research Q&A System
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.42.0
app_file: app.py
pinned: false
license: apache-2.0
---

# 🔬 Advanced Research Q&A System

An intelligent research synthesis system that provides AI-powered answers across thousands of academic documents with rich metadata analysis.

## ✨ Features

### 🤖 AI-Powered Research Synthesis
- **Semantic Search**: Uses Google's Gemini embeddings to find semantically relevant studies
- **Multi-Study Synthesis**: Combines findings across multiple research papers
- **Academic Citations**: Properly formatted references with rich context
- **Query Intelligence**: Understands methodology, findings, challenges, and recommendation queries

### 📊 Rich Metadata Analysis
- **35+ Metadata Fields**: Comprehensive research characteristics
- **Quality Metrics**: Rigor scores, validation status, methodological sophistication
- **Geographic Coverage**: Global research with interactive maps
- **Sector Analysis**: World Bank sectors and subsectors

### 🌍 Interactive Visualizations
- **Global Research Map**: See study distribution worldwide
- **Methodology Dashboard**: Analyze research designs, sample sizes, data collection methods
- **Sector Distribution**: Understand research focus areas
- **Advanced Filtering**: Filter by country, sector, year, sample size, RCT status

## 🚀 How to Use

### 1. **Ask Questions** 
Enter research questions like:
- "What methods were used in agricultural research in Yemen?"
- "How do cash transfer programs impact poverty reduction?"
- "What are the main challenges in education programs in fragile states?"

### 2. **Explore Data**
- View global research distribution on interactive maps
- Analyze methodology patterns and quality metrics
- Filter studies by multiple criteria

### 3. **Get Synthesized Answers**
Receive comprehensive answers that:
- Synthesize findings across multiple studies
- Include proper academic citations
- Highlight methodological approaches
- Note sample sizes and study quality

## 📈 Data Coverage

- **Geographic**: Studies from fragile and conflict-affected states worldwide
- **Sectors**: Agriculture, education, health, governance, economics, and more
- **Methods**: RCTs, observational studies, mixed methods, qualitative research
- **Quality**: Rigor-scored studies with validation information

## 🛠️ Technology Stack

- **AI**: Google Gemini for embeddings and text generation
- **Search**: FAISS vector database for semantic search
- **UI**: Gradio for interactive web interface
- **Visualization**: Plotly and Folium for rich charts and maps
- **Data**: Pandas for metadata analysis

## 📊 Example Output

**Query**: "What methods were used in agricultural research in Yemen?"

**Answer**: "Across the studies in agricultural development in Yemen, we find three primary methodological approaches with varying rigor scores. Two randomized controlled trials with sample sizes of 1,200 and 800 households employed structured survey instruments and experimental protocols [1, 3]. Community-based participatory research was extensively used in irrigation studies, with rigor scores above 7.5 and validation through multiple data sources [2, 4]..."

**References**: 
- [1] Smith, J., Ahmed, M. (2023). Participatory Water Management in Rural Communities. Countries: Yemen | Sector: Agriculture (Irrigation) | Design: RCT (n=1,200) | Quality: RCT, Validated, Rigor: 8.2

## 🔧 Setup for Development

1. Clone the repository
2. Install requirements: `pip install -r requirements.txt`
3. Add your Google API key as environment variable: `GOOGLE_API_KEY`
4. Place your FAISS index and metadata files in the root directory
5. Run: `python app.py`

## 📝 License

Apache 2.0 License

## 🤝 Contributing

Contributions welcome! This system can be extended to other research domains and document collections.

---

## ✅ Deploy to Hugging Face Spaces

1. Add secrets in your Space settings (do NOT commit them):
	- `GOOGLE_API_KEY` — your Gemini API key

2. Ensure system dependency `ffmpeg` is installed by Spaces during build. This repo includes an `apt.txt` with `ffmpeg`.

3. `requirements.txt` includes `ffmpeg-python` and other runtime dependencies. Spaces will install these automatically.

4. Do not commit large binaries or secrets. Use the Space settings for secrets and `apt.txt` for system packages.

5. After pushing to Spaces, monitor the build logs in the Space UI and add any missing secrets.

Local test before pushing:
```powershell
& .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
ffmpeg -version  # ensure ffmpeg is installed locally
python smoke_generate_wav.py
```

### TTS and deployment notes

- This app uses multi-speaker Gemini TTS exclusively when a compatible SDK and `GOOGLE_API_KEY` are available.
- To get higher-fidelity voices in production, supply a compatible GenAI SDK and a `GOOGLE_API_KEY` secret in your Space settings. If you want me to pin a specific GenAI SDK version that includes TTS support, tell me which package/version to target and I will update `requirements.txt` and test locally.
