# GeoCPT-Analyzer

GeoCPT Analyzer is a Streamlit web application for CPT/CPTu soil profiling and preliminary geotechnical screening.

## Features

- CSV and Excel CPT upload
- PDF and screenshot/image upload
- Optional AI-assisted graph digitization
- Editable review table before calculations
- Automatic friction ratio `Rf`
- Robertson-style normalized `Qtn`, `Fr`, and `Ic`
- SBTn soil behavior column
- `qt`, `fs`, and `Rf` versus depth plots
- Optional pore-pressure parameter `Bq`
- Additional-review flags for weak/fine-grained behavior
- Foundation geometry and load input boxes
- Preliminary foundation screening recommendations
- Downloadable analyzed CSV

## Required CSV / Excel data

The simplest format is:

```csv
depth,qt,fs,u2
0.5,150,1.2,10
1.0,160,1.1,12
```

`u2` is optional.

The app lets you select units for depth, qt, fs, and u2.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload all files in this project to your GitHub repository.
2. Go to Streamlit Community Cloud.
3. Create a new app.
4. Choose the repository `GeoCPT-Analyzer`.
5. Branch: `main`
6. Main file path: `app.py`
7. Deploy.

## Enable PDF / screenshot graph extraction

CSV and Excel analysis work without an API key.

For graph extraction, add this to Streamlit **App settings → Secrets**:

```toml
OPENAI_API_KEY = "your-api-key"
OPENAI_MODEL = "gpt-5"
```

Do **not** commit your API key to GitHub.

The app uses OpenAI image inputs only when you press the graph-extraction button. Extracted values are shown in an editable table and must be reviewed before analysis.

## Engineering limitations

This application is intended for visualization, screening, and workflow support.

- CPT soil behavior type is not identical to USCS classification.
- Sensitive-soil flags are review flags, not diagnoses.
- Bearing capacity, settlement, liquefaction, and pile/shaft capacity require project-specific methods and engineering judgment.
- Final recommendations should be reviewed by an appropriately qualified geotechnical engineer.

## Reference basis

P.K. Robertson (2009), *Interpretation of cone penetration tests — a unified approach*, Canadian Geotechnical Journal 46(11), together with Robertson CPT soil-behavior-type guidance and subsequent updates.
