# 🛢️ Crude Oil Intelligence Platform

An automated, microservice-based platform for monitoring supply-side indicators in the crude oil market. This system aggregates official reports, macroeconomic data, real-time geopolitical sentiment, and **computer vision-based satellite imagery analysis** to provide early-warning signals for inventory drawdowns and price movements.

![Dashboard Preview](https://via.placeholder.com/1000x500.png?text=Crude+Oil+Intelligence+Dashboard) *(Replace with actual screenshot)*

## 🌟 Key Features

*   **🛰️ Satellite Inventory Analysis**: Automated pipeline that downloads Sentinel-2 optical imagery via the Copernicus Sentinel Hub Process API, isolates the Cushing, OK tank farm, and uses computer vision (Hough Circle Transform + Shadow Geometry) to estimate floating-roof tank fill levels.
*   **📦 Official Supply Tracking**: Automatic ingestion of weekly EIA crude oil inventory reports.
*   **😰 Geopolitical Fear Index**: Monitors global news headlines via NewsAPI, applies FinBERT and VADER NLP sentiment models, and calculates a rolling "Fear Index" to quantify supply disruption risks.
*   **💱 Macro Indicators**: Tracks USD/INR exchange rates and Federal Funds Rates via the FRED API.
*   **📊 Premium Dashboard**: A Bloomberg-style dark-mode Streamlit dashboard that overlays satellite volume estimates against official EIA reports, complete with automatic divergence alerts.
*   **📈 MCX Market Data**: WebSocket integration hook for live MCX Crude F&O price feeds.

## 🏗️ Architecture

The platform runs entirely in Docker and consists of the following components:

1.  **TimescaleDB (`crude_timescaledb`)**: PostgreSQL database optimized for time-series data storage.
2.  **Orchestrator (`crude_orchestrator`)**: Python worker that manages continuous ingestion jobs, computer vision processing, and NLP sentiment analysis.
3.  **Dashboard (`crude_dashboard`)**: Streamlit web application for interactive visualization.

## 🚀 Getting Started

### Prerequisites
*   Docker and Docker Compose
*   Free API Keys / Accounts for the following services:
    *   **EIA API**: [Register here](https://www.eia.gov/opendata/register.php)
    *   **FRED API**: [Register here](https://fred.stlouisfed.org/docs/api/api_key.html)
    *   **NewsAPI**: [Register here](https://newsapi.org/register)
    *   **Copernicus CDSE** (Sentinel Hub): [Register here](https://dataspace.copernicus.eu/)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/crude-oil-intel.git
    cd crude-oil-intel
    ```

2.  **Configure Environment Variables:**
    Copy the example environment file and fill in your actual API keys.
    ```bash
    cp .env.example .env
    ```
    *Note: You must register for a free account at [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/) to access Sentinel-2 imagery.*

3.  **Build and Run the Stack:**
    ```bash
    docker compose up -d --build
    ```
    This will start the database, run the database migrations automatically, start the background orchestrator, and launch the web dashboard.

4.  **View the Dashboard:**
    Open your browser and navigate to:
    [http://localhost:8501](http://localhost:8501)

## 📁 Repository Structure

```text
.
├── dashboard/               # Streamlit web application
│   └── app.py               # Main UI and charting logic
├── ingestion/               # External API clients
│   ├── api_clients.py       # EIA, FRED, NewsAPI, Copernicus
│   └── kite_websocket.py    # MCX live feed hooks
├── processing/              # Analytical engines
│   ├── nlp_processor.py     # FinBERT sentiment analysis
│   └── tank_detector.py     # Sentinel-2 CV shadow analysis
├── sql/                     # Database schemas
├── storage/                 # Database interaction layer
├── orchestrator.py          # Main job scheduler
├── docker-compose.yml       # Infrastructure definition
└── requirements.txt         # Python dependencies
```

## ⚠️ Disclaimer

This software is for informational and educational purposes only. It does not constitute financial advice. The computer vision satellite estimates are highly experimental and subject to weather/cloud interference. Trade at your own risk.

## 📄 License

MIT License
