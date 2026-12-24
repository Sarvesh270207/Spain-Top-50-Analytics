# Spain Top 50 Music Analytics

## Project Overview

This project analyzes Spain Top 50 songs to understand chart performance, song lifecycle, playlist rotation, content maturity, and release characteristics.

An interactive Streamlit dashboard was developed using Python to explore trends and present key findings.

## Objectives

- Analyze song chart longevity and peak positions.
- Track playlist entries, exits, and retention.
- Study playlist turnover and stability.
- Compare explicit and non-explicit songs.
- Analyze album vs single performance.
- Explore the relationship between popularity and chart longevity.

## Dataset

| Metric | Value |
|---|---:|
| Cleaned observations | 27,700 |
| Chart snapshots | 554 |
| Tracks per snapshot | 50 |
| Unique track keys | 575 |
| Unique artists | 306 |
| Study period | May 2024 – November 2025 |

## Tools & Technologies

- Python
- Pandas
- Plotly
- Streamlit
- Matplotlib
- GitHub

## Key Findings

- Average observed chart days: **48.17**
- Average playlist turnover: **3.45%**
- Average retention rate: **96.55%**
- 169 tracks reached the Top 10.
- Non-explicit tracks averaged 50.01 observed chart days.
- Single-classified tracks averaged 56.43 observed chart days.
- Popularity had a positive correlation of 0.371 with observed chart days.

## Dashboard Features

The Streamlit dashboard includes:

1. Overview
2. Song Lifecycle
3. Entry vs Exit Analysis
4. Lifecycle Stage Distribution
5. Content Maturity Analysis
6. Release Analysis
7. Playlist Churn Analytics

**Interactive filters:** Date range, lifecycle stage, explicit content, and album type.

## Repository Structure

```text
Spain-Top-50-Analytics/
├── Scripts/
├── analysis_data/
├── dashboard/
│   └── app.py
├── dashboard_data/
├── validation_reports/
├── visualizations/
├── README.md
└── requirements.txt
```

## Run Locally

```bash
git clone https://github.com/YOUR-USERNAME/Spain-Top-50-Analytics.git
cd Spain-Top-50-Analytics
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Limitations

- Analysis is limited to available chart observations.
- Observed chart days do not necessarily represent continuous chart presence.
- Popularity does not represent actual streaming counts.
- Correlation does not establish causation.

## Author

**Sarvesh Sanjay Pal**

**Project:** Content Maturity, Release Lifecycle & Playlist Rotation Analysis of Spain Top 50 Songs
