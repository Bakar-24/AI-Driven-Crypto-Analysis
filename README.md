# 📈 AI-Driven Crypto Analysis

> **An intelligent, Shariah-compliant cryptocurrency market evaluation and educational platform powered by Django, Quantitative Technical Analysis, and a Local RAG AI Pipeline.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-5.1.5-092E20?logo=django&logoColor=white)
![Ollama](https://img.shields.io/badge/AI-DeepSeek--r1%3A1.5b-black)
![LangChain](https://img.shields.io/badge/RAG-LangChain%20%2B%20FAISS-green)
![Frontend](https://img.shields.io/badge/UI-TailwindCSS%20%26%20Chart.js-38B2AC)

---

## 📌 Project Overview

**AI-Driven Crypto Analysis** bridges the gap between complex quantitative trading indicators and beginner-friendly financial education. Designed specifically around **Islamic Finance (Shariah-compliant) principles**, the platform promotes risk-managed **Spot Trading** while eliminating emotional bias through data-driven signals and an interactive local AI Mentor.

Developed as a **BS Computer Science Final Year Project (Session 2022–2026)** at the **University of Gujrat (UOG)**.

---

## ✨ Key Features

* **🤖 Quantitative 3-Tier Signal Predictor:**
  * Fetches real-time and historical OHLCV market data via `yfinance`.
  * Computes **RSI (14)**, **MACD**, **EMAs (9, 21, 50, 200)**, and **Support/Resistance** clusters using `pandas` and `NumPy`.
  * Generates weighted confidence scores (`BUY` / `HOLD` / `SELL`) with **3-Tier Entry/Exit targets**, automated Stop-Loss levels, and fixed **5% position sizing** for strict risk management.
* **🧠 Shariah-Compliant AI Trading Mentor (Local RAG Pipeline):**
  * Powered locally by **DeepSeek-r1:1.5b** via **Ollama**—ensuring **$0 API cost** and complete user data privacy.
  * Uses **LangChain**, `nomic-embed-text`, and **FAISS Vector Database** to retrieve context from a curated 120+ topic knowledge base (`trading_beginner_dataset.json`), preventing AI hallucinations.
  * Built-in strict adherence to **Spot Trading** rules, prohibiting leverage, margin, and interest-based derivatives.
* **📊 Interactive Market Dashboard & Live Sentiment:**
  * Real-time top cryptocurrency market tracker powered by the **CoinGecko API** with local memory caching.
  * Live crypto news feed via **NewsData.io API** with category filtering and market sentiment tags.
  * Interactive price visualizations built with **Chart.js** and **Tailwind CSS**.
* **🔐 Enterprise-Grade Authentication & Security:**
  * Custom user registration with country-currency validation and **Gmail SMTP 6-digit OTP** email verification.
  * IP-based login rate limiting (15-minute lockout after 3 failed attempts) using Django's caching framework.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Framework** | Python 3.x, Django 5.1.5 |
| **AI & RAG Engine** | Ollama (`deepseek-r1:1.5b`), `nomic-embed-text`, LangChain, FAISS |
| **Data Science & APIs** | Pandas, NumPy, yfinance, CoinGecko API, NewsData.io API |
| **Frontend & Visuals** | HTML5, Tailwind CSS, Vanilla JavaScript (ES6+), Chart.js |
| **Database & Caching** | SQLite3, Django `LocMemCache` |

---

## 📂 Project Structure

```text
trading_project/
├── manage.py
├── requirements.txt
├── README.md
├── templates/
│   ├── home.html                  # Main dashboard (Live prices & news)
│   ├── trading_signal.html        # 3-Tier signal generator & Chart.js UI
│   ├── chat.html                  # RAG-powered AI Mentor chat interface
│   └── authentication/            # Login, Register, OTP & Password Reset UI
├── trading_project/
│   ├── settings.py                # Project configuration, SMTP & Cache setup
│   └── urls.py                    # Root URL routing
└── trading_app/
    ├── models.py                  # UserProfile, ChatSession, ChatMessage, OTP models
    ├── views.py                   # API endpoints, RAG chain & Auth controllers
    ├── prediction_model.py        # RSI, MACD, EMA & 3-Tier risk scoring engine
    └── trading_beginner_dataset.json # Curated Shariah-compliant trading knowledge base