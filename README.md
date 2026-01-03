# Toxicity Detection Project

A full-stack AI-powered toxicity detection system using a pre-trained TensorFlow model.

## 🏗️ Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   React Frontend│────▶│  Node.js Backend│────▶│ Python Model    │
│   (Port 5173)   │     │   (Port 5000)   │     │ Service (5001)  │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        ▼
                                                ┌─────────────────┐
                                                │   toxicity.h5   │
                                                │  (TF/Keras)     │
                                                └─────────────────┘
```

## 📁 Project Structure

```
├── frontend/               # React Frontend (Vite)
│   ├── src/
│   │   ├── App.jsx        # Main React component
│   │   ├── App.css        # Component styles
│   │   ├── index.css      # Global styles
│   │   └── main.jsx       # Entry point
│   └── package.json
│
├── backend/                # Node.js API Server
│   ├── server.js          # Express server
│   ├── .env               # Environment config
│   └── package.json
│
├── python-model/           # Python Model Service
│   ├── app.py             # Flask API for TensorFlow model
│   └── requirements.txt   # Python dependencies
│
└── toxicity.h5            # Pre-trained TensorFlow model
```

## 🚀 Getting Started

### Prerequisites

- Node.js 18+
- Python 3.8+
- npm or yarn

### 1. Start the Python Model Service

```bash
cd python-model
pip install -r requirements.txt
python app.py
```

The model service will run on `http://localhost:5001`

### 2. Start the Node.js Backend

```bash
cd backend
npm install
npm run dev
```

The API server will run on `http://localhost:5000`

### 3. Start the React Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend will run on `http://localhost:5173`

## 🔌 API Endpoints

### Node.js Backend (Port 5000)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/analyze` | Analyze text for toxicity |
| POST | `/api/analyze/batch` | Batch analyze multiple texts |
| GET | `/api/history` | Get analysis history |
| DELETE | `/api/history` | Clear history |
| GET | `/api/stats` | Get usage statistics |
| GET | `/api/model-info` | Get model information |

### Python Model Service (Port 5001)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Make toxicity prediction |
| GET | `/model-info` | Get model details |

## 🎨 Features

- **Real-time Analysis**: Instant toxicity detection with live results
- **Multiple Categories**: Detects toxic, severe toxic, obscene, threat, insult, and identity hate
- **Beautiful UI**: Modern dark theme with animations and glassmorphism
- **History Tracking**: Keep track of previous analyses
- **Statistics Dashboard**: Visual stats of analyzed content
- **Responsive Design**: Works on all device sizes

## 🧠 Model Information

The `toxicity.h5` model is trained to detect 6 categories of toxicity:

1. **Toxic** - General toxic content
2. **Severe Toxic** - Extremely harmful content
3. **Obscene** - Profane or vulgar content
4. **Threat** - Threatening language
5. **Insult** - Insulting language
6. **Identity Hate** - Hate speech against identity groups

## 📝 License

MIT License
