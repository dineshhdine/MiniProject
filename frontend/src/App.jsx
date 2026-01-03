/**
 * Toxicity Detector - Main Application
 * A beautiful React frontend for AI-powered text toxicity detection
 */

import { useState, useEffect } from 'react';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';
import {
  FiShield,
  FiAlertTriangle,
  FiCheckCircle,
  FiSend,
  FiTrash2,
  FiClock,
  FiActivity,
  FiZap,
  FiTrendingUp,
  FiInfo,
  FiTarget,
  FiCpu,
  FiLayers,
  FiRefreshCw
} from 'react-icons/fi';
import './App.css';

// API Base URL
const API_URL = 'http://localhost:5000/api';

function App() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [stats, setStats] = useState({
    totalAnalyses: 0,
    toxicCount: 0,
    nonToxicCount: 0,
    toxicPercentage: 0
  });
  const [modelInfo, setModelInfo] = useState(null);
  const [error, setError] = useState(null);

  // Fetch stats and history on mount
  useEffect(() => {
    fetchStats();
    fetchHistory();
    fetchModelInfo();
  }, []);

  const fetchStats = async () => {
    try {
      const response = await axios.get(`${API_URL}/stats`);
      if (response.data.success) {
        setStats(response.data.stats);
      }
    } catch (err) {
      console.error('Error fetching stats:', err);
    }
  };

  const fetchHistory = async () => {
    try {
      const response = await axios.get(`${API_URL}/history?limit=10`);
      if (response.data.success) {
        setHistory(response.data.history);
      }
    } catch (err) {
      console.error('Error fetching history:', err);
    }
  };

  const fetchModelInfo = async () => {
    try {
      const response = await axios.get(`${API_URL}/model-info`);
      if (response.data.success) {
        setModelInfo(response.data);
      }
    } catch (err) {
      console.error('Error fetching model info:', err);
    }
  };

  const analyzeText = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);

    try {
      const response = await axios.post(`${API_URL}/analyze`, { text });

      if (response.data.success) {
        setResult(response.data);
        fetchStats();
        fetchHistory();
      } else {
        setError(response.data.error || 'Analysis failed');
      }
    } catch (err) {
      console.error('Analysis error:', err);
      setError(err.response?.data?.error || 'Failed to connect to the server');
    } finally {
      setLoading(false);
    }
  };

  const clearHistory = async () => {
    try {
      await axios.delete(`${API_URL}/history`);
      setHistory([]);
    } catch (err) {
      console.error('Error clearing history:', err);
    }
  };

  const getToxicityColor = (score) => {
    if (score < 0.3) return 'var(--success)';
    if (score < 0.6) return 'var(--warning)';
    return 'var(--danger)';
  };

  const getToxicityClass = (score) => {
    if (score < 0.3) return 'success';
    if (score < 0.6) return 'warning';
    return 'danger';
  };

  const formatDate = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleTimeString('en-US', {
      hour: '2-digit',
      minute: '2-digit',
      hour12: true
    });
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-content">
          <div className="logo">
            <div className="logo-icon">
              <FiShield />
            </div>
            <div className="logo-text">
              <h1>ToxiGuard</h1>
              <span>AI-Powered Content Analysis</span>
            </div>
          </div>
          <div className="header-stats">
            <div className="stat-item">
              <div className="stat-value">{stats.totalAnalyses}</div>
              <div className="stat-label">Analyzed</div>
            </div>
            <div className="stat-item">
              <div className="stat-value text-success">{stats.nonToxicCount}</div>
              <div className="stat-label">Safe</div>
            </div>
            <div className="stat-item">
              <div className="stat-value text-danger">{stats.toxicCount}</div>
              <div className="stat-label">Toxic</div>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="main-content">
        {/* Hero Section */}
        <section className="hero-section">
          <motion.h1
            className="hero-title"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6 }}
          >
            Detect <span className="gradient-text">Toxicity</span> Instantly
          </motion.h1>
          <motion.p
            className="hero-subtitle"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1 }}
          >
            Powered by advanced deep learning, our AI analyzes text for harmful content
            including toxicity, threats, insults, and more.
          </motion.p>
        </section>

        {/* Stats Grid */}
        <div className="stats-grid">
          <motion.div
            className="card stat-card"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 }}
          >
            <div className="stat-card-icon"><FiActivity /></div>
            <div className="stat-card-value">{stats.totalAnalyses}</div>
            <div className="stat-card-label">Total Analyses</div>
          </motion.div>
          <motion.div
            className="card stat-card"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
          >
            <div className="stat-card-icon"><FiCheckCircle /></div>
            <div className="stat-card-value" style={{ color: 'var(--success)' }}>{stats.nonToxicCount}</div>
            <div className="stat-card-label">Safe Content</div>
          </motion.div>
          <motion.div
            className="card stat-card"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.3 }}
          >
            <div className="stat-card-icon"><FiAlertTriangle /></div>
            <div className="stat-card-value" style={{ color: 'var(--danger)' }}>{stats.toxicCount}</div>
            <div className="stat-card-label">Toxic Content</div>
          </motion.div>
          <motion.div
            className="card stat-card"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.4 }}
          >
            <div className="stat-card-icon"><FiTrendingUp /></div>
            <div className="stat-card-value">{stats.toxicPercentage}%</div>
            <div className="stat-card-label">Toxicity Rate</div>
          </motion.div>
        </div>

        {/* Analysis Section */}
        <div className="analysis-section">
          {/* Input Card */}
          <motion.div
            className="card input-card"
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5 }}
          >
            <h2><FiZap /> Analyze Text</h2>
            <div className="text-input-container">
              <textarea
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Enter or paste the text you want to analyze for toxicity..."
                disabled={loading}
              />
              <div className="char-count">{text.length} characters</div>
            </div>
            <div className="input-actions">
              <button
                className="btn btn-primary analyze-btn"
                onClick={analyzeText}
                disabled={!text.trim() || loading}
              >
                {loading ? (
                  <>
                    <div className="spinner"></div>
                    Analyzing...
                  </>
                ) : (
                  <>
                    <FiSend /> Analyze
                  </>
                )}
              </button>
              <button
                className="btn btn-secondary"
                onClick={() => { setText(''); setResult(null); }}
                disabled={loading}
              >
                <FiTrash2 /> Clear
              </button>
            </div>
            {error && (
              <motion.div
                className="mt-4 p-4 rounded"
                style={{ background: 'var(--danger-bg)', border: '1px solid var(--danger)' }}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
              >
                <p className="text-danger">{error}</p>
              </motion.div>
            )}
          </motion.div>

          {/* Results Card */}
          <motion.div
            className="card results-card"
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5 }}
          >
            <h2><FiTarget /> Analysis Results</h2>

            <AnimatePresence mode="wait">
              {result ? (
                <motion.div
                  key="result"
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -20 }}
                  transition={{ duration: 0.3 }}
                >
                  {/* Summary */}
                  <div className={`result-summary ${result.is_toxic ? 'toxic' : 'safe'}`}>
                    <div className="result-icon">
                      {result.is_toxic ? '⚠️' : '✅'}
                    </div>
                    <div className="result-info">
                      <h3>{result.is_toxic ? 'Toxic Content Detected' : 'Content is Safe'}</h3>
                      <p>
                        {result.is_toxic
                          ? 'This text contains potentially harmful or offensive content.'
                          : 'No harmful content was detected in this text.'}
                      </p>
                    </div>
                    <div className="overall-score">
                      <div
                        className="score-value"
                        style={{ color: getToxicityColor(result.overall_toxicity) }}
                      >
                        {(result.overall_toxicity * 100).toFixed(2)}%
                      </div>
                      <div className="score-label">Toxicity</div>
                    </div>
                  </div>

                  {/* Category Breakdown */}
                  <div className="toxicity-categories">
                    {Object.entries(result.predictions).map(([category, score], index) => (
                      <motion.div
                        key={category}
                        className="category-item"
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: index * 0.1 }}
                      >
                        <span className="category-label">
                          {category.replace(/_/g, ' ')}
                        </span>
                        <div className="category-bar">
                          <motion.div
                            className={`category-bar-fill ${getToxicityClass(score)}`}
                            initial={{ width: 0 }}
                            animate={{ width: `${score * 100}%` }}
                            transition={{ duration: 0.6, delay: index * 0.1 }}
                            style={{
                              background: `linear-gradient(90deg, ${getToxicityColor(score)}80, ${getToxicityColor(score)})`
                            }}
                          />
                        </div>
                        <span
                          className="category-value"
                          style={{ color: getToxicityColor(score) }}
                        >
                          {(score * 100).toFixed(2)}%
                        </span>
                      </motion.div>
                    ))}
                  </div>
                </motion.div>
              ) : (
                <motion.div
                  key="empty"
                  className="empty-state"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                >
                  <div className="empty-state-icon">
                    <FiShield />
                  </div>
                  <p className="empty-state-text">
                    Enter text in the input field and click "Analyze" to detect toxicity levels.
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>
        </div>

        {/* History Section */}
        <motion.section
          className="card history-section"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
        >
          <div className="section-header">
            <h2><FiClock /> Recent Analyses</h2>
            {history.length > 0 && (
              <button className="btn btn-secondary" onClick={clearHistory}>
                <FiTrash2 /> Clear History
              </button>
            )}
          </div>

          {history.length > 0 ? (
            <div className="history-list">
              {history.map((item, index) => (
                <motion.div
                  key={item.id}
                  className="history-item"
                  initial={{ opacity: 0, x: -20 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: index * 0.05 }}
                  onClick={() => {
                    setText(item.fullText);
                    setResult(item.result);
                  }}
                >
                  <div className="history-status">
                    {item.result.is_toxic ? '⚠️' : '✅'}
                  </div>
                  <div className="history-content">
                    <div className="history-text">{item.text}</div>
                    <div className="history-meta">
                      {formatDate(item.timestamp)}
                    </div>
                  </div>
                  <div className={`history-score ${item.result.is_toxic ? 'toxic' : 'safe'}`}>
                    {(item.result.overall_toxicity * 100).toFixed(2)}%
                  </div>
                </motion.div>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <p className="empty-state-text">No analysis history yet. Start analyzing text to see results here.</p>
            </div>
          )}
        </motion.section>

        {/* Model Info Section */}
        <motion.section
          className="card model-info-section"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.4 }}
        >
          <div className="section-header">
            <h2><FiInfo /> Model Information</h2>
            <button className="btn btn-secondary" onClick={fetchModelInfo}>
              <FiRefreshCw /> Refresh
            </button>
          </div>
          <div className="model-info-grid">
            <div className="model-info-item">
              <FiCpu />
              <div className="info-text">
                <div className="info-label">Model Status</div>
                <div className="info-value">
                  {modelInfo?.loaded ? '🟢 Loaded' : '🟡 Initializing'}
                </div>
              </div>
            </div>
            <div className="model-info-item">
              <FiLayers />
              <div className="info-text">
                <div className="info-label">Model File</div>
                <div className="info-value">toxicity.h5</div>
              </div>
            </div>
            <div className="model-info-item">
              <FiTarget />
              <div className="info-text">
                <div className="info-label">Categories</div>
                <div className="info-value">6 Toxicity Classes</div>
              </div>
            </div>
            <div className="model-info-item">
              <FiZap />
              <div className="info-text">
                <div className="info-label">Framework</div>
                <div className="info-value">TensorFlow / Keras</div>
              </div>
            </div>
          </div>
        </motion.section>
      </main>

      {/* Footer */}
      <footer className="footer">
        <p>
          🛡️ ToxiGuard - AI-Powered Toxicity Detection System |
          Built with React, Node.js & TensorFlow
        </p>
      </footer>
    </div>
  );
}

export default App;
