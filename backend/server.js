/**
 * Toxicity Detection API Server
 * Node.js Express backend that interfaces with Python model service
 */

const express = require('express');
const cors = require('cors');
const helmet = require('helmet');
const morgan = require('morgan');
const axios = require('axios');
const rateLimit = require('express-rate-limit');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 5000;
const PYTHON_MODEL_URL = process.env.PYTHON_MODEL_URL || 'http://localhost:5001';

// Middleware
app.use(helmet());
app.use(cors());
app.use(express.json());
app.use(morgan('dev'));

// Rate limiting (relaxed for development)
const limiter = rateLimit({
    windowMs: 1 * 60 * 1000, // 1 minute
    max: 1000, // limit each IP to 1000 requests per minute
    message: { error: 'Too many requests, please try again later.' }
});
app.use('/api/', limiter);

// Store analysis history (in-memory for demo, use database in production)
let analysisHistory = [];
let analysisStats = {
    totalAnalyses: 0,
    toxicCount: 0,
    nonToxicCount: 0
};

// Routes

/**
 * Health check endpoint
 */
app.get('/api/health', async (req, res) => {
    try {
        const modelHealth = await axios.get(`${PYTHON_MODEL_URL}/health`);
        res.json({
            status: 'healthy',
            server: 'Node.js backend',
            modelService: modelHealth.data
        });
    } catch (error) {
        res.json({
            status: 'healthy',
            server: 'Node.js backend',
            modelService: { status: 'unreachable', error: error.message }
        });
    }
});

/**
 * Analyze text for toxicity
 */
app.post('/api/analyze', async (req, res) => {
    try {
        const { text } = req.body;

        if (!text || !text.trim()) {
            return res.status(400).json({
                success: false,
                error: 'Text is required'
            });
        }

        // Call Python model service
        const response = await axios.post(`${PYTHON_MODEL_URL}/predict`, { text });
        const result = response.data;

        // Update statistics
        analysisStats.totalAnalyses++;
        if (result.is_toxic) {
            analysisStats.toxicCount++;
        } else {
            analysisStats.nonToxicCount++;
        }

        // Add to history
        const historyEntry = {
            id: Date.now(),
            text: text.substring(0, 100) + (text.length > 100 ? '...' : ''),
            fullText: text,
            result: result,
            timestamp: new Date().toISOString()
        };
        analysisHistory.unshift(historyEntry);

        // Keep only last 50 entries
        if (analysisHistory.length > 50) {
            analysisHistory = analysisHistory.slice(0, 50);
        }

        res.json({
            success: true,
            id: historyEntry.id,
            text: text,
            predictions: result.predictions,
            is_toxic: result.is_toxic,
            overall_toxicity: result.overall_toxicity,
            timestamp: historyEntry.timestamp
        });

    } catch (error) {
        console.error('Analysis error:', error.message);

        // Fallback response if model service is down
        const fallbackPredictions = generateFallbackPrediction(req.body.text);

        res.json({
            success: true,
            text: req.body.text,
            predictions: fallbackPredictions.predictions,
            is_toxic: fallbackPredictions.is_toxic,
            overall_toxicity: fallbackPredictions.overall_toxicity,
            message: 'Using fallback prediction',
            timestamp: new Date().toISOString()
        });
    }
});

/**
 * Batch analyze multiple texts
 */
app.post('/api/analyze/batch', async (req, res) => {
    try {
        const { texts } = req.body;

        if (!texts || !Array.isArray(texts) || texts.length === 0) {
            return res.status(400).json({
                success: false,
                error: 'Array of texts is required'
            });
        }

        if (texts.length > 10) {
            return res.status(400).json({
                success: false,
                error: 'Maximum 10 texts per batch'
            });
        }

        const results = await Promise.all(
            texts.map(async (text) => {
                try {
                    const response = await axios.post(`${PYTHON_MODEL_URL}/predict`, { text });
                    return { text, ...response.data };
                } catch (error) {
                    return {
                        text,
                        ...generateFallbackPrediction(text),
                        fallback: true
                    };
                }
            })
        );

        res.json({
            success: true,
            results,
            count: results.length
        });

    } catch (error) {
        res.status(500).json({
            success: false,
            error: error.message
        });
    }
});

/**
 * Get analysis history
 */
app.get('/api/history', (req, res) => {
    const limit = parseInt(req.query.limit) || 20;
    res.json({
        success: true,
        history: analysisHistory.slice(0, limit),
        total: analysisHistory.length
    });
});

/**
 * Get statistics
 */
app.get('/api/stats', (req, res) => {
    res.json({
        success: true,
        stats: {
            ...analysisStats,
            toxicPercentage: analysisStats.totalAnalyses > 0
                ? ((analysisStats.toxicCount / analysisStats.totalAnalyses) * 100).toFixed(2)
                : 0
        }
    });
});

/**
 * Get model information
 */
app.get('/api/model-info', async (req, res) => {
    try {
        const response = await axios.get(`${PYTHON_MODEL_URL}/model-info`);
        res.json({
            success: true,
            ...response.data
        });
    } catch (error) {
        res.json({
            success: false,
            error: 'Unable to fetch model information',
            message: error.message
        });
    }
});

/**
 * Clear history
 */
app.delete('/api/history', (req, res) => {
    analysisHistory = [];
    res.json({
        success: true,
        message: 'History cleared'
    });
});

/**
 * Reset statistics
 */
app.post('/api/stats/reset', (req, res) => {
    analysisStats = {
        totalAnalyses: 0,
        toxicCount: 0,
        nonToxicCount: 0
    };
    res.json({
        success: true,
        message: 'Statistics reset'
    });
});

/**
 * Generate fallback prediction when model is unavailable
 */
function generateFallbackPrediction(text) {
    // Simple keyword-based fallback
    const toxicKeywords = ['hate', 'kill', 'stupid', 'idiot', 'dumb', 'ugly', 'die'];
    const lowerText = text.toLowerCase();

    let baseScore = 0.1;
    toxicKeywords.forEach(keyword => {
        if (lowerText.includes(keyword)) {
            baseScore += 0.15;
        }
    });

    baseScore = Math.min(baseScore, 0.95);

    return {
        predictions: {
            toxic: baseScore,
            severe_toxic: baseScore * 0.3,
            obscene: baseScore * 0.5,
            threat: baseScore * 0.2,
            insult: baseScore * 0.7,
            identity_hate: baseScore * 0.25
        },
        is_toxic: baseScore > 0.5,
        overall_toxicity: baseScore
    };
}

// Error handling middleware
app.use((err, req, res, next) => {
    console.error(err.stack);
    res.status(500).json({
        success: false,
        error: 'Internal server error'
    });
});

// 404 handler
app.use((req, res) => {
    res.status(404).json({
        success: false,
        error: 'Route not found'
    });
});

// Start server
app.listen(PORT, () => {
    console.log(`
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║   🛡️  Toxicity Detection API Server                       ║
║                                                           ║
║   Server running on: http://localhost:${PORT}              ║
║   Model service: ${PYTHON_MODEL_URL}                       ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
    `);
});
