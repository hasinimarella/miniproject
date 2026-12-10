// Dashboard JavaScript
const API_BASE = 'http://localhost:5000/api';

// Initialize Dashboard
document.addEventListener('DOMContentLoaded', function() {
    loadDashboard();
    setInterval(updateTime, 1000);
    setInterval(loadDashboard, 30000); // Refresh every 30 seconds
});

function updateTime() {
    const now = new Date();
    document.getElementById('lastUpdate').textContent = now.toLocaleTimeString();
}

async function loadDashboard() {
    try {
        // Load overview
        const overviewRes = await axios.get(`${API_BASE}/dashboard/overview`);
        const overview = overviewRes.data.dashboard;

        // Update metrics
        updateMetrics(overview);
        updateCharts(overview);
        updateAlerts();
        updateIssueClusters();
        updateFacilityMetrics();
        updateEmotions();
    } catch (error) {
        console.error('Error loading dashboard:', error);
    }
}

function updateMetrics(overview) {
    // Update from sentiment summary
    const sentiment = overview.sentiment_summary;
    document.getElementById('totalReviews').textContent = sentiment.total_reviews_week || 0;
    document.getElementById('avgSentiment').textContent = (sentiment.average_sentiment_score || 0).toFixed(2);

    // Update from alerts
    const alerts = overview.critical_alerts || [];
    const criticalCount = alerts.filter(a => a.severity === 'CRITICAL').length;
    document.getElementById('criticalAlerts').textContent = criticalCount;

    // Update doctor concerns
    const doctorSummary = overview.doctor_summary;
    document.getElementById('doctorConcerns').textContent = doctorSummary.burnout_risk_doctors || 0;
}

function updateCharts(overview) {
    const sentiment = overview.sentiment_summary;

    // Sentiment Trend Chart
    const sentimentCtx = document.getElementById('sentimentChart').getContext('2d');
    new Chart(sentimentCtx, {
        type: 'line',
        data: {
            labels: ['Day 1', 'Day 2', 'Day 3', 'Day 4', 'Day 5', 'Day 6', 'Day 7'],
            datasets: [{
                label: 'Average Sentiment Score',
                data: [0.2, 0.3, 0.4, 0.35, 0.45, 0.5, sentiment.average_sentiment_score || 0.4],
                borderColor: '#667eea',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    min: -1
                }
            }
        }
    });

    // Distribution Chart
    const distribution = sentiment.distribution || { positive_percentage: 0, negative_percentage: 0, neutral_percentage: 0 };
    const distributionCtx = document.getElementById('distributionChart').getContext('2d');
    new Chart(distributionCtx, {
        type: 'doughnut',
        data: {
            labels: ['Positive', 'Negative', 'Neutral'],
            datasets: [{
                data: [
                    distribution.positive_percentage || 0,
                    distribution.negative_percentage || 0,
                    distribution.neutral_percentage || 0
                ],
                backgroundColor: ['#28a745', '#dc3545', '#17a2b8'],
                borderColor: 'white',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'bottom'
                }
            }
        }
    });
}

async function updateAlerts() {
    try {
        const response = await axios.get(`${API_BASE}/alerts/active`);
        const alerts = response.data.alerts || [];

        const alertsList = document.getElementById('alertsList');
        if (alerts.length === 0) {
            alertsList.innerHTML = '<p class="placeholder">✓ No active alerts</p>';
            return;
        }

        alertsList.innerHTML = alerts.map(alert => `
            <div class="alert-item ${alert.severity.toLowerCase()}">
                <div class="alert-text">
                    <h4>${alert.alert_type.replace(/_/g, ' ')}</h4>
                    <p>${alert.message}</p>
                </div>
                <div class="alert-actions">
                    <span class="severity-${alert.severity.toLowerCase()}">${alert.severity}</span>
                </div>
            </div>
        `).join('');
    } catch (error) {
        console.error('Error loading alerts:', error);
    }
}

async function updateIssueClusters() {
    try {
        const response = await axios.get(`${API_BASE}/analytics/issue-clusters`);
        const clusters = response.data.issue_clusters.clusters || [];

        const issuesList = document.getElementById('issuesList');
        if (clusters.length === 0) {
            issuesList.innerHTML = '<p class="placeholder">No issue clusters identified</p>';
            return;
        }

        issuesList.innerHTML = clusters.slice(0, 5).map(cluster => `
            <div class="issue-cluster">
                <h4>${cluster.primary_issue}</h4>
                <p>Frequency: <strong>${cluster.frequency}</strong> occurrences</p>
                <p>Severity: <span class="issue-severity severity-${cluster.severity.toLowerCase()}">${cluster.severity}</span></p>
                <p><em>${cluster.recommendation}</em></p>
            </div>
        `).join('');
    } catch (error) {
        console.error('Error loading issue clusters:', error);
    }
}

async function updateFacilityMetrics() {
    try {
        const foodRes = await axios.get(`${API_BASE}/facility/food-analytics`);
        const roomRes = await axios.get(`${API_BASE}/facility/room-analytics`);

        const foodScore = foodRes.data.analysis.average_quality_score || 0;
        const roomScore = roomRes.data.analysis.average_cleanliness_score || 0;

        document.getElementById('foodQuality').textContent = foodScore.toFixed(1);
        document.getElementById('foodStatus').textContent = getQualityStatus(foodScore);

        document.getElementById('roomQuality').textContent = roomScore.toFixed(1);
        document.getElementById('roomStatus').textContent = getQualityStatus(roomScore);

        // Placeholder for staff performance
        document.getElementById('staffPerf').textContent = '4.2';
        document.getElementById('staffStatus').textContent = 'VERY GOOD';
    } catch (error) {
        console.error('Error loading facility metrics:', error);
    }
}

function getQualityStatus(score) {
    if (score >= 4.5) return 'EXCELLENT';
    if (score >= 4.0) return 'VERY GOOD';
    if (score >= 3.5) return 'GOOD';
    if (score >= 2.5) return 'FAIR';
    return 'POOR';
}

async function updateEmotions() {
    try {
        const response = await axios.get(`${API_BASE}/analytics/sentiment`);
        const emotions = response.data.emotion_analysis.emotion_distribution || {};

        const emotionsGrid = document.getElementById('emotionsGrid');
        emotionsGrid.innerHTML = Object.entries(emotions).map(([emotion, score]) => `
            <div class="emotion-item">
                <div class="emotion-name">${emotion.charAt(0).toUpperCase() + emotion.slice(1)}</div>
                <div class="emotion-score">${(score * 100).toFixed(0)}%</div>
            </div>
        `).join('');
    } catch (error) {
        console.error('Error loading emotions:', error);
    }
}
