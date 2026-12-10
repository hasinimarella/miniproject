// Doctor Dashboard JavaScript
const API_BASE = 'http://localhost:5000/api';

let sentimentChart = null;
let distributionChart = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('📊 Dashboard loaded');
    checkAuthentication();
    loadDashboardData();
    setInterval(loadDashboardData, 30000); // Refresh every 30 seconds
});

// ==================== AUTHENTICATION ====================
function checkAuthentication() {
    const doctorId = sessionStorage.getItem('doctorId');
    const doctorName = sessionStorage.getItem('doctorName');
    
    if (!doctorId) {
        window.location.href = '/';
        return;
    }
    
    // Display doctor name
    const nameDisplay = document.getElementById('doctorNameDisplay');
    if (nameDisplay) {
        nameDisplay.textContent = doctorName || 'Doctor';
    }
}

function logout() {
    sessionStorage.clear();
    window.location.href = '/';
}

// ==================== LOAD DASHBOARD DATA ====================
async function loadDashboardData() {
    try {
        // Get analytics
        const response = await fetch(`${API_BASE}/analytics/sentiment`);
        
        if (response.ok) {
            const data = await response.json();
            updateDashboard(data);
        } else {
            loadDemoData();
        }
    } catch (error) {
        console.error('❌ Error loading dashboard:', error);
        loadDemoData();
    }
}

function updateDashboard(data) {
    console.log('📊 Updating dashboard with data:', data);
    
    // Update stats
    document.getElementById('totalFeedback').textContent = data.total_reviews || 0;
    document.getElementById('positiveCount').textContent = data.positive_count || 0;
    document.getElementById('negativeCount').textContent = data.negative_count || 0;
    document.getElementById('neutralCount').textContent = data.neutral_count || 0;
    
    // Update timestamp
    const now = new Date();
    document.getElementById('lastUpdate').textContent = now.toLocaleTimeString();
    
    // Update charts
    updateSentimentTrendChart(data.daily_scores || []);
    updateDistributionChart(data.positive_count || 0, data.negative_count || 0, data.neutral_count || 0);
    
    // Update emotions
    updateEmotionsList(data.top_emotions || {});
    
    // Update keywords
    updateKeywordsList(data.top_keywords || []);
    
    // Update categories
    updateCategories(data.categories || {});
    
    // Update facility scores
    updateFacilityScores(data.facility_scores || {});
    
    // Update alerts
    updateAlerts(data.alerts || []);
    
    // Update recent feedback
    updateRecentFeedback(data.recent_feedback || []);
}

function loadDemoData() {
    console.log('📋 Loading demo data');
    
    document.getElementById('totalFeedback').textContent = '0';
    document.getElementById('positiveCount').textContent = '0';
    document.getElementById('negativeCount').textContent = '0';
    document.getElementById('neutralCount').textContent = '0';
    
    // Demo charts
    updateSentimentTrendChart([0.6, 0.65, 0.7, 0.68, 0.72, 0.75, 0.73]);
    updateDistributionChart(40, 20, 40);
    
    // Demo emotions
    updateEmotionsList({
        'happy': 25,
        'satisfied': 20,
        'grateful': 15,
        'anxious': 10,
        'frustrated': 5
    });
    
    // Demo keywords
    updateKeywordsList(['excellent', 'professional', 'care', 'friendly', 'timely']);
    
    // Demo categories
    updateCategories({
        'Doctor Service': 5,
        'Room Quality': 3,
        'Food Quality': 2,
        'General': 10
    });
    
    // Demo facility scores
    updateFacilityScores({
        'food_quality': 3.8,
        'room_cleanliness': 4.2,
        'staff_performance': 4.5
    });
}

// ==================== UPDATE EMOTIONS ====================
function updateEmotionsList(emotions) {
    const container = document.getElementById('emotionsList');
    
    if (!emotions || Object.keys(emotions).length === 0) {
        container.innerHTML = '<p class="placeholder">No emotion data available</p>';
        return;
    }
    
    let html = '';
    const sorted = Object.entries(emotions)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5);
    
    for (const [emotion, count] of sorted) {
        const percentage = count; // Assuming count is already a percentage
        html += `
            <div class="list-item">
                <span class="list-item-name">${emotion}</span>
                <span class="list-item-value">${percentage}%</span>
            </div>
        `;
    }
    
    container.innerHTML = html;
}

// ==================== UPDATE KEYWORDS ====================
function updateKeywordsList(keywords) {
    const container = document.getElementById('keywordsList');
    
    if (!keywords || keywords.length === 0) {
        container.innerHTML = '<p class="placeholder">No keyword data available</p>';
        return;
    }
    
    let html = '';
    keywords.slice(0, 5).forEach((keyword, index) => {
        html += `
            <div class="list-item">
                <span class="list-item-name">${keyword}</span>
                <span class="list-item-value">#${index + 1}</span>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// ==================== UPDATE CATEGORIES ====================
function updateCategories(categories) {
    const container = document.getElementById('categoriesGrid');
    
    if (!categories || Object.keys(categories).length === 0) {
        container.innerHTML = '<p class="placeholder">No category data available</p>';
        return;
    }
    
    const icons = {
        'doctor_service': '👨‍⚕️',
        'food_quality': '🍽️',
        'room_quality': '🏥',
        'general': '📋',
        'complaint': '⚠️'
    };
    
    let html = '';
    for (const [category, count] of Object.entries(categories)) {
        const icon = icons[category] || '📊';
        const displayName = category.replace(/_/g, ' ').toUpperCase();
        html += `
            <div class="category-item">
                <span class="category-icon">${icon}</span>
                <div class="category-name">${displayName}</div>
                <div class="category-count">${count}</div>
            </div>
        `;
    }
    
    container.innerHTML = html;
}

// ==================== UPDATE FACILITY SCORES ====================
function updateFacilityScores(scores) {
    const facilities = [
        { id: 'foodBar', scoreId: 'foodScore', key: 'food_quality', label: 'Food' },
        { id: 'roomBar', scoreId: 'roomScore', key: 'room_cleanliness', label: 'Room' },
        { id: 'staffBar', scoreId: 'staffScore', key: 'staff_performance', label: 'Staff' }
    ];
    
    facilities.forEach(facility => {
        const score = scores[facility.key] || 0;
        const percentage = (score / 5) * 100;
        
        document.getElementById(facility.id).style.width = percentage + '%';
        document.getElementById(facility.scoreId).textContent = score.toFixed(1) + '/5.0';
    });
}

// ==================== UPDATE ALERTS ====================
function updateAlerts(alerts) {
    const container = document.getElementById('alertsList');
    
    if (!alerts || alerts.length === 0) {
        container.innerHTML = '<p class="placeholder">✅ No critical issues detected</p>';
        return;
    }
    
    let html = '';
    alerts.forEach(alert => {
        html += `
            <div class="alert-item">
                <div class="alert-title">⚠️ ${alert.title || 'Alert'}</div>
                <div class="alert-message">${alert.message || alert.description || ''}</div>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// ==================== UPDATE RECENT FEEDBACK ====================
function updateRecentFeedback(feedback) {
    const container = document.getElementById('recentFeedback');
    
    if (!feedback || feedback.length === 0) {
        container.innerHTML = '<p class="placeholder">No feedback available yet</p>';
        return;
    }
    
    let html = '';
    feedback.slice(0, 5).forEach(item => {
        const sentimentClass = 'sentiment-' + (item.sentiment_label || 'neutral').toLowerCase();
        const text = item.review_text || item.feedback || '';
        const category = item.category || 'general';
        
        html += `
            <div class="feedback-item">
                <div class="feedback-header">
                    <span class="feedback-sentiment ${sentimentClass}">
                        ${item.sentiment_label || 'Neutral'}
                    </span>
                </div>
                <div class="feedback-text">"${text.substring(0, 100)}${text.length > 100 ? '...' : ''}"</div>
                <div class="feedback-category">📋 ${category}</div>
            </div>
        `;
    });
    
    container.innerHTML = html;
}

// ==================== SENTIMENT TREND CHART ====================
function updateSentimentTrendChart(scores) {
    const ctx = document.getElementById('sentimentTrendChart').getContext('2d');
    
    if (sentimentChart) {
        sentimentChart.destroy();
    }
    
    const labels = ['Day 1', 'Day 2', 'Day 3', 'Day 4', 'Day 5', 'Day 6', 'Day 7'];
    const data = scores.length > 0 ? scores : [0.6, 0.65, 0.7, 0.68, 0.72, 0.75, 0.73];
    
    sentimentChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Sentiment Score',
                data: data,
                borderColor: '#667eea',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                tension: 0.4,
                fill: true,
                pointRadius: 5,
                pointBackgroundColor: '#667eea',
                pointBorderColor: '#fff',
                pointBorderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    ticks: {
                        callback: function(value) {
                            return (value * 100) + '%';
                        }
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}

// ==================== SENTIMENT DISTRIBUTION CHART ====================
function updateDistributionChart(positive, negative, neutral) {
    const ctx = document.getElementById('sentimentDistributionChart').getContext('2d');
    
    if (distributionChart) {
        distributionChart.destroy();
    }
    
    distributionChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Positive', 'Negative', 'Neutral'],
            datasets: [{
                data: [positive, negative, neutral],
                backgroundColor: [
                    '#4caf50',
                    '#f44336',
                    '#ffc107'
                ],
                borderColor: ['#fff'],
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
