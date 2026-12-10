// Landing Page JavaScript - Doctor Login & Statistics
const API_BASE = 'http://localhost:5000/api';

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('📄 Landing page loaded');
    setupLoginForm();
    loadSystemStatistics();
});

// ==================== DOCTOR LOGIN ====================
function setupLoginForm() {
    const loginForm = document.getElementById('doctorLoginForm');
    if (loginForm) {
        loginForm.addEventListener('submit', handleDoctorLogin);
    }
}

async function handleDoctorLogin(e) {
    e.preventDefault();
    
    const doctorId = document.getElementById('doctorId').value.trim();
    const password = document.getElementById('doctorPassword').value;
    const errorDiv = document.getElementById('loginError');
    
    // Hide error message initially
    errorDiv.classList.add('hidden');
    
    // Simple demo authentication
    if (doctorId === 'demo' && password === 'demo123') {
        // Store session
        sessionStorage.setItem('doctorId', doctorId);
        sessionStorage.setItem('doctorName', 'Dr. Demo');
        sessionStorage.setItem('loggedIn', 'true');
        
        console.log('✅ Doctor login successful');
        
        // Redirect to dashboard
        window.location.href = '/dashboard';
    } else {
        // Show error
        errorDiv.textContent = '❌ Invalid Doctor ID or Password. Try: demo / demo123';
        errorDiv.classList.remove('hidden');
        console.error('❌ Login failed');
    }
}

// ==================== SYSTEM STATISTICS ====================
async function loadSystemStatistics() {
    try {
        // Try to get analytics
        const response = await fetch(`${API_BASE}/analytics/sentiment`);
        
        if (response.ok) {
            const data = await response.json();
            
            // Update stats
            document.getElementById('totalFeedback').textContent = data.total_reviews || 0;
            document.getElementById('avgSentiment').textContent = 
                ((data.average_sentiment || 0) * 100).toFixed(0) + '%';
            document.getElementById('positiveCount').textContent = data.positive_count || 0;
            document.getElementById('negativeCount').textContent = data.negative_count || 0;
            
            console.log('📊 Statistics loaded:', data);
        } else {
            loadDemoStatistics();
        }
    } catch (error) {
        console.warn('⚠️ Could not load live statistics, showing demo data');
        loadDemoStatistics();
    }
}

function loadDemoStatistics() {
    // Show demo/placeholder stats
    document.getElementById('totalFeedback').textContent = '—';
    document.getElementById('avgSentiment').textContent = '—';
    document.getElementById('positiveCount').textContent = '—';
    document.getElementById('negativeCount').textContent = '—';
}
