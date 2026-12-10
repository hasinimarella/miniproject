// Admin Panel JavaScript
const API_BASE = '/api';

document.addEventListener('DOMContentLoaded', function() {
    initializeAdmin();
    setInterval(updateTime, 1000);
    setupLogoutListener();
});

function initializeAdmin() {
    // Setup navigation
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', function(e) {
            e.preventDefault();
            switchSection(this.dataset.section);
        });
    });

    // Load initial dashboard
    switchSection('dashboard');
}

// admin service-status checks removed per user request

function setupLogoutListener() {
    const logoutBtn = document.querySelector('.btn-logout');
    if (logoutBtn) {
        logoutBtn.addEventListener('click', handleLogout);
    }

    // Floating action button for quick add
    const fab = document.getElementById('fabAdd');
    if (fab) {
        fab.addEventListener('click', function() { showAddDoctorForm(); });
    }

    // Menu button (toggling bottom nav for small screens)
    const menuBtn = document.querySelector('.menu-btn');
    if (menuBtn) {
        menuBtn.addEventListener('click', function() {
            const bn = document.querySelector('.bottom-nav');
            if (bn) bn.classList.toggle('open');
        });
    }

    // Reprocess pending feedback button (admin)
    const reprocessBtn = document.getElementById('btnReprocess');
    if (reprocessBtn) {
        reprocessBtn.addEventListener('click', async function() {
            await reprocessPending();
        });
    }
}

async function reprocessPending() {
    const btn = document.getElementById('btnReprocess');
    if (btn) {
        btn.disabled = true;
        btn.innerText = 'Reprocessing...';
    }

    try {
        const res = await axios.post(`${API_BASE}/admin/reprocess-pending`);
        const updated = res.data.updated_count ?? res.data.updated ?? 0;
        alert(`Reprocess triggered. Updated ${updated} entries.`);
        // refresh recent reviews and UI widgets
        if (typeof loadRecentReviews === 'function') loadRecentReviews();
        if (typeof renderRecentReviewCards === 'function') renderRecentReviewCards();
        try { await createTrendChart(); } catch (e) { console.warn('Trend chart refresh failed', e); }
        try { await createIssueChart(); } catch (e) { console.warn('Issue chart refresh failed', e); }
    } catch (err) {
        console.error('Error triggering reprocess:', err);
        alert('Failed to trigger reprocess. Check console for details.');
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerText = 'Reprocess';
        }
    }
}

async function handleLogout() {
    if (!confirm('Are you sure you want to logout?')) {
        return;
    }

    try {
        const response = await axios.post(`${API_BASE}/logout`);
        
        if (response.data.status === 'success') {
            // Clear any stored session data
            sessionStorage.clear();
            localStorage.clear();
            
            // Show success message
            alert('Logged out successfully');
            
            // Redirect to main dashboard
            window.location.href = '/';
        }
    } catch (error) {
        console.error('Error during logout:', error);
        alert('Error during logout. Redirecting...');
        // Force redirect even if API fails
        window.location.href = '/';
    }
}

function updateTime() {
    const now = new Date();
    document.getElementById('adminTime').textContent = now.toLocaleTimeString();
}

function switchSection(section) {
    // Hide all sections
    document.querySelectorAll('.admin-section').forEach(s => s.classList.remove('active'));

    // Show selected section
    const selectedSection = document.getElementById(`${section}-section`);
    if (selectedSection) {
        selectedSection.classList.add('active');
    }

    // Update nav active state
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.remove('active');
        if (item.dataset.section === section) {
            item.classList.add('active');
        }
    });

    // Load section data
    switch (section) {
        case 'dashboard':
            loadDashboardData();
            break;
        case 'doctors':
            loadDoctorsData();
            break;
        case 'complaints':
            loadComplaintsData();
            break;
        case 'facility':
            loadFacilityData();
            break;
        case 'alerts':
            loadAlertsData();
            break;
        case 'qr':
            initializeQRGenerator();
            break;
        case 'reports':
            initializeReports();
            break;
    }
}

async function loadDashboardData() {
    try {
        const response = await axios.get(`${API_BASE}/dashboard/overview`);
        const overview = response.data.dashboard;

        // Update dashboard cards
        document.getElementById('dashReviews').textContent = overview.sentiment_summary?.total_reviews_week || 0;
        document.getElementById('dashAlerts').textContent = overview.critical_alerts?.length || 0;
        document.getElementById('dashComplaints').textContent = overview.doctor_summary?.total_complaints || 0;
        document.getElementById('dashBurnout').textContent = overview.doctor_summary?.burnout_risk_doctors || 0;

        // Create trend chart
        await createTrendChart();

        // Create issue cluster chart
        await createIssueChart();

        // Render compact recent review cards (mobile)
        if (typeof renderRecentReviewCards === 'function') renderRecentReviewCards();

        // Load recent reviews table
        loadRecentReviews();
    } catch (error) {
        console.error('Error loading dashboard:', error);
    }
}

async function loadRecentReviews() {
    const tbody = document.getElementById('recentReviewsBody');
    if (!tbody) return;

    try {
        tbody.innerHTML = '<tr><td colspan="8">Loading recent feedback...</td></tr>';

        const res = await axios.get(`${API_BASE}/admin/reviews/recent?limit=20`);
        const reviews = res.data.reviews || [];

        if (reviews.length === 0) {
            tbody.innerHTML = '<tr><td colspan="8">No feedback received yet</td></tr>';
            return;
        }

        tbody.innerHTML = reviews.map(r => {
            const sentimentClass = (r.sentiment_label || '').toLowerCase();
            const inputLabel = (r.input_method || 'text').toLowerCase() === 'voice' ? '🎤 Voice' : '✍️ Text';
            const ts = r.timestamp ? new Date(r.timestamp).toLocaleString() : '-';

            return `
                <tr>
                    <td>${ts}</td>
                    <td>${r.patient_name || 'Anonymous'}</td>
                    <td>${r.category || '-'}</td>
                    <td><span class="badge badge-${sentimentClass}">${r.sentiment_label || '-'}</span></td>
                    <td>${(r.sentiment_score ?? 0).toFixed(2)}</td>
                    <td>${r.rating != null ? r.rating : '-'}</td>
                    <td>${inputLabel}</td>
                    <td>${(r.language || 'en').toUpperCase()}</td>
                </tr>
            `;
        }).join('');
    } catch (error) {
        console.error('Error loading recent reviews:', error);
        tbody.innerHTML = '<tr><td colspan="8">Failed to load recent feedback</td></tr>';
    }
}

// Render compact recent review cards for mobile/compact admin view
async function renderRecentReviewCards(limit = 10) {
    const container = document.getElementById('recentReviewCards');
    if (!container) return;

    container.innerHTML = '<div class="placeholder">Loading feedback...</div>';

    try {
        const res = await axios.get(`${API_BASE}/admin/reviews/recent?limit=${limit}`);
        const reviews = res.data.reviews || [];

        if (reviews.length === 0) {
            container.innerHTML = '<div class="placeholder">No feedback yet</div>';
            return;
        }

        container.innerHTML = reviews.map(r => {
            const ts = r.timestamp ? new Date(r.timestamp).toLocaleString() : '-';
            const sentiment = (r.sentiment_label || 'UNKNOWN').toUpperCase();
            const excerpt = (r.review_text || '').slice(0, 140);
            return `
                <div class="review-card">
                    <div class="rc-header">
                        <div class="rc-title">${r.patient_name || 'Anonymous'}</div>
                        <div class="rc-sentiment ${sentiment.toLowerCase()}">${sentiment}</div>
                    </div>
                    <div class="rc-body">${excerpt}${(r.review_text || '').length > 140 ? '…' : ''}</div>
                    <div class="rc-footer"><small>${ts} · ${r.category || 'general'}</small></div>
                </div>
            `;
        }).join('');
    } catch (err) {
        console.error('Failed to load recent review cards:', err);
        container.innerHTML = '<div class="placeholder">Failed to load cards</div>';
    }
}

async function createTrendChart() {
    const ctx = document.getElementById('sentimentTrendChart');
    if (!ctx) return;

    let labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
    let dataPoints = [0.3, 0.4, 0.45, 0.35, 0.5, 0.55, 0.45];

    try {
        const res = await axios.get(`${API_BASE}/analytics/sentiment`);
        if (res.data && Array.isArray(res.data.trend)) {
            labels = res.data.trend.map(d => d.label || '-');
            dataPoints = res.data.trend.map(d => (typeof d.score === 'number' ? d.score : 0));
        }
    } catch (err) {
        console.warn('Failed to load sentiment trend analytics, using fallback sample.', err);
    }

    new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: 'Sentiment Score',
                data: dataPoints,
                borderColor: '#667eea',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true
        }
    });
}

async function createIssueChart() {
    const ctx = document.getElementById('issueClusterChart');
    if (!ctx) return;

    let labels = ['Staff', 'Cleanliness', 'Food', 'Wait Time', 'Equipment'];
    let values = [12, 8, 6, 9, 4];

    try {
        const res = await axios.get(`${API_BASE}/analytics/issue-clusters`);
        if (res.data && Array.isArray(res.data.clusters)) {
            labels = res.data.clusters.map(c => c.label || '');
            values = res.data.clusters.map(c => (typeof c.count === 'number' ? c.count : 0));
        }
    } catch (err) {
        console.warn('Failed to load issue cluster analytics, using fallback sample.', err);
    }

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels,
            datasets: [{
                label: 'Issue Frequency',
                data: values,
                backgroundColor: ['#dc3545', '#ffc107', '#17a2b8', '#28a745', '#6f42c1']
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true
        }
    });
}

async function loadDoctorsData() {
    try {
        const response = await axios.get(`${API_BASE}/dashboard/overview`);
        // Mock doctor list - in production this would come from a doctors endpoint
        const doctorsList = document.getElementById('doctorsList');

        const doctors = [
            { id: 'DOC001', name: 'Dr. John Smith', rating: 4.5, burnout: 'LOW', complaints: 2 },
            { id: 'DOC002', name: 'Dr. Sarah Johnson', rating: 4.2, burnout: 'MODERATE', complaints: 3 },
            { id: 'DOC003', name: 'Dr. Michael Brown', rating: 3.8, burnout: 'HIGH', complaints: 5 }
        ];

        doctorsList.innerHTML = doctors.map(doc => `
            <tr>
                <td>${doc.id}</td>
                <td>${doc.name}</td>
                <td><strong>${doc.rating}/5.0</strong></td>
                <td><span class="badge badge-${doc.burnout.toLowerCase()}">${doc.burnout}</span></td>
                <td>${doc.complaints}</td>
                <td>
                    <button class="btn btn-primary" onclick="viewDoctorDetails('${doc.id}')">View</button>
                    <button class="btn btn-secondary" onclick="editDoctor('${doc.id}')">Edit</button>
                </td>
            </tr>
        `).join('');
    } catch (error) {
        console.error('Error loading doctors:', error);
    }
}

async function loadComplaintsData() {
    try {
        const response = await axios.get(`${API_BASE}/dashboard/overview`);

        const complaintsList = document.getElementById('complaintsList');
        const complaints = [
            { id: 'CMPL001', doctor: 'Dr. John Smith', type: 'Unprofessional Behavior', status: 'OPEN', severity: 'HIGH' },
            { id: 'CMPL002', doctor: 'Dr. Sarah Johnson', type: 'Long Wait Time', status: 'IN_REVIEW', severity: 'MEDIUM' },
            { id: 'CMPL003', doctor: 'Dr. Michael Brown', type: 'Lack of Communication', status: 'OPEN', severity: 'CRITICAL' }
        ];

        complaintsList.innerHTML = complaints.map(complaint => `
            <div class="complaint-item ${complaint.severity.toLowerCase()}">
                <div class="complaint-header">
                    <h4>${complaint.doctor} - ${complaint.type}</h4>
                    <span class="complaint-status status-${complaint.status.toLowerCase()}">${complaint.status}</span>
                </div>
                <p>Complaint ID: ${complaint.id}</p>
                <p>Severity: <strong>${complaint.severity}</strong></p>
                <div style="margin-top: 10px;">
                    <button class="btn btn-secondary" onclick="updateComplaintStatus('${complaint.id}')">Update Status</button>
                    <button class="btn btn-primary" onclick="viewComplaintDetails('${complaint.id}')">Details</button>
                </div>
            </div>
        `).join('');
    } catch (error) {
        console.error('Error loading complaints:', error);
    }
}

async function loadFacilityData() {
    try {
        const foodRes = await axios.get(`${API_BASE}/facility/food-analytics`);
        const roomRes = await axios.get(`${API_BASE}/facility/room-analytics`);

        const foodScore = foodRes.data.analysis.average_quality_score || 0;
        const roomScore = roomRes.data.analysis.average_cleanliness_score || 0;

        // Update bars
        const foodBar = document.getElementById('foodQualityBar');
        const roomBar = document.getElementById('roomQualityBar');

        foodBar.style.width = (foodScore / 5 * 100) + '%';
        roomBar.style.width = (roomScore / 5 * 100) + '%';

        document.getElementById('foodQualityText').textContent = foodScore.toFixed(1) + ' / 5';
        document.getElementById('roomQualityText').textContent = roomScore.toFixed(1) + ' / 5';

        // Display problem areas
        const problemAreas = roomRes.data.analysis.problem_rooms || [];
        const problemList = document.getElementById('problemAreasList');

        if (problemAreas.length === 0) {
            problemList.innerHTML = '<p class="placeholder">All rooms are in good condition</p>';
        } else {
            problemList.innerHTML = problemAreas.map(room => `
                <div class="problem-item ${room.score < 2 ? 'critical' : ''}">
                    <h4>Room ${room.room_id}</h4>
                    <p>Cleanliness Score: <strong>${room.score.toFixed(1)}/5</strong></p>
                    <button class="btn btn-secondary" onclick="assignMaintenance('${room.room_id}')">Assign Maintenance</button>
                </div>
            `).join('');
        }
    } catch (error) {
        console.error('Error loading facility data:', error);
    }
}

async function loadAlertsData() {
    try {
        const response = await axios.get(`${API_BASE}/alerts/active`);
        const alerts = response.data.alerts || [];

        const alertsList = document.getElementById('alertsList');

        if (alerts.length === 0) {
            alertsList.innerHTML = '<p class="placeholder">No active alerts</p>';
        } else {
            alertsList.innerHTML = alerts.map(alert => `
                <div class="alert-card ${alert.severity.toLowerCase()}">
                    <h4>${alert.alert_type.replace(/_/g, ' ')}</h4>
                    <p>${alert.message}</p>
                    <p>Created: ${new Date(alert.created_at).toLocaleString()}</p>
                    <div style="margin-top: 10px;">
                        <button class="btn btn-primary" onclick="acknowledgeAlert('${alert.alert_id}')">Acknowledge</button>
                        <button class="btn btn-secondary" onclick="dismissAlert('${alert.alert_id}')">Dismiss</button>
                    </div>
                </div>
            `).join('');
        }
    } catch (error) {
        console.error('Error loading alerts:', error);
    }
}

function initializeQRGenerator() {
    updateQRMetadata();
}

function updateQRMetadata() {
    const qrType = document.getElementById('qrType').value;
    const metadataDiv = document.getElementById('qrMetadata');

    let html = '';
    if (qrType === 'doctor') {
        html = `
            <input type="text" placeholder="Doctor ID" id="doctorIdInput" style="width: 100%; margin-bottom: 10px; padding: 10px; border: 1px solid #ddd; border-radius: 5px;">
            <input type="text" placeholder="Doctor Name" id="doctorNameInput" style="width: 100%; margin-bottom: 10px; padding: 10px; border: 1px solid #ddd; border-radius: 5px;">
        `;
    } else if (qrType === 'room') {
        html = `
            <input type="text" placeholder="Room ID" id="roomIdInput" style="width: 100%; margin-bottom: 10px; padding: 10px; border: 1px solid #ddd; border-radius: 5px;">
        `;
    }
    metadataDiv.innerHTML = html;
}

async function generateQR() {
    try {
        const qrType = document.getElementById('qrType').value;
        const payload = { type: qrType };

        if (qrType === 'doctor') {
            payload.metadata = {
                doctor_id: document.getElementById('doctorIdInput')?.value || '',
                doctor_name: document.getElementById('doctorNameInput')?.value || ''
            };
        } else if (qrType === 'room') {
            payload.metadata = {
                room_id: document.getElementById('roomIdInput')?.value || ''
            };
        }

        const response = await axios.post(`${API_BASE}/qr/generate`, payload);
        const result = document.getElementById('qrResult');
        result.innerHTML = `
            <div>
                <img src="${response.data.qr_code}" alt="QR Code">
                <p>Feedback URL: ${response.data.feedback_url}</p>
            </div>
        `;
    } catch (error) {
        console.error('Error generating QR code:', error);
        document.getElementById('qrResult').innerHTML = '<p>Error generating QR code</p>';
    }
}

function initializeReports() {
    document.getElementById('reportContent').innerHTML = '<p>Select report parameters and click Generate Report</p>';
}

async function generateReport() {
    const reportType = document.getElementById('reportType').value;
    const period = document.getElementById('reportPeriod').value;

    try {
        let endpoint = '';
        switch (reportType) {
            case 'sentiment':
                endpoint = `/api/analytics/sentiment?days=${period}`;
                break;
            case 'facility':
                endpoint = `/api/facility/food-analytics?days=${period}`;
                break;
            case 'burnout':
                endpoint = `/api/alerts/statistics?hours=${period * 24}`;
                break;
        }

        const response = await axios.get(endpoint);
        document.getElementById('reportContent').innerHTML = `<pre>${JSON.stringify(response.data, null, 2)}</pre>`;
    } catch (error) {
        console.error('Error generating report:', error);
    }
}

// Helper functions
function viewDoctorDetails(docId) {
    alert(`Viewing details for ${docId}`);
}

function editDoctor(docId) {
    alert(`Editing doctor ${docId}`);
}

function updateComplaintStatus(complaintId) {
    alert(`Updating status for ${complaintId}`);
}

function viewComplaintDetails(complaintId) {
    alert(`Viewing details for ${complaintId}`);
}

function assignMaintenance(roomId) {
    alert(`Assigning maintenance for ${roomId}`);
}

function acknowledgeAlert(alertId) {
    console.log(`Acknowledged alert ${alertId}`);
    refreshAlerts();
}

function dismissAlert(alertId) {
    console.log(`Dismissed alert ${alertId}`);
    refreshAlerts();
}

function refreshAlerts() {
    loadAlertsData();
}

function showAddDoctorForm() {
    alert('Add Doctor Form - To be implemented');
}
