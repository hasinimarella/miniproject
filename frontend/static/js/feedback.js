// Feedback Form JavaScript with Voice Input Support
const API_BASE = 'http://localhost:5000/api';
let currentMode = 'text'; // 'text' or 'voice'
let recognition = null;
let isListening = false;
let currentLanguage = 'en';

// Speech Recognition Setup
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const languageMap = {
    'en': 'en-US',
    'hi': 'hi-IN',
    'ta': 'ta-IN',
    'te': 'te-IN',
    'gu': 'gu-IN',
    'bn': 'bn-IN',
    'mr': 'mr-IN',
    'kn': 'kn-IN',
    'ml': 'ml-IN',
    'ur': 'ur-PK'
};

document.addEventListener('DOMContentLoaded', function() {
    initializeVoiceRecognition();
    setupFormListeners();
    updateLanguage();
});

function initializeVoiceRecognition() {
    if (SpeechRecognition) {
        recognition = new SpeechRecognition();
        recognition.continuous = true; // Allow longer speeches for detailed reviews
        recognition.interimResults = true;
        recognition.maxAlternatives = 1;
        recognition.lang = languageMap[currentLanguage];

        recognition.onstart = function() {
            isListening = true;
            console.log('🎤 Speech recognition started');
            document.getElementById('voiceStatus').classList.remove('hidden');
            document.getElementById('voiceBtn').classList.add('hidden');
            document.getElementById('stopVoiceBtn').classList.remove('hidden');
            document.querySelector('.mic-animation').style.animation = 'pulse 1.5s infinite';
        };

        recognition.onresult = function(event) {
            let transcript = '';
            let isFinal = false;
            
            // Process all results (interim and final)
            for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcriptPart = event.results[i][0].transcript;
                transcript += transcriptPart;
                
                // Check if this result is final
                if (event.results[i].isFinal) {
                    isFinal = true;
                }
            }
            
            // Add space after interim results for better readability
            if (!isFinal && transcript) {
                transcript += ' ';
            }
            
            // Display transcript
            const existingText = document.getElementById('transcriptText').textContent;
            if (!isFinal && existingText && !existingText.endsWith(' ')) {
                document.getElementById('transcriptText').textContent = existingText + ' ' + transcript;
            } else if (isFinal) {
                document.getElementById('transcriptText').textContent = existingText + transcript;
            }
            
            console.log('📝 Transcript updated:', transcript, '(Final:', isFinal + ')');
        };

        recognition.onend = function() {
            isListening = false;
            console.log('✅ Speech recognition ended');
            document.getElementById('voiceStatus').classList.add('hidden');
            document.getElementById('voiceBtn').classList.remove('hidden');
            document.getElementById('stopVoiceBtn').classList.add('hidden');
            
            const transcriptText = document.getElementById('transcriptText').textContent;
            if (transcriptText && transcriptText.trim().length > 0) {
                document.getElementById('voiceTranscript').classList.remove('hidden');
            }
        };

        recognition.onerror = function(event) {
            console.error('❌ Speech recognition error:', event.error);
            let errorMessage = '';
            
            switch(event.error) {
                case 'network':
                    errorMessage = 'Network error. Please check your internet connection.';
                    break;
                case 'no-speech':
                    errorMessage = 'No speech detected. Please try again.';
                    break;
                case 'audio-capture':
                    errorMessage = 'No microphone found. Please check your device.';
                    break;
                case 'not-allowed':
                    errorMessage = 'Microphone access denied. Please allow microphone access.';
                    break;
                default:
                    errorMessage = 'Error: ' + event.error;
            }
            
            showErrorNotification(errorMessage);
            document.getElementById('voiceStatus').classList.add('hidden');
            document.getElementById('voiceBtn').classList.remove('hidden');
            document.getElementById('stopVoiceBtn').classList.add('hidden');
        };
    } else {
        const browserWarning = 'Speech recognition not supported in this browser. Please use Chrome, Edge, or Safari.';
        console.warn(browserWarning);
        showErrorNotification(browserWarning);
    }
}

function setupFormListeners() {
    // Character counter
    const feedbackTextarea = document.getElementById('feedback');
    if (feedbackTextarea) {
        feedbackTextarea.addEventListener('input', function() {
            document.getElementById('charCount').textContent = this.value.length;
        });
    }

    // Form submission
    const feedbackForm = document.getElementById('feedbackForm');
    if (feedbackForm) {
        feedbackForm.addEventListener('submit', submitFeedback);
    }
}

function switchMode(mode) {
    currentMode = mode;
    const textMode = document.getElementById('textMode');
    const voiceMode = document.getElementById('voiceMode');
    const textBtn = document.getElementById('textModeBtn');
    const voiceBtn = document.getElementById('voiceModeBtn');

    if (mode === 'text') {
        textMode.classList.add('active');
        voiceMode.classList.add('hidden');
        textBtn.classList.add('active');
        voiceBtn.classList.remove('active');
        if (isListening) stopVoiceInput();
    } else {
        textMode.classList.remove('active');
        voiceMode.classList.remove('hidden');
        textBtn.classList.remove('active');
        voiceBtn.classList.add('active');
    }
}

function updateLanguage() {
    currentLanguage = document.getElementById('language').value;
    if (recognition) {
        recognition.lang = languageMap[currentLanguage];
    }
}

function startVoiceInput() {
    if (recognition) {
        if (isListening) {
            console.warn('Voice input already in progress');
            return;
        }
        
        // Clear previous transcript
        document.getElementById('transcriptText').textContent = '';
        document.getElementById('voiceTranscript').classList.add('hidden');
        document.getElementById('voiceBtn').disabled = true;
        
        try {
            recognition.start();
            console.log('🎤 Starting voice input for language:', currentLanguage);
        } catch(error) {
            console.error('Error starting speech recognition:', error);
            showErrorNotification('Could not start voice recognition. Please try again.');
            document.getElementById('voiceBtn').disabled = false;
        }
    } else {
        showErrorNotification('Voice recognition not available in your browser.');
    }
}

function stopVoiceInput() {
    if (recognition && isListening) {
        try {
            recognition.stop();
            console.log('⏹️ Stopping voice input');
            document.getElementById('voiceBtn').disabled = false;
        } catch(error) {
            console.error('Error stopping speech recognition:', error);
        }
    }
}

function clearTranscript() {
    document.getElementById('transcriptText').textContent = '';
    document.getElementById('voiceTranscript').classList.add('hidden');
    document.getElementById('voiceBtn').classList.remove('hidden');
    document.getElementById('voiceBtn').disabled = false;
    document.getElementById('voiceStatus').classList.add('hidden');
    console.log('🗑️ Transcript cleared');
}

function useTranscript() {
    const transcript = document.getElementById('transcriptText').textContent?.trim();
    
    if (!transcript || transcript.length === 0) {
        showErrorNotification('No transcript available. Please speak again.');
        return;
    }
    
    if (transcript.length > 5000) {
        showErrorNotification('Transcript is too long (max 5000 characters). Please provide a shorter review.');
        return;
    }
    
    // Set the feedback textarea with the transcript
    document.getElementById('feedback').value = transcript;
    document.getElementById('charCount').textContent = transcript.length;
    
    // Switch to text mode to show the transcript in context
    switchMode('text');
    
    console.log('✅ Transcript used for feedback:', transcript.substring(0, 50) + '...');
}

async function loadForm() {
    try {
        const formType = currentFeedbackType;
        const response = await axios.get(`${API_BASE}/forms/${formType}`);
        const form = response.data.form;

        const formContent = document.getElementById('formContent');
        formContent.innerHTML = renderForm(form);

        // Add event listeners to rating stars
        setupRatingListeners();

        // Setup radio and checkbox listeners
        setupOptionListeners();

        // Show form
        document.getElementById('feedbackForm').classList.add('active');
    } catch (error) {
        console.error('Error loading form:', error);
        document.getElementById('formContent').innerHTML = '<p>Error loading form. Please refresh.</p>';
    }
}

function renderForm(form) {
    let html = '';

    form.sections.forEach(section => {
        html += `<div class="form-section"><h3>${section.section}</h3>`;

        section.fields.forEach(field => {
            html += renderField(field);
        });

        html += '</div>';
    });

    return html;
}

function renderField(field) {
    let html = '<div class="form-group">';
    html += `<label for="${field.name}">${field.label}</label>`;

    switch (field.type) {
        case 'text':
        case 'email':
        case 'tel':
        case 'date':
            html += `<input type="${field.type}" id="${field.name}" name="${field.name}" 
                    ${field.readonly ? 'readonly' : ''} 
                    ${field.placeholder ? `placeholder="${field.placeholder}"` : ''}
                    ${field.max_length ? `maxlength="${field.max_length}"` : ''} required>`;
            break;

        case 'textarea':
            html += `<textarea id="${field.name}" name="${field.name}" 
                    ${field.max_length ? `maxlength="${field.max_length}"` : ''}
                    ${field.placeholder ? `placeholder="${field.placeholder}"` : ''}
                    required></textarea>`;
            break;

        case 'select':
            html += `<select id="${field.name}" name="${field.name}" required>
                    <option value="">-- Select --</option>`;
            field.options.forEach(option => {
                html += `<option value="${option}">${option}</option>`;
            });
            html += '</select>';
            break;

        case 'radio':
            html += '<div class="radio-group">';
            field.options.forEach(option => {
                const id = `${field.name}_${option.replace(/\s/g, '_')}`;
                html += `<label class="radio-option">
                        <input type="radio" id="${id}" name="${field.name}" value="${option}">
                        <label for="${id}">${option}</label>
                    </label>`;
            });
            html += '</div>';
            break;

        case 'checkbox':
            html += '<div class="checkbox-group">';
            field.options.forEach(option => {
                const id = `${field.name}_${option.replace(/\s/g, '_')}`;
                html += `<div class="checkbox-item">
                        <input type="checkbox" id="${id}" name="${field.name}" value="${option}">
                        <label for="${id}">${option}</label>
                    </div>`;
            });
            html += '</div>';
            break;

        case 'rating':
            html += '<div class="rating-widget">';
            for (let i = field.min; i <= field.max; i++) {
                html += `<div class="rating-star" data-field="${field.name}" data-value="${i}">${i}</div>`;
            }
            html += `<input type="hidden" id="${field.name}" name="${field.name}" value="0">`;
            html += '</div>';
            break;
    }

    html += '</div>';
    return html;
}

function setupRatingListeners() {
    const stars = document.querySelectorAll('.rating-star');
    stars.forEach(star => {
        star.addEventListener('click', function() {
            const fieldName = this.dataset.field;
            const value = this.dataset.value;

            // Update hidden input
            document.getElementById(fieldName).value = value;

            // Update visual state
            const fieldStars = document.querySelectorAll(`.rating-star[data-field="${fieldName}"]`);
            fieldStars.forEach(s => {
                if (parseInt(s.dataset.value) <= parseInt(value)) {
                    s.classList.add('active');
                } else {
                    s.classList.remove('active');
                }
            });
        });

        star.addEventListener('mouseover', function() {
            const fieldName = this.dataset.field;
            const value = this.dataset.value;
            const fieldStars = document.querySelectorAll(`.rating-star[data-field="${fieldName}"]`);
            fieldStars.forEach(s => {
                if (parseInt(s.dataset.value) <= parseInt(value)) {
                    s.style.background = '#667eea';
                    s.style.color = 'white';
                } else {
                    s.style.background = 'white';
                    s.style.color = '#ddd';
                }
            });
        });
    });
}

function setupOptionListeners() {
    const radios = document.querySelectorAll('input[type="radio"], input[type="checkbox"]');
    radios.forEach(radio => {
        radio.addEventListener('change', function() {
            const label = this.parentElement.querySelector('label');
            if (this.checked && label) {
                label.style.color = '#667eea';
                label.style.fontWeight = '600';
            }
        });
    });
}

async function submitFeedback(e) {
    e.preventDefault();

    try {
        // Gather form data
        const patientName = document.getElementById('patientName')?.value?.trim() || 'Anonymous';
        const feedbackType = document.getElementById('feedbackType')?.value || 'general';
        const rating = document.querySelector('input[name="rating"]:checked')?.value || '3';
        const feedback = document.getElementById('feedback')?.value?.trim() || '';
        const language = document.getElementById('language')?.value || 'en';

        // Validate feedback
        if (!feedback || feedback.length === 0) {
            showErrorNotification('Please provide feedback - either by typing or speaking');
            return;
        }

        if (feedback.length > 5000) {
            showErrorNotification('Feedback exceeds 5000 character limit');
            return;
        }

        // Prepare payload for backend sentiment analysis
        const payload = {
            review_text: feedback,
            category: feedbackType,
            patient_id: 'VOICE_' + Date.now(), // Generate unique ID for voice reviews
            patient_name: patientName,
            language: language,
            input_method: currentMode, // Track if this came from voice or text
            rating: parseInt(rating),
            timestamp: new Date().toISOString()
        };

        // Show loading state
        const submitBtn = document.querySelector('button[type="submit"]');
        const originalText = submitBtn.textContent;
        submitBtn.textContent = '⏳ Analyzing your feedback...';
        submitBtn.disabled = true;

        console.log('📤 Submitting feedback via', currentMode, 'mode');
        console.log('📊 Payload:', payload);

        // Submit to backend review API
        const response = await axios.post(`${API_BASE}/reviews/submit`, payload);

        console.log('✅ Feedback submitted successfully');
        console.log('📈 Sentiment Analysis:', response.data.sentiment_analysis);

        if (response.data.sentiment_analysis) {
            console.log('  - Sentiment Score:', response.data.sentiment_analysis.overall_score);
            console.log('  - Sentiment Label:', response.data.sentiment_analysis.sentiment_label);
            console.log('  - Emotions:', response.data.sentiment_analysis.emotions);
        }

        if (response.data.alert) {
            console.warn('⚠️ Alert Generated:', response.data.alert);
        }

        // Show success message
        document.getElementById('feedbackForm').style.display = 'none';
        document.getElementById('successMessage').classList.remove('hidden');

        // Show sentiment analysis results
        showSuccessWithAnalysis(response.data);

        // Reset form for next submission
        setTimeout(() => {
            document.getElementById('feedbackForm').reset();
            document.getElementById('charCount').textContent = '0';
            document.getElementById('feedback').value = '';
            document.getElementById('transcriptText').textContent = '';
        }, 2000);

    } catch (error) {
        console.error('❌ Error submitting feedback:', error);
        
        let errorMsg = 'Error submitting feedback. ';
        
        if (error.response?.status === 503) {
            errorMsg += 'Sentiment analysis service is temporarily unavailable. Please try again later.';
        } else if (error.response?.data?.error) {
            errorMsg += error.response.data.error;
        } else if (error.message) {
            errorMsg += error.message;
        } else {
            errorMsg += 'Please try again.';
        }
        
        showErrorNotification(errorMsg);
        
        // Reset button
        const submitBtn = document.querySelector('button[type="submit"]');
        submitBtn.textContent = '📤 Submit Feedback';
        submitBtn.disabled = false;
    }
}

function showSuccessWithAnalysis(response) {
    const successDiv = document.getElementById('successMessage');
    const analysis = response.sentiment_analysis;
    
    if (analysis) {
        const sentimentEmoji = analysis.sentiment_label === 'POSITIVE' ? '😊' : 
                              analysis.sentiment_label === 'NEGATIVE' ? '😟' : '😐';
        
        successDiv.innerHTML = `
            <h2>✅ Thank You!</h2>
            <p>Your feedback has been submitted successfully.</p>
            <div class="analysis-summary" style="background: #f5f5f5; padding: 15px; border-radius: 8px; margin: 15px 0;">
                <h3>📊 Sentiment Analysis Results</h3>
                <p><strong>Sentiment:</strong> ${sentimentEmoji} ${analysis.sentiment_label}</p>
                <p><strong>Confidence Score:</strong> ${(analysis.overall_score * 100).toFixed(1)}%</p>
                ${analysis.keywords && analysis.keywords.length > 0 ? 
                    `<p><strong>Key Topics:</strong> ${analysis.keywords.join(', ')}</p>` : ''}
                ${analysis.emotions ? 
                    `<p><strong>Emotions Detected:</strong> ${Object.entries(analysis.emotions)
                        .filter(([_, score]) => score > 0.3)
                        .map(([emotion, _]) => emotion)
                        .join(', ')}</p>` : ''}
            </div>
            <p>We appreciate your input and will use it to improve our services.</p>
            <button onclick="location.reload()" class="btn btn-primary">Submit Another Feedback</button>
        `;
    }
}

function showErrorNotification(message) {
    const errorDiv = document.getElementById('errorMessage');
    document.getElementById('errorText').textContent = message;
    errorDiv.classList.remove('hidden');
    console.error('⚠️', message);
}
