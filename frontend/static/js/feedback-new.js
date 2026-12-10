// Hospital Feedback Form - Enhanced Voice Recording Version
const API_BASE = 'http://localhost:5000/api';

let currentMode = 'text';
let recognition = null;
let isListening = false;
let currentLanguage = 'en';
let fullTranscript = '';
let mediaStream = null;

// Language codes for speech recognition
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

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('📄 Feedback page loaded');
    initializeSpeechRecognition();
    setupFormListeners();
    console.log('✅ All systems initialized');
});

// ==================== SPEECH RECOGNITION SETUP ====================
function initializeSpeechRecognition() {
    // Check browser support
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    
    if (!SpeechRecognition) {
        console.error('❌ Speech Recognition NOT supported');
        const voiceBtn = document.getElementById('voiceBtn');
        if (voiceBtn) {
            voiceBtn.disabled = true;
            voiceBtn.title = 'Speech Recognition not supported in this browser';
        }
        return;
    }
    
    console.log('✅ Speech Recognition API available');
    
    try {
        recognition = new SpeechRecognition();
        
        // Configure recognition
        recognition.continuous = true;  // Don't stop after silence
        recognition.interimResults = true;  // Show interim results
        recognition.maxAlternatives = 1;  // Only best match
        recognition.lang = languageMap[currentLanguage];
        
        console.log('✅ Speech Recognition configured');
        
        // Handle start
        recognition.onstart = function() {
            isListening = true;
            fullTranscript = '';
            console.log('🎤 Recording STARTED');
            
            // Show recording UI
            const voiceBtn = document.getElementById('voiceBtn');
            const stopBtn = document.getElementById('stopVoiceBtn');
            const status = document.getElementById('voiceStatus');
            
            if (voiceBtn) voiceBtn.style.display = 'none';
            if (stopBtn) stopBtn.style.display = 'inline-block';
            if (status) status.classList.remove('hidden');
            
            const transcriptText = document.getElementById('transcriptText');
            if (transcriptText) transcriptText.textContent = '🎤 Listening... Please speak clearly';
        };
        
        // Handle results - THIS IS CRITICAL
        recognition.onresult = function(event) {
            console.log('📊 Result event received. Results count:', event.results.length, 'Result index:', event.resultIndex);
            
            let interimTranscript = '';
            let finalTranscript = '';
            
            // Process all results
            for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcript = event.results[i][0].transcript;
                const isFinal = event.results[i].isFinal;
                
                console.log(`  Result ${i}: "${transcript}" (Final: ${isFinal})`);
                
                if (isFinal) {
                    finalTranscript += transcript + ' ';
                } else {
                    interimTranscript += transcript;
                }
            }
            
            // Add final results to full transcript
            if (finalTranscript.trim()) {
                fullTranscript += finalTranscript;
                console.log('✓ Final added to transcript');
            }
            
            // Display what we have so far
            const displayText = (fullTranscript + interimTranscript).trim();
            const transcriptElement = document.getElementById('transcriptText');
            if (transcriptElement) {
                transcriptElement.textContent = displayText || '🎤 Listening...';
            }
            
            console.log('📝 Current transcript:', displayText);
        };
        
        // Handle errors
        recognition.onerror = function(event) {
            console.error('❌ Speech recognition ERROR:', event.error);
            
            let errorMsg = '';
            switch(event.error) {
                case 'network':
                    errorMsg = '🌐 Network error - check internet connection';
                    break;
                case 'no-speech':
                    errorMsg = '🔇 No speech detected - please speak louder';
                    break;
                case 'audio-capture':
                    errorMsg = '🎤 No microphone found - check device';
                    break;
                case 'not-allowed':
                    errorMsg = '🔒 Microphone access denied - allow permissions';
                    break;
                case 'network-error':
                    errorMsg = '🌐 Network error - try again';
                    break;
                default:
                    errorMsg = '⚠️ Error: ' + event.error;
            }
            
            const transcriptElement = document.getElementById('transcriptText');
            if (transcriptElement) {
                transcriptElement.textContent = errorMsg;
            }
            
            alert(errorMsg);
        };
        
        // Handle end
        recognition.onend = function() {
            isListening = false;
            console.log('⏹️ Recording STOPPED');
            
            // Update UI
            const voiceBtn = document.getElementById('voiceBtn');
            const stopBtn = document.getElementById('stopVoiceBtn');
            const status = document.getElementById('voiceStatus');
            
            if (voiceBtn) voiceBtn.style.display = 'inline-block';
            if (stopBtn) stopBtn.style.display = 'none';
            if (status) status.classList.add('hidden');
            
            // Show transcript if we have something
            const finalText = fullTranscript.trim();
            if (finalText) {
                console.log('✅ Showing transcript:', finalText);
                const transcriptContainer = document.getElementById('voiceTranscript');
                const transcriptElement = document.getElementById('transcriptText');
                
                if (transcriptElement) transcriptElement.textContent = finalText;
                if (transcriptContainer) transcriptContainer.classList.remove('hidden');
            } else {
                console.warn('⚠️ No transcript captured');
                const transcriptElement = document.getElementById('transcriptText');
                if (transcriptElement) {
                    transcriptElement.textContent = '❌ No speech detected. Please try again.';
                }
            }
        };
        
    } catch (error) {
        console.error('❌ Failed to initialize Speech Recognition:', error);
    }
}

// ==================== VOICE CONTROLS ====================
function updateLanguage() {
    currentLanguage = document.getElementById('language').value;
    console.log('🌐 Language set to:', currentLanguage, '-', languageMap[currentLanguage]);
    
    if (recognition) {
        recognition.lang = languageMap[currentLanguage];
    }
}

function startVoiceInput() {
    console.log('▶️ START VOICE INPUT called');
    
    if (!recognition) {
        console.error('❌ Speech Recognition not available');
        alert('⚠️ Voice recognition not available. Please use Chrome, Edge, or Firefox browser.');
        return;
    }
    
    if (isListening) {
        console.warn('⚠️ Already listening');
        return;
    }
    
    // Reset transcript
    fullTranscript = '';
    const transcriptContainer = document.getElementById('voiceTranscript');
    if (transcriptContainer) transcriptContainer.classList.add('hidden');
    
    try {
        console.log('🎙️ Starting recognition with language:', currentLanguage);
        recognition.start();
        console.log('✅ Recognition.start() called successfully');
    } catch(error) {
        console.error('❌ Error calling recognition.start():', error);
        
        // If already running, stop and restart
        try {
            recognition.stop();
            setTimeout(() => recognition.start(), 100);
        } catch(e) {
            console.error('❌ Error restarting recognition:', e);
            alert('Could not start voice recording. Please refresh and try again.');
        }
    }
}

function stopVoiceInput() {
    console.log('⏹️ STOP VOICE INPUT called');
    
    if (recognition && isListening) {
        try {
            recognition.stop();
            console.log('✅ Recognition.stop() called');
        } catch(error) {
            console.error('❌ Error stopping recognition:', error);
        }
    } else {
        console.warn('⚠️ Recognition not actively listening');
    }
}

function clearTranscript() {
    console.log('🗑️ Clearing transcript');
    fullTranscript = '';
    
    const transcriptText = document.getElementById('transcriptText');
    const transcriptContainer = document.getElementById('voiceTranscript');
    const voiceBtn = document.getElementById('voiceBtn');
    const status = document.getElementById('voiceStatus');
    
    if (transcriptText) transcriptText.textContent = '';
    if (transcriptContainer) transcriptContainer.classList.add('hidden');
    if (voiceBtn) voiceBtn.style.display = 'inline-block';
    if (status) status.classList.add('hidden');
}

function useTranscript() {
    const transcriptElement = document.getElementById('transcriptText');
    const transcript = transcriptElement?.textContent?.trim() || '';
    
    console.log('📋 Using transcript:', transcript.substring(0, 50) + '...');
    
    if (!transcript || transcript.length === 0) {
        alert('❌ No transcript available. Please record again.');
        return;
    }
    
    if (transcript.startsWith('❌') || transcript.startsWith('🔇') || transcript.startsWith('🎤')) {
        alert('❌ Invalid transcript. Please record again.');
        return;
    }
    
    if (transcript.length > 5000) {
        alert('⚠️ Transcript too long (max 5000 characters). Please keep it shorter.');
        return;
    }
    
    console.log('✅ Transcript valid, adding to feedback');
    
    // Set feedback textarea
    const feedbackElement = document.getElementById('feedback');
    if (feedbackElement) {
        feedbackElement.value = transcript;
        console.log('✅ Transcript set to feedback field');
    }
    
    // Update character count
    const charCount = document.getElementById('charCount');
    if (charCount) {
        charCount.textContent = transcript.length;
    }
    
    // Switch to text mode to show the transcript
    switchMode('text');
    
    // Scroll to form
    const feedbackForm = document.getElementById('feedbackForm');
    if (feedbackForm) {
        feedbackForm.scrollIntoView({ behavior: 'smooth' });
    }
}

// ==================== MODE SWITCHING ====================
function switchMode(mode) {
    currentMode = mode;
    console.log('🔄 Switching to', mode, 'mode');
    
    const textMode = document.getElementById('textMode');
    const voiceMode = document.getElementById('voiceMode');
    const textBtn = document.getElementById('textModeBtn');
    const voiceBtn = document.getElementById('voiceModeBtn');
    
    if (mode === 'text') {
        if (textMode) textMode.classList.add('active');
        if (voiceMode) voiceMode.classList.add('hidden');
        if (textBtn) textBtn.classList.add('active');
        if (voiceBtn) voiceBtn.classList.remove('active');
        
        // Stop recording if active
        if (isListening && recognition) {
            recognition.stop();
        }
    } else {
        if (textMode) textMode.classList.remove('active');
        if (voiceMode) voiceMode.classList.remove('hidden');
        if (textBtn) textBtn.classList.remove('active');
        if (voiceBtn) voiceBtn.classList.add('active');
    }
}

// ==================== FORM HANDLING ====================
function setupFormListeners() {
    // Character counter
    const feedbackTextarea = document.getElementById('feedback');
    if (feedbackTextarea) {
        feedbackTextarea.addEventListener('input', function() {
            const charCount = document.getElementById('charCount');
            if (charCount) {
                charCount.textContent = this.value.length;
            }
        });
        console.log('✅ Character counter attached');
    }
    
    // Form submission
    const feedbackForm = document.getElementById('feedbackForm');
    if (feedbackForm) {
        feedbackForm.addEventListener('submit', submitFeedback);
        console.log('✅ Form submit listener attached');
    }
}

async function submitFeedback(e) {
    e.preventDefault();
    console.log('📤 Submitting feedback...');
    
    try {
        // Get form values
        const patientName = (document.getElementById('patientName')?.value || 'Anonymous').trim();
        const feedbackType = document.getElementById('feedbackType')?.value || 'general';
        const rating = document.querySelector('input[name="rating"]:checked')?.value || '3';
        const feedback = (document.getElementById('feedback')?.value || '').trim();
        const language = document.getElementById('language')?.value || 'en';
        
        // Validate
        if (!feedback || feedback.length === 0) {
            alert('❌ Please provide feedback by typing or speaking.');
            return;
        }
        
        if (feedback.length > 5000) {
            alert('❌ Feedback exceeds 5000 characters. Please shorten it.');
            return;
        }
        
        // Prepare data
        const payload = {
            review_text: feedback,
            category: feedbackType,
            patient_name: patientName,
            language: language,
            input_method: currentMode,
            rating: parseInt(rating),
            timestamp: new Date().toISOString()
        };
        
        console.log('📊 Payload:', payload);
        
        // Show loading
        const submitBtn = document.querySelector('button[type="submit"]');
        const originalText = submitBtn.textContent;
        submitBtn.textContent = '⏳ Analyzing...';
        submitBtn.disabled = true;
        
        // Submit
        const response = await fetch('http://localhost:5000/api/reviews/submit', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(payload)
        });
        
        console.log('📨 Response status:', response.status);
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Server error');
        }
        
        const result = await response.json();
        console.log('✅ Success:', result);
        
        // Show success
        showSuccess(result);
        
        // Reset form
        setTimeout(() => {
            document.getElementById('feedbackForm').reset();
            document.getElementById('charCount').textContent = '0';
            document.getElementById('feedback').value = '';
            document.getElementById('transcriptText').textContent = '';
            submitBtn.textContent = originalText;
            submitBtn.disabled = false;
        }, 2000);
        
    } catch (error) {
        console.error('❌ Error:', error);
        alert('Error: ' + error.message);
        
        const submitBtn = document.querySelector('button[type="submit"]');
        submitBtn.textContent = '📤 Submit Feedback';
        submitBtn.disabled = false;
    }
}

function showSuccess(data) {
    document.getElementById('feedbackForm').style.display = 'none';
    
    const successDiv = document.getElementById('successMessage');
    const analysis = data.sentiment_analysis || {};
    
    let html = '<h2>✅ Thank You!</h2>';
    html += '<p>Your feedback has been submitted successfully.</p>';
    
    if (analysis.sentiment_label) {
        const emoji = analysis.sentiment_label === 'POSITIVE' ? '😊' : 
                      analysis.sentiment_label === 'NEGATIVE' ? '😟' : '😐';
        
        html += '<div style="background: #f5f5f5; padding: 15px; border-radius: 8px; margin: 15px 0;">';
        html += '<h3>📊 Analysis Results</h3>';
        html += '<p><strong>Sentiment:</strong> ' + emoji + ' ' + analysis.sentiment_label + '</p>';
        
        if (analysis.overall_score !== undefined) {
            html += '<p><strong>Score:</strong> ' + (analysis.overall_score * 100).toFixed(1) + '%</p>';
        }
        
        if (analysis.keywords && analysis.keywords.length > 0) {
            html += '<p><strong>Topics:</strong> ' + analysis.keywords.join(', ') + '</p>';
        }
        
        html += '</div>';
    }
    
    html += '<p>We appreciate your feedback and will use it to improve our services.</p>';
    html += '<button onclick="location.reload()" class="btn btn-primary">Submit Another Feedback</button>';
    
    successDiv.innerHTML = html;
    successDiv.classList.remove('hidden');
}
        isListening = false;
        console.log('✅ Recording stopped');
        
        // Update UI
        document.getElementById('voiceBtn').style.display = 'inline-block';
        document.getElementById('stopVoiceBtn').style.display = 'none';
        document.getElementById('voiceStatus').classList.add('hidden');
        
        // Show transcript and buttons
        if (fullTranscript.trim()) {
            document.getElementById('voiceTranscript').classList.remove('hidden');
            document.getElementById('transcriptText').textContent = fullTranscript.trim();
        }
    };
}

// ==================== VOICE CONTROLS ====================
function updateLanguage() {
    currentLanguage = document.getElementById('language').value;
    console.log('🌐 Language changed to:', currentLanguage);
    
    if (recognition) {
        recognition.lang = languageMap[currentLanguage];
    }
}

function startVoiceInput() {
    if (!recognition) {
        alert('Voice recognition not available in your browser. Please use Chrome, Edge, or Firefox.');
        return;
    }
    
    if (isListening) {
        console.warn('Already recording');
        return;
    }
    
    fullTranscript = '';
    document.getElementById('voiceTranscript').classList.add('hidden');
    document.getElementById('transcriptText').textContent = '';
    
    try {
        recognition.start();
    } catch(error) {
        console.error('Error starting recognition:', error);
        alert('Could not start voice recording. Please try again.');
    }
}

function stopVoiceInput() {
    if (recognition && isListening) {
        try {
            recognition.stop();
        } catch(error) {
            console.error('Error stopping recognition:', error);
        }
    }
}

function clearTranscript() {
    fullTranscript = '';
    document.getElementById('transcriptText').textContent = '';
    document.getElementById('voiceTranscript').classList.add('hidden');
    document.getElementById('voiceBtn').style.display = 'inline-block';
    document.getElementById('voiceStatus').classList.add('hidden');
}

function useTranscript() {
    const transcript = document.getElementById('transcriptText').textContent?.trim();
    
    if (!transcript || transcript.length === 0 || transcript.startsWith('❌')) {
        alert('No valid transcript available. Please record again.');
        return;
    }
    
    if (transcript.length > 5000) {
        alert('Transcript is too long. Please keep it under 5000 characters.');
        return;
    }
    
    // Set feedback textarea
    document.getElementById('feedback').value = transcript;
    document.getElementById('charCount').textContent = transcript.length;
    
    // Switch to text mode
    switchMode('text');
}

// ==================== MODE SWITCHING ====================
function switchMode(mode) {
    currentMode = mode;
    console.log('🔄 Switching to', mode, 'mode');
    
    const textMode = document.getElementById('textMode');
    const voiceMode = document.getElementById('voiceMode');
    const textBtn = document.getElementById('textModeBtn');
    const voiceBtn = document.getElementById('voiceModeBtn');
    
    if (mode === 'text') {
        textMode.classList.add('active');
        voiceMode.classList.add('hidden');
        textBtn.classList.add('active');
        voiceBtn.classList.remove('active');
        
        if (isListening) {
            stopVoiceInput();
        }
    } else {
        textMode.classList.remove('active');
        voiceMode.classList.remove('hidden');
        textBtn.classList.remove('active');
        voiceBtn.classList.add('active');
    }
}

// ==================== FORM HANDLING ====================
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
    
    console.log('✅ Form listeners attached');
}

async function submitFeedback(e) {
    e.preventDefault();
    console.log('📤 Submitting feedback...');
    
    try {
        // Get form values
        const patientName = (document.getElementById('patientName')?.value || 'Anonymous').trim();
        const feedbackType = document.getElementById('feedbackType')?.value || 'general';
        const rating = document.querySelector('input[name="rating"]:checked')?.value || '3';
        const feedback = (document.getElementById('feedback')?.value || '').trim();
        const language = document.getElementById('language')?.value || 'en';
        
        // Validate
        if (!feedback || feedback.length === 0) {
            alert('Please provide feedback by typing or speaking.');
            return;
        }
        
        if (feedback.length > 5000) {
            alert('Feedback exceeds 5000 characters. Please shorten it.');
            return;
        }
        
        // Prepare data
        const payload = {
            review_text: feedback,
            category: feedbackType,
            patient_name: patientName,
            language: language,
            input_method: currentMode,
            rating: parseInt(rating),
            timestamp: new Date().toISOString()
        };
        
        console.log('📊 Sending payload:', payload);
        
        // Show loading
        const submitBtn = document.querySelector('button[type="submit"]');
        const originalText = submitBtn.textContent;
        submitBtn.textContent = '⏳ Analyzing...';
        submitBtn.disabled = true;
        
        // Submit
        const response = await fetch('http://localhost:5000/api/reviews/submit', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(payload)
        });
        
        console.log('📨 Response status:', response.status);
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Server error');
        }
        
        const result = await response.json();
        console.log('✅ Success:', result);
        
        // Show success
        showSuccess(result);
        
        // Reset form
        setTimeout(() => {
            document.getElementById('feedbackForm').reset();
            document.getElementById('charCount').textContent = '0';
            document.getElementById('feedback').value = '';
            document.getElementById('transcriptText').textContent = '';
            submitBtn.textContent = originalText;
            submitBtn.disabled = false;
        }, 2000);
        
    } catch (error) {
        console.error('❌ Error:', error);
        alert('Error: ' + error.message);
        
        const submitBtn = document.querySelector('button[type="submit"]');
        submitBtn.textContent = '📤 Submit Feedback';
        submitBtn.disabled = false;
    }
}

function showSuccess(data) {
    document.getElementById('feedbackForm').style.display = 'none';
    
    const successDiv = document.getElementById('successMessage');
    const analysis = data.sentiment_analysis || {};
    
    let html = '<h2>✅ Thank You!</h2>';
    html += '<p>Your feedback has been submitted successfully.</p>';
    
    if (analysis.sentiment_label) {
        const emoji = analysis.sentiment_label === 'POSITIVE' ? '😊' : 
                      analysis.sentiment_label === 'NEGATIVE' ? '😟' : '😐';
        
        html += '<div style="background: #f5f5f5; padding: 15px; border-radius: 8px; margin: 15px 0;">';
        html += '<h3>📊 Analysis Results</h3>';
        html += '<p><strong>Sentiment:</strong> ' + emoji + ' ' + analysis.sentiment_label + '</p>';
        
        if (analysis.overall_score !== undefined) {
            html += '<p><strong>Score:</strong> ' + (analysis.overall_score * 100).toFixed(1) + '%</p>';
        }
        
        if (analysis.keywords && analysis.keywords.length > 0) {
            html += '<p><strong>Topics:</strong> ' + analysis.keywords.join(', ') + '</p>';
        }
        
        html += '</div>';
    }
    
    html += '<p>We appreciate your feedback and will use it to improve our services.</p>';
    html += '<button onclick="location.reload()" class="btn btn-primary">Submit Another Feedback</button>';
    
    successDiv.innerHTML = html;
    successDiv.classList.remove('hidden');
}
