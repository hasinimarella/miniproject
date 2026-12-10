/**
 * Hospital Patient Voice Feedback System
 * Efficient voice recording with real-time transcription for hospital feedback analysis
 */

class HospitalVoiceRecorder {
    constructor() {
        this.recognition = null;
        this.isRecording = false;
        this.transcript = '';
        this.interimTranscript = '';
        this.mediaRecorder = null;
        this.audioChunks = [];
        this.currentLanguage = 'en-US';
        
        // Language mapping
        this.languages = {
            'en': { code: 'en-US', name: '🇬🇧 English' },
            'hi': { code: 'hi-IN', name: '🇮🇳 हिन्दी' },
            'ta': { code: 'ta-IN', name: '🇮🇳 தமிழ்' },
            'te': { code: 'te-IN', name: '🇮🇳 తెలుగు' },
            'gu': { code: 'gu-IN', name: '🇮🇳 ગુજરાતી' },
            'bn': { code: 'bn-IN', name: '🇮🇳 বাংলা' },
            'mr': { code: 'mr-IN', name: '🇮🇳 मराठी' },
            'kn': { code: 'kn-IN', name: '🇮🇳 ಕನ್ನಡ' },
            'ml': { code: 'ml-IN', name: '🇮🇳 മലയാളം' },
            'ur': { code: 'ur-PK', name: '🇵🇰 اردو' }
        };
        
        this.init();
    }
    
    init() {
        try {
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SpeechRecognition) {
                console.warn('⚠️ Speech Recognition not supported');
                this.disableVoiceMode();
                return;
            }
            
            this.recognition = new SpeechRecognition();
            this.setupRecognition();
            console.log('✅ Voice recorder initialized');
        } catch (error) {
            console.error('❌ Failed to initialize voice recorder:', error);
            this.disableVoiceMode();
        }
    }
    
    setupRecognition() {
        this.recognition.continuous = true;
        this.recognition.interimResults = true;
        this.recognition.maxAlternatives = 1;
        
        this.recognition.onstart = () => {
            this.isRecording = true;
            this.transcript = '';
            this.interimTranscript = '';
            this.updateUI('recording');
            console.log('🎤 Recording started');
        };
        
        this.recognition.onresult = (event) => {
            this.interimTranscript = '';
            
            for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcript = event.results[i][0].transcript;
                
                if (event.results[i].isFinal) {
                    this.transcript += transcript + ' ';
                } else {
                    this.interimTranscript += transcript;
                }
            }
            
            this.displayTranscript();
        };
        
        this.recognition.onerror = (event) => {
            console.error('❌ Speech error:', event.error);
            this.handleSpeechError(event.error);
        };
        
        this.recognition.onend = () => {
            this.isRecording = false;
            this.updateUI('stopped');
            console.log('⏹️ Recording stopped');
        };
    }
    
    handleSpeechError(error) {
        let message = '';
        const errorMap = {
            'network': '🌐 Network error - check internet',
            'no-speech': '🔇 No speech detected - speak louder',
            'audio-capture': '🎤 Microphone not found',
            'not-allowed': '🔒 Microphone access denied',
            'network-error': '🌐 Network connection failed'
        };
        
        message = errorMap[error] || `⚠️ ${error}`;
        this.showError(message);
    }
    
    startRecording() {
        if (!this.recognition) {
            alert('Voice recording not supported in this browser');
            return;
        }
        
        if (this.isRecording) return;
        
        try {
            this.recognition.lang = this.currentLanguage;
            this.recognition.start();
        } catch (error) {
            console.error('Error starting recording:', error);
        }
    }
    
    stopRecording() {
        if (!this.recognition || !this.isRecording) return;
        
        try {
            this.recognition.stop();
        } catch (error) {
            console.error('Error stopping recording:', error);
        }
    }
    
    setLanguage(langCode) {
        this.currentLanguage = this.languages[langCode]?.code || 'en-US';
        console.log('🌐 Language set to:', this.currentLanguage);
    }
    
    getTranscript() {
        return this.transcript.trim();
    }
    
    clearTranscript() {
        this.transcript = '';
        this.interimTranscript = '';
        this.audioChunks = [];
        this.displayTranscript();
    }
    
    displayTranscript() {
        const transcriptDiv = document.getElementById('liveTranscript');
        if (transcriptDiv) {
            const display = (this.transcript + this.interimTranscript).trim() || '🎤 Listening...';
            transcriptDiv.textContent = display;
        }
    }
    
    updateUI(state) {
        const startBtn = document.getElementById('startRecordBtn');
        const stopBtn = document.getElementById('stopRecordBtn');
        const transcriptDiv = document.getElementById('transcriptContainer');
        
        if (state === 'recording') {
            if (startBtn) startBtn.disabled = true;
            if (stopBtn) stopBtn.disabled = false;
            if (transcriptDiv) transcriptDiv.classList.remove('hidden');
        } else {
            if (startBtn) startBtn.disabled = false;
            if (stopBtn) stopBtn.disabled = true;
        }
    }
    
    showError(message) {
        const errorDiv = document.getElementById('voiceError');
        if (errorDiv) {
            errorDiv.textContent = message;
            errorDiv.classList.remove('hidden');
            setTimeout(() => {
                errorDiv.classList.add('hidden');
            }, 5000);
        }
    }
    
    disableVoiceMode() {
        const voiceBtn = document.getElementById('voiceModeBtn');
        const startBtn = document.getElementById('startRecordBtn');
        if (voiceBtn) voiceBtn.disabled = true;
        if (startBtn) startBtn.disabled = true;
    }
}

// Initialize globally
let voiceRecorder = null;

document.addEventListener('DOMContentLoaded', () => {
    voiceRecorder = new HospitalVoiceRecorder();
});

// Public interface functions
function switchToVoiceMode() {
    const textMode = document.getElementById('textModeSection');
    const voiceMode = document.getElementById('voiceModeSection');
    
    if (textMode) textMode.classList.add('hidden');
    if (voiceMode) voiceMode.classList.remove('hidden');
    console.log('📝 Switched to voice mode');
}

function switchToTextMode() {
    const textMode = document.getElementById('textModeSection');
    const voiceMode = document.getElementById('voiceModeSection');
    
    if (textMode) textMode.classList.remove('hidden');
    if (voiceMode) voiceMode.classList.add('hidden');
    console.log('✍️ Switched to text mode');
}

function startVoiceRecording() {
    if (voiceRecorder) {
        voiceRecorder.startRecording();
    }
}

function stopVoiceRecording() {
    if (voiceRecorder) {
        voiceRecorder.stopRecording();
    }
}

function useRecordedVoice() {
    if (!voiceRecorder) return;
    
    const transcript = voiceRecorder.getTranscript();
    if (!transcript) {
        alert('❌ No voice recorded. Please try again.');
        return;
    }
    
    const feedbackTextarea = document.getElementById('feedbackText');
    if (feedbackTextarea) {
        feedbackTextarea.value = transcript;
        feedbackTextarea.dispatchEvent(new Event('input'));
        console.log('✅ Voice transcript inserted');
    }
    
    // Mark that this submission originated from voice input
    try {
        window.lastInputMethod = 'voice';
    } catch (e) {
        console.warn('Unable to set lastInputMethod flag:', e);
    }
    
    // Switch to text mode to see the full form
    switchToTextMode();
}

function changeLanguage(langCode) {
    if (voiceRecorder) {
        voiceRecorder.setLanguage(langCode);
    }
}

function clearVoiceRecording() {
    if (voiceRecorder) {
        voiceRecorder.clearTranscript();
        console.log('🗑️ Recording cleared');
    }
}
