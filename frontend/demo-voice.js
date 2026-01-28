// demo-complete.js - Complete Voice Recognition Functionality
const BACKEND = "http://127.0.0.1:5001";

// ============================================
// UTILITY FUNCTIONS
// ============================================
function formatFileSize(bytes) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function audioBufferToWav(buffer) {
  let numOfChan = buffer.numberOfChannels,
      length = buffer.length * numOfChan * 2 + 44,
      bufferArr = new ArrayBuffer(length),
      view = new DataView(bufferArr),
      channels = [],
      sample,
      offset = 0,
      pos = 0;

  function setUint16(data) { view.setUint16(pos, data, true); pos += 2; }
  function setUint32(data) { view.setUint32(pos, data, true); pos += 4; }

  setUint32(0x46464952); // "RIFF"
  setUint32(length - 8);
  setUint32(0x45564157); // "WAVE"
  setUint32(0x20746d66); // "fmt "
  setUint32(16);
  setUint16(1); // PCM
  setUint16(numOfChan);
  setUint32(buffer.sampleRate);
  setUint32(buffer.sampleRate * 2 * numOfChan);
  setUint16(numOfChan * 2);
  setUint16(16);
  setUint32(0x61746164); // "data"
  setUint32(length - pos - 4);

  for (let i = 0; i < numOfChan; i++)
    channels.push(buffer.getChannelData(i));

  while (pos < length) {
    for (let i = 0; i < numOfChan; i++) {
      sample = Math.max(-1, Math.min(1, channels[i][offset]));
      view.setInt16(pos, sample < 0 ? sample * 0x8000 : sample * 0x7FFF, true);
      pos += 2;
    }
    offset++;
  }

  return bufferArr;
}

// ============================================
// TAB SWITCHING
// ============================================
document.getElementById('tab-sound').addEventListener('click', function() {
  document.getElementById('content-sound').classList.remove('hidden');
  document.getElementById('content-voice').classList.add('hidden');
  this.classList.add('bg-gradient-to-r', 'from-indigo-600', 'to-purple-600', 'text-white');
  this.classList.remove('text-gray-600');
  document.getElementById('tab-voice').classList.remove('bg-gradient-to-r', 'from-indigo-600', 'to-purple-600', 'text-white');
  document.getElementById('tab-voice').classList.add('text-gray-600');
});

document.getElementById('tab-voice').addEventListener('click', function() {
  document.getElementById('content-voice').classList.remove('hidden');
  document.getElementById('content-sound').classList.add('hidden');
  this.classList.add('bg-gradient-to-r', 'from-indigo-600', 'to-purple-600', 'text-white');
  this.classList.remove('text-gray-600');
  document.getElementById('tab-sound').classList.remove('bg-gradient-to-r', 'from-indigo-600', 'to-purple-600', 'text-white');
  document.getElementById('tab-sound').classList.add('text-gray-600');
  
  // Load enrolled voices when switching to voice tab
  loadEnrolledVoices();
});

// ============================================
// SOUND CLASSIFICATION
// ============================================
const fileInputSound = document.getElementById('audio-file-sound');
const classifyBtn = document.getElementById('classify-btn');

// File upload handling
fileInputSound.addEventListener('change', function(e) {
  if (e.target.files.length > 0) {
    const file = e.target.files[0];
    document.getElementById('file-name-sound').textContent = file.name;
    document.getElementById('file-size-sound').textContent = formatFileSize(file.size);
    document.getElementById('file-info-sound').classList.remove('hidden');
  }
});

function clearFileSound() {
  fileInputSound.value = '';
  document.getElementById('file-info-sound').classList.add('hidden');
}

// Sound classification
classifyBtn.addEventListener('click', async function() {
  if (!fileInputSound.files[0]) {
    alert('Please select an audio file first');
    return;
  }

  const formData = new FormData();
  formData.append('file', fileInputSound.files[0]);

  // Show loading state
  this.innerHTML = '<svg class="w-5 h-5 animate-spin" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"></path></svg><span>Analyzing...</span>';
  this.disabled = true;

  try {
    const response = await fetch(`${BACKEND}/predict`, {
      method: 'POST',
      body: formData
    });

    const data = await response.json();
    
    if (data.error) {
      alert('Error: ' + data.error);
      return;
    }

    displaySoundResults(data);
  } catch (error) {
    console.error('Error:', error);
    alert('Error: Make sure the backend server is running on port 5001');
  } finally {
    // Reset button
    this.innerHTML = '<svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path></svg><span>Classify Sound</span>';
    this.disabled = false;
  }
});

function displaySoundResults(data) {
  document.getElementById('result-section-sound').classList.remove('hidden');
  
  const confidence = (data.confidence * 100).toFixed(1);
  document.getElementById('confidence-score').textContent = confidence + '%';
  document.getElementById('confidence-progress').style.width = confidence + '%';

  const resultsContainer = document.getElementById('sound-results');
  resultsContainer.innerHTML = '';

  if (data.all) {
    const sortedResults = Object.entries(data.all)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5);

    sortedResults.forEach(([label, score]) => {
      const percentage = (score * 100).toFixed(1);
      const resultItem = document.createElement('div');
      resultItem.className = 'result-item';
      resultItem.innerHTML = `
        <div class="flex justify-between items-center mb-2">
          <span class="font-medium capitalize">${label.replace(/_/g, ' ')}</span>
          <span class="font-bold">${percentage}%</span>
        </div>
        <div class="progress-bar">
          <div class="progress-fill" style="width: ${percentage}%"></div>
        </div>
      `;
      resultsContainer.appendChild(resultItem);
    });
  }

  // Scroll to results
  document.getElementById('result-section-sound').scrollIntoView({ 
    behavior: 'smooth', 
    block: 'nearest' 
  });
}

// Recording for sound classification
let mediaRecorderSound, audioChunksSound = [];
let recordingIntervalSound, recordingSecondsSound = 0;

document.getElementById('start-record-sound').addEventListener('click', async function() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorderSound = new MediaRecorder(stream, { mimeType: 'audio/webm' });
    audioChunksSound = [];
    recordingSecondsSound = 0;

    mediaRecorderSound.ondataavailable = e => audioChunksSound.push(e.data);
    
    mediaRecorderSound.onstop = async () => {
      const blob = new Blob(audioChunksSound, { type: 'audio/webm' });
      const arrayBuffer = await blob.arrayBuffer();
      const audioContext = new AudioContext();
      const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
      const wavBuffer = audioBufferToWav(audioBuffer);
      const wavBlob = new Blob([wavBuffer], { type: 'audio/wav' });
      
      document.getElementById('playback-sound').src = URL.createObjectURL(wavBlob);
      document.getElementById('playback-sound').classList.remove('hidden');
      
      const file = new File([wavBlob], 'recorded.wav', { type: 'audio/wav' });
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInputSound.files = dt.files;
      
      document.getElementById('file-name-sound').textContent = 'recorded.wav';
      document.getElementById('file-size-sound').textContent = formatFileSize(wavBlob.size);
      document.getElementById('file-info-sound').classList.remove('hidden');
    };

    mediaRecorderSound.start();
    
    document.getElementById('recording-indicator-sound').classList.remove('hidden');
    document.getElementById('idle-indicator-sound').classList.add('hidden');
    document.getElementById('waveform-sound').classList.remove('hidden');
    document.getElementById('recording-time-sound').classList.remove('hidden');
    document.getElementById('start-record-sound').classList.add('hidden');
    document.getElementById('stop-record-sound').classList.remove('hidden');

    recordingIntervalSound = setInterval(() => {
      recordingSecondsSound++;
      const minutes = Math.floor(recordingSecondsSound / 60);
      const seconds = recordingSecondsSound % 60;
      document.getElementById('recording-time-sound').textContent = 
        `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
    }, 1000);
  } catch (error) {
    alert('Microphone access denied or not available');
    console.error(error);
  }
});

document.getElementById('stop-record-sound').addEventListener('click', function() {
  if (mediaRecorderSound && mediaRecorderSound.state === 'recording') {
    mediaRecorderSound.stop();
    clearInterval(recordingIntervalSound);
    
    document.getElementById('recording-indicator-sound').classList.add('hidden');
    document.getElementById('idle-indicator-sound').classList.remove('hidden');
    document.getElementById('waveform-sound').classList.add('hidden');
    document.getElementById('start-record-sound').classList.remove('hidden');
    document.getElementById('stop-record-sound').classList.add('hidden');
  }
});

// ============================================
// VOICE ENROLLMENT
// ============================================
const fileInputEnroll = document.getElementById('audio-file-enroll');
const enrollNameInput = document.getElementById('enroll-name');
const enrollBtn = document.getElementById('enroll-btn');

fileInputEnroll.addEventListener('change', function(e) {
  if (e.target.files.length > 0) {
    const file = e.target.files[0];
    document.getElementById('file-name-enroll').textContent = file.name;
    document.getElementById('file-size-enroll').textContent = formatFileSize(file.size);
    document.getElementById('enroll-file-info').classList.remove('hidden');
  }
});

function clearFileEnroll() {
  fileInputEnroll.value = '';
  document.getElementById('enroll-file-info').classList.add('hidden');
}

enrollBtn.addEventListener('click', async function() {
  const name = enrollNameInput.value.trim();
  
  if (!name) {
    alert('Please enter a name');
    return;
  }
  
  if (!fileInputEnroll.files[0]) {
    alert('Please upload or record a voice sample');
    return;
  }

  const formData = new FormData();
  formData.append('file', fileInputEnroll.files[0]);
  formData.append('name', name);

  // Show loading state
  this.innerHTML = '<svg class="w-5 h-5 animate-spin" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"></path></svg><span>Enrolling...</span>';
  this.disabled = true;

  try {
    const response = await fetch(`${BACKEND}/enroll`, {
      method: 'POST',
      body: formData
    });
    
    const data = await response.json();
    
    if (data.status === 'success') {
      alert(`✅ Voice enrolled successfully for ${name}!`);
      enrollNameInput.value = '';
      fileInputEnroll.value = '';
      document.getElementById('enroll-file-info').classList.add('hidden');
      loadEnrolledVoices();
    } else {
      alert(`Error: ${data.error || 'Enrollment failed'}`);
    }
  } catch (error) {
    console.error('Error:', error);
    alert('Error: Make sure the backend server is running on port 5001');
  } finally {
    // Reset button
    this.innerHTML = '<svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 6v6m0 0v6m0-6h6m-6 0H6"></path></svg><span>Enroll Voice</span>';
    this.disabled = false;
  }
});

// ============================================
// VOICE IDENTIFICATION
// ============================================
const fileInputIdentify = document.getElementById('audio-file-identify');
const identifyBtn = document.getElementById('identify-btn');

fileInputIdentify.addEventListener('change', function(e) {
  if (e.target.files.length > 0) {
    const file = e.target.files[0];
    document.getElementById('file-name-identify').textContent = file.name;
    document.getElementById('file-size-identify').textContent = formatFileSize(file.size);
    document.getElementById('identify-file-info').classList.remove('hidden');
  }
});

function clearFileIdentify() {
  fileInputIdentify.value = '';
  document.getElementById('identify-file-info').classList.add('hidden');
}

identifyBtn.addEventListener('click', async function() {
  if (!fileInputIdentify.files[0]) {
    alert('Please upload or record a voice sample');
    return;
  }

  const formData = new FormData();
  formData.append('file', fileInputIdentify.files[0]);

  // Show loading state
  this.innerHTML = '<svg class="w-5 h-5 animate-spin" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"></path></svg><span>Identifying...</span>';
  this.disabled = true;

  try {
    const response = await fetch(`${BACKEND}/identify`, {
      method: 'POST',
      body: formData
    });
    
    const data = await response.json();
    displayVoiceResults(data);
  } catch (error) {
    console.error('Error:', error);
    alert('Error: Make sure the backend server is running and voices are enrolled');
  } finally {
    // Reset button
    this.innerHTML = '<svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"></path></svg><span>Identify Voice</span>';
    this.disabled = false;
  }
});

function displayVoiceResults(data) {
  const resultDiv = document.getElementById('identify-result');
  resultDiv.classList.remove('hidden');
  
  if (data.status === 'unknown') {
    document.getElementById('identified-speaker').textContent = 'Unknown Speaker';
    document.getElementById('identification-confidence').textContent = 
      ((data.confidence || 0) * 100).toFixed(1) + '%';
    resultDiv.classList.remove('from-purple-100', 'to-pink-100');
    resultDiv.classList.add('from-red-100', 'to-orange-100');
  } else {
    document.getElementById('identified-speaker').textContent = data.identified_as || 'Unknown';
    document.getElementById('identification-confidence').textContent = 
      ((data.confidence || 0) * 100).toFixed(1) + '%';
    resultDiv.classList.remove('from-red-100', 'to-orange-100');
    resultDiv.classList.add('from-purple-100', 'to-pink-100');
  }

  // Scroll to results
  resultDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ============================================
// ENROLLED VOICES LIST
// ============================================
async function loadEnrolledVoices() {
  try {
    const response = await fetch(`${BACKEND}/voices`);
    const data = await response.json();
    
    const voiceList = document.getElementById('voice-list');
    const noVoicesMessage = document.getElementById('no-voices-message');
    
    voiceList.innerHTML = '';
    
    if (data.enrolled_names && data.enrolled_names.length > 0) {
      data.enrolled_names.forEach(name => {
        const voiceItem = document.createElement('div');
        voiceItem.className = 'flex justify-between items-center p-4 bg-gradient-to-r from-indigo-50 to-purple-50 rounded-xl hover:shadow-md transition-all';
        voiceItem.innerHTML = `
          <div class="flex items-center space-x-3">
            <div class="w-12 h-12 bg-gradient-to-br from-indigo-500 to-purple-500 rounded-full flex items-center justify-center">
              <span class="text-white font-bold text-lg">${name.charAt(0).toUpperCase()}</span>
            </div>
            <div>
              <p class="font-semibold text-gray-900">${name}</p>
              <p class="text-sm text-gray-600">Enrolled voice</p>
            </div>
          </div>
          <button onclick="deleteVoice('${name}')" class="text-red-500 hover:text-red-700 transition-colors p-2">
            <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path>
            </svg>
          </button>
        `;
        voiceList.appendChild(voiceItem);
      });
    } else {
      voiceList.innerHTML = `
        <div class="text-center py-8 text-gray-500" id="no-voices-message">
          No voices enrolled yet. Add your first voice above.
        </div>
      `;
    }
  } catch (error) {
    console.error('Error loading voices:', error);
  }
}

async function deleteVoice(name) {
  if (!confirm(`Are you sure you want to delete ${name}'s voice?`)) {
    return;
  }

  try {
    const response = await fetch(`${BACKEND}/voices/${name}`, {
      method: 'DELETE'
    });
    
    const data = await response.json();
    
    if (data.status === 'success') {
      alert(`✅ Voice deleted: ${name}`);
      loadEnrolledVoices();
    } else {
      alert(`Error: ${data.error || 'Deletion failed'}`);
    }
  } catch (error) {
    console.error('Error:', error);
    alert('Error deleting voice');
  }
}

// Load enrolled voices on page load
document.addEventListener('DOMContentLoaded', function() {
  loadEnrolledVoices();
});