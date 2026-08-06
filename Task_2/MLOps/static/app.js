let conversationHistory = [];

// --- PERSISTENT SESSION CHECK ---
let jwtToken = localStorage.getItem('jwtToken');
let savedUsername = localStorage.getItem('savedUsername');

// Automatically log the user in if their token is saved in the browser
if (jwtToken && savedUsername) {
    document.getElementById('auth-panel').style.display = 'none';
    document.getElementById('app-container').style.display = 'block';
    document.getElementById('user-badge').textContent = savedUsername;
    setTimeout(refreshStatus, 100); 
}

// --- AUTHENTICATION LOGIC ---

document.getElementById('register-btn').addEventListener('click', async () => {
    const username = document.getElementById('username-input').value.trim();
    const password = document.getElementById('password-input').value.trim();
    if (!username || !password) return alert("Enter username and password");

    try {
        const res = await fetch('http://127.0.0.1:8000/register', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password })
        });
        if (res.ok) alert("Registered successfully! You can now log in.");
        else alert("Registration failed. Username might be taken.");
    } catch (err) { alert("Error connecting to server."); }
});

document.getElementById('login-btn').addEventListener('click', async () => {
    const username = document.getElementById('username-input').value.trim();
    const password = document.getElementById('password-input').value.trim();
    if (!username || !password) return alert("Enter username and password");

    const formData = new URLSearchParams();
    formData.append("username", username);
    formData.append("password", password);

    try {
        const res = await fetch('http://127.0.0.1:8000/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
            body: formData
        });
        const data = await res.json();
        
        if (data.access_token) {
            jwtToken = data.access_token;
            
            // Save the credentials to the browser permanently
            localStorage.setItem('jwtToken', jwtToken);
            localStorage.setItem('savedUsername', username);

            document.getElementById('auth-panel').style.display = 'none';
            document.getElementById('app-container').style.display = 'block';
            document.getElementById('user-badge').textContent = username;
            refreshStatus();
        } else {
            alert("Login failed. Check your credentials.");
        }
    } catch (err) { alert("Error connecting to server."); }
});

// LOGOUT FUNCTIONALITY
document.getElementById('logout-btn').addEventListener('click', () => {
    localStorage.removeItem('jwtToken');
    localStorage.removeItem('savedUsername');
    location.reload(); 
});


// --- APP LOGIC ---

function renderDocList(docs, total) {
    const listEl = document.getElementById('doc-list');
    if (!listEl) return;
    listEl.innerHTML = '';
    docs.forEach(doc => {
        const li = document.createElement('li');
        li.textContent = `📄 ${doc}`;
        listEl.appendChild(li);
    });
}

async function refreshStatus() {
    if (!jwtToken) return;
    try {
        const res = await fetch('http://127.0.0.1:8000/status', {
            headers: {
                'Authorization': `Bearer ${jwtToken}`
            }
        });
        const data = await res.json();

        if (!res.ok) {
            console.error("Status error from server:", data);
            return;
        }
        
        document.getElementById('status-badge').textContent = `Model: ${data.ollama_model}`;
        document.getElementById('chunk-size-badge').textContent = data.chunk_size + " characters";
        document.getElementById('total-chunks-badge').textContent = data.total_chunks;
        renderDocList(data.documents);
    } catch (error) { console.error("Backend unreachable", error); }
}

const fileInput = document.getElementById('file-input');
const fileLabel = document.getElementById('file-label');
const uploadBtn = document.getElementById('upload-btn');
const dropZone = document.getElementById('drop-zone');

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        fileLabel.textContent = e.target.files[0].name;
        uploadBtn.disabled = false;
    }
});

dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('highlight'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('highlight'));
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('highlight');
    if (e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
        fileLabel.textContent = e.dataTransfer.files[0].name;
        uploadBtn.disabled = false;
    }
});

uploadBtn.addEventListener('click', async () => {
    const file = fileInput.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    uploadBtn.textContent = "Uploading...";
    uploadBtn.disabled = true;

    try {
        const res = await fetch('http://127.0.0.1:8000/upload', {
            method: 'POST',
            headers: { 'Authorization': `Bearer ${jwtToken}` },
            body: formData
        });
        const result = await res.json();
        if (res.ok) {
            document.getElementById('upload-result-text').textContent = `✅ Success: Generated ${result.chunks_stored} chunks from ${result.filename}.`;
        } else {
            alert("Error: " + result.detail);
        }
        refreshStatus();
    } catch (err) {
        alert("Upload failed.");
    } finally {
        uploadBtn.textContent = "Upload Document";
        uploadBtn.disabled = false;
        fileLabel.textContent = "Choose File";
        fileInput.value = "";
    }
});

const questionInput = document.getElementById('question-input');
questionInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        document.getElementById('ask-btn').click();
    }
});


function appendMessage(role, text) {
    const chatBox = document.getElementById('chat-box');
    const msgDiv = document.createElement('div');
    msgDiv.className = `chat-bubble ${role}`;
    msgDiv.textContent = text;
    chatBox.appendChild(msgDiv);
    chatBox.scrollTop = chatBox.scrollHeight;
}

function appendThinking() {
    const chatBox = document.getElementById('chat-box');
    const thinking = document.createElement('div');
    thinking.id = 'thinking-bubble';
    thinking.className = 'chat-bubble assistant thinking';
    thinking.textContent = 'Generating medical response...';
    chatBox.appendChild(thinking);
    chatBox.scrollTop = chatBox.scrollHeight;
}

function appendAnswer(answer, sources) {
    const thinking = document.getElementById('thinking-bubble');
    if (thinking) thinking.remove();

    const chatBox = document.getElementById('chat-box');
    const answerContainer = document.createElement('div');
    answerContainer.className = 'chat-bubble assistant';
    
    let htmlContent = `<p>${answer}</p>`;
    if (sources && sources.length > 0) {
        htmlContent += `<div style="margin-top: 10px; font-size: 0.85em; background: #fff; padding: 12px; border-radius: 4px; border: 1px solid #ddd;"><strong>Grounded Sources & Retrieved Context:</strong><ul style="margin: 8px 0 0 0; padding-left: 20px;">`;
        sources.forEach(src => {
            // Replaces the old basic list item with one that includes scores and context text
            htmlContent += `<li style="margin-bottom: 10px;">
                <strong>📄 ${src.source} (Chunk: ${src.chunk_index}) | Similarity Score (Distance): ${src.distance}</strong><br>
                <span style="color: #555; display: inline-block; margin-top: 4px;"><em>Context: "${src.text.substring(0, 200)}..."</em></span>
            </li>`;
        });
        htmlContent += `</ul></div>`;
        }
    answerContainer.innerHTML = htmlContent;
    chatBox.appendChild(answerContainer);
    chatBox.scrollTop = chatBox.scrollHeight;
}

document.getElementById('ask-btn').addEventListener('click', async () => {
    const question = questionInput.value.trim();
    if (!question) return;

    appendMessage('user', question);
    questionInput.value = '';
    
    const askBtn = document.getElementById('ask-btn');
    askBtn.disabled = true;
    appendThinking();

    try {
        const res = await fetch('http://127.0.0.1:8000/ask', {
            method: 'POST',
            headers: { 
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${jwtToken}`
            },
            body: JSON.stringify({ 
                question: question, 
                top_k: 5,
                history: conversationHistory 
            })
        });

        const data = await res.json();
        
        if (!res.ok) throw new Error(data.detail || "API Error");

        appendAnswer(data.answer, data.sources);
        
        conversationHistory.push({ role: "user", content: question });
        conversationHistory.push({ role: "assistant", content: data.answer });

    } catch (err) {
        const thinking = document.getElementById('thinking-bubble');
        if (thinking) thinking.remove();
        appendMessage('assistant', `Error: ${err.message}`);
    } finally {
        askBtn.disabled = false;
    }
});