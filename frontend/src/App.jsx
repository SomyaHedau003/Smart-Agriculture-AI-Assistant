import { useMemo, useState } from 'react';

const API_BASE = import.meta.env.VITE_API_BASE_URL || (window.location.port === '8000' ? '' : 'http://localhost:8000');

const helplines = [
  { name: 'Kisan Call Centre', detail: '1551 / 1800-180-1551', href: 'tel:18001801551' },
  { name: 'PM-KISAN Support', detail: '011-23381092', href: 'tel:01123381092' },
  { name: 'Crop Insurance', detail: '1800-180-1551', href: 'tel:18001801551' },
  { name: 'Fertilizer Support', detail: '1800-266-6868', href: 'tel:18002666868' },
];

const suggestions = [
  'How to control leaf spot in tomato?',
  'Why is crop rotation important in farming?',
  'What management strategies can be used to control Bacterial Leaf Spot in tomato plants?',
  'How to control pests in cotton?',
];

export default function App() {
  const [tab, setTab] = useState('scan');
  const [language, setLanguage] = useState('en');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const confidence = useMemo(() => {
    if (!result?.confidence) return 0;
    return Math.round(result.confidence * 100);
  }, [result]);

  function chooseFile(event) {
    const selected = event.target.files?.[0];
    setError('');
    setResult(null);
    setFile(selected || null);
    setPreview(selected ? URL.createObjectURL(selected) : '');
  }

  async function predict() {
    if (!file) {
      setError('Please choose or capture a clear leaf photo first.');
      return;
    }
    setLoading(true);
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      const response = await fetch(`${API_BASE}/api/predict`, { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Prediction failed.');
      setResult(data);
    } catch (err) {
      setError(err.message || 'Could not connect to the prediction service.');
    } finally {
      setLoading(false);
    }
  }

  async function ask(text = question) {
    const clean = text.trim();
    if (!clean) {
      setError('Please type a farming question.');
      return;
    }
    setQuestion(clean);
    setLoading(true);
    setError('');
    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: clean, language }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Chat failed.');
      setAnswer(data);
    } catch (err) {
      setError(err.message || 'Could not connect to the farming assistant.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">SA</div>
          <div>
            <strong>Smart Agriculture AI</strong>
            <span>Fast crop help for farmers</span>
          </div>
        </div>
        <select value={language} onChange={(e) => setLanguage(e.target.value)} aria-label="Language">
          <option value="en">English</option>
          <option value="hi">हिन्दी</option>
          <option value="mr">मराठी</option>
        </select>
      </header>

      <section className="hero">
        <div>
          <p className="eyebrow">Smart Agriculture AI Assistant V2</p>
          <h1>Check your crop. Ask your question.</h1>
          <p className="hero-copy">
            Upload a leaf photo for a fast 4-class disease check, or ask a farming question and get a dataset answer.
          </p>
          <div className="hero-actions">
            <button className="primary" onClick={() => setTab('scan')}>Scan leaf</button>
            <button className="secondary" onClick={() => setTab('ask')}>Ask question</button>
          </div>
        </div>
        <div className="stats-card">
          <div><strong>99.29%</strong><span>test accuracy</span></div>
          <div><strong>4</strong><span>disease classes</span></div>
          <div><strong>16 MB</strong><span>ONNX model</span></div>
          <div><strong>99.32%</strong><span>test macro-F1</span></div>
        </div>
      </section>

      <nav className="tabs" aria-label="Main sections">
        {[
          ['scan', 'Scan Leaf'],
          ['ask', 'Farming Assistant'],
          ['help', 'Farmer Help'],
          ['about', 'Model Info'],
        ].map(([key, label]) => (
          <button key={key} className={tab === key ? 'active' : ''} onClick={() => setTab(key)}>
            {label}
          </button>
        ))}
      </nav>

      {error && <div className="alert">{error}</div>}

      {tab === 'scan' && (
        <section className="grid two">
          <article className="card">
            <h2>Upload leaf photo</h2>
            <p className="muted">Use one clear leaf, good light, and fill most of the frame.</p>
            <label className="upload-box">
              {preview ? <img src={preview} alt="Uploaded leaf preview" /> : <span>Tap to upload or capture leaf photo</span>}
              <input type="file" accept="image/*" capture="environment" onChange={chooseFile} />
            </label>
            <button className="primary full" onClick={predict} disabled={loading}>
              {loading ? 'Analyzing leaf…' : 'Detect disease'}
            </button>
          </article>

          <article className="card result-card">
            <h2>Result</h2>
            {!result && <p className="muted">Your disease result, confidence, treatment and prevention steps will appear here.</p>}
            {result && (
              <>
                <div className="result-head">
                  <div>
                    <p className="eyebrow">{result.label}</p>
                    <h3>{result.display_name}</h3>
                  </div>
                  <span className="confidence-pill">{confidence}% confident</span>
                </div>
                <div className="meter"><div style={{ width: `${confidence}%` }} /></div>
                {result.low_confidence && (
                  <p className="warning">Confidence is low. Please retake a clearer photo or consult an agriculture expert.</p>
                )}
                <h4>What to do now</h4>
                <ul>{result.treatment.map((item) => <li key={item}>{item}</li>)}</ul>
                <h4>Prevention</h4>
                <ul>{result.prevention.map((item) => <li key={item}>{item}</li>)}</ul>
                <h4>Other possibilities</h4>
                <div className="prediction-list">
                  {result.top_predictions.map((item) => (
                    <div key={item.label}>
                      <span>{item.display_name}</span>
                      <strong>{Math.round(item.confidence * 100)}%</strong>
                    </div>
                  ))}
                </div>
                <p className="muted small">Prediction time: {result.latency_ms} ms</p>
              </>
            )}
          </article>
        </section>
      )}

      {tab === 'ask' && (
        <section className="card">
          <h2>Farming Assistant</h2>
          <p className="muted">Answers come from 2,224 deduplicated Q&A records. If similarity is below 45%, the assistant will say it does not know.</p>
          <div className="chat-row">
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && ask()}
              placeholder="Example: How to control blight in tomato?"
            />
            <button className="primary" onClick={() => ask()} disabled={loading}>
              {loading ? 'Searching…' : 'Ask'}
            </button>
          </div>
          <div className="chips">
            {suggestions.map((item) => <button key={item} onClick={() => ask(item)}>{item}</button>)}
          </div>
          {answer && (
            <div className="answer-box">
              <p className="eyebrow">Matched question</p>
              <strong>{answer.matched_question || 'No close match found'}</strong>
              <p>{answer.answer}</p>
              {typeof answer.similarity === 'number' && (
                <p className="muted small">Similarity: {Math.round(answer.similarity * 100)}%</p>
              )}
            </div>
          )}
        </section>
      )}

      {tab === 'help' && (
        <section className="grid two">
          {helplines.map((item) => (
            <a className="card helpline" href={item.href} key={item.name}>
              <h2>{item.name}</h2>
              <p>{item.detail}</p>
              <span>Tap to call</span>
            </a>
          ))}
        </section>
      )}

      {tab === 'about' && (
        <section className="card">
          <h2>Model information</h2>
          <div className="info-grid">
            <div><strong>Classes</strong><span>Leaf Spot, Blight, Healthy, Virus</span></div>
            <div><strong>Training images</strong><span>13,253 training images after duplicate removal</span></div>
            <div><strong>Validation images</strong><span>1,903 validation images after duplicate removal</span></div>
            <div><strong>Test images</strong><span>3,793 test images</span></div>
            <div><strong>Architecture</strong><span>MobileNetV3-Large transfer learning</span></div>
            <div><strong>Best validation</strong><span>99.16% accuracy, 99.19% macro-F1 (epoch 16)</span></div>
            <div><strong>Final test</strong><span>99.29% accuracy, 99.32% macro-F1 on 3,793 images</span></div>
            <div><strong>Model size</strong><span>16.0 MB ONNX</span></div>
            <div><strong>Chatbot records</strong><span>2,224 deduplicated Q&A records</span></div>
            <div><strong>Chatbot search</strong><span>all-MiniLM-L6-v2 + FAISS cosine, 45% threshold</span></div>
            <div><strong>Frontend</strong><span>React + Vite</span></div>
            <div><strong>Backend</strong><span>FastAPI + ONNX Runtime + FAISS</span></div>
          </div>
          <p className="muted">
            Results are measured on the controlled leaf-image test set. Real farm photos with different backgrounds and lighting may perform lower, so low-confidence results should be checked by an agriculture expert.
          </p>
        </section>
      )}

      <footer>Built for fast, simple and practical farmer support.</footer>
    </main>
  );
}
