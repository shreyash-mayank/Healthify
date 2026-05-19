import React, { useState, useEffect } from "react";

const API_BASE = "http://localhost:5000";

export default function SymptomChecker() {
  const [phase, setPhase] = useState("INPUT"); // INPUT, QUESTIONING, RESULTS
  const [symptoms, setSymptoms] = useState("");
  const [labResults, setLabResults] = useState("");
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [result, setResult] = useState(null);
  const [initialResult, setInitialResult] = useState(null);
  const [crossCheck, setCrossCheck] = useState(null);
  const [answers, setAnswers] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [animateBars, setAnimateBars] = useState(false);

  // Trigger animations in results phase
  useEffect(() => {
    if (phase === "RESULTS") {
      setTimeout(() => setAnimateBars(true), 100);
    } else {
      setAnimateBars(false);
    }
  }, [phase]);

  // --- Handlers ---
  const handleImageSelect = (file) => {
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) {
      setError("File exceeds 5MB size limit.");
      return;
    }
    setError(null);
    setImageFile(file);
    setImagePreview(URL.createObjectURL(file));
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file) handleImageSelect(file);
  };

  const handleAnalyse = async () => {
    setLoading(true);
    setError(null);
    try {
      const hasImage = !!imageFile;
      const hasText = symptoms.trim().length > 0 || labResults.trim().length > 0;

      if (hasImage) {
        const fd = new FormData();
        fd.append("image", imageFile);
        if (hasText) {
          fd.append("symptoms", symptoms);
          fd.append("lab", labResults);
        }
        const res = await fetch(`${API_BASE}/predict/image`, {
          method: "POST",
          body: fd,
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        setResult(data);
        setPhase("RESULTS");
      } else if (hasText) {
        const res = await fetch(`${API_BASE}/predict/with-crosscheck`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ symptoms: (symptoms + " " + labResults).trim() }),
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        if (data.cross_check?.should_ask) {
          setInitialResult(data);
          setCrossCheck(data.cross_check);
          setPhase("QUESTIONING");
        } else {
          setResult({ mode: "text_only", ...data });
          setPhase("RESULTS");
        }
      }
    } catch (err) {
      setError(err.message || "Failed to connect to the analysis engine.");
    } finally {
      setLoading(false);
    }
  };

  const handleRefine = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/predict/refine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          original_symptoms: initialResult.original_symptoms,
          answers: answers,
          top3: initialResult.top3,
        }),
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      setResult({ mode: "text_only", ...data });
      setPhase("RESULTS");
    } catch (err) {
      setError("Failed to refine result. " + err.message);
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setPhase("INPUT");
    setSymptoms("");
    setLabResults("");
    setImageFile(null);
    setImagePreview(null);
    setResult(null);
    setInitialResult(null);
    setCrossCheck(null);
    setAnswers({});
    setError(null);
    setLoading(false);
  };

  // --- UI Helpers ---
  const getConfColor = (score) => {
    if (score >= 0.7) return "#22c55e"; // green
    if (score >= 0.4) return "#f59e0b"; // orange
    return "#ef4444"; // red
  };
  const getConfLabel = (score) => {
    if (score >= 0.7) return "High";
    if (score >= 0.4) return "Medium";
    return "Low";
  };
  const getBadgeColor = (cat) => {
    const c = (cat || "").toLowerCase();
    if (c.includes("respiratory")) return "#3b82f6";
    if (c.includes("neurological")) return "#a855f7";
    if (c.includes("vector")) return "#f97316";
    return "#64748b";
  };

  const isAnalyseDisabled = loading || (!symptoms.trim() && !labResults.trim() && !imageFile);
  const allQuestionsAnswered = crossCheck ? Object.keys(answers).length === (crossCheck.questions?.length || 0) : false;

  return (
    <div style={{ backgroundColor: "#F0F0F0", minHeight: "100vh", fontFamily: "system-ui, sans-serif", paddingBottom: "40px" }}>
      
      {/* NAVBAR */}
      <div style={{ backgroundColor: "#2E7D74", padding: "16px 24px", borderBottomLeftRadius: "16px", borderBottomRightRadius: "16px" }}>
        <div style={{ color: "white", fontWeight: "bold", fontSize: "20px" }}>Healthfy</div>
      </div>

      <div style={{ maxWidth: "900px", margin: "0 auto", padding: "0 20px" }}>
        
        {/* PHASE 1: INPUT */}
        {phase === "INPUT" && (
          <div style={{ animation: "fadeIn 0.3s ease-out" }}>
            <div style={{ textAlign: "center", marginTop: "48px", marginBottom: "32px" }}>
              <h1 style={{ fontSize: "36px", margin: 0 }}>
                <span style={{ color: "#2E7D74", fontWeight: 600 }}>Smarter health</span> <br/>
                <span style={{ color: "#1A1A1A", fontWeight: 600 }}>starts with understanding</span>
              </h1>
              <p style={{ color: "#6B7280", fontSize: "14px", marginTop: "8px" }}>Advanced Clinical Diagnostic Interface (v5.0)</p>
            </div>

            <div style={{ backgroundColor: "#3D8B82", borderRadius: "24px", padding: "40px" }}>
              <h2 style={{ color: "white", textAlign: "center", fontWeight: "bold", margin: "0 0 32px 0" }}>Symptom Entry</h2>
              
              <div style={{ marginBottom: "20px" }}>
                <label style={{ color: "white", fontWeight: "bold", fontSize: "14px", display: "block", marginBottom: "8px" }}>🩺 Describe Your Symptoms</label>
                <textarea
                  value={symptoms}
                  onChange={(e) => setSymptoms(e.target.value)}
                  placeholder="High fever, joint pain, headache, rash..."
                  style={{ width: "100%", height: "110px", borderRadius: "16px", padding: "16px", border: "none", boxSizing: "border-box", fontSize: "15px" }}
                />
              </div>

              <div style={{ marginBottom: "20px" }}>
                <label style={{ color: "white", fontWeight: "bold", fontSize: "14px", display: "block", marginBottom: "8px" }}>🔬 Lab Results & Clinical Markers</label>
                <textarea
                  value={labResults}
                  onChange={(e) => setLabResults(e.target.value)}
                  placeholder="NS1 positive, Platelet 42000, WBC 3200..."
                  style={{ width: "100%", height: "90px", borderRadius: "16px", padding: "16px", border: "none", boxSizing: "border-box", fontSize: "15px" }}
                />
              </div>

              <div style={{ marginBottom: "24px" }}>
                <label style={{ color: "white", fontWeight: "bold", fontSize: "14px", display: "block", marginBottom: "8px" }}>🫁 Upload Chest X-Ray (Optional)</label>
                <div
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={handleDrop}
                  onClick={() => document.getElementById("file-input").click()}
                  style={{
                    height: "140px",
                    backgroundColor: "rgba(255,255,255,0.1)",
                    border: "2px dashed rgba(255,255,255,0.4)",
                    borderRadius: "16px",
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    cursor: "pointer",
                    transition: "background-color 0.2s"
                  }}
                  onMouseOver={(e) => e.currentTarget.style.backgroundColor = "rgba(255,255,255,0.18)"}
                  onMouseOut={(e) => e.currentTarget.style.backgroundColor = "rgba(255,255,255,0.1)"}
                >
                  <input id="file-input" type="file" accept="image/jpeg,image/png,image/webp" style={{ display: "none" }} onChange={(e) => handleImageSelect(e.target.files[0])} />
                  
                  {imagePreview ? (
                    <div style={{ textAlign: "center", position: "relative" }}>
                      <img src={imagePreview} style={{ maxHeight: "120px", borderRadius: "8px" }} alt="preview" />
                      <button 
                        onClick={(e) => { e.stopPropagation(); setImageFile(null); setImagePreview(null); }}
                        style={{ position: "absolute", top: "-10px", right: "-10px", backgroundColor: "#ef4444", color: "white", border: "none", borderRadius: "50%", width: "24px", height: "24px", cursor: "pointer", fontSize: "12px", display: "flex", alignItems: "center", justifyContent: "center" }}
                      >✕</button>
                      <div style={{ color: "white", fontSize: "12px", marginTop: "4px" }}>{imageFile.name} · {(imageFile.size/1024/1024).toFixed(1)} MB</div>
                    </div>
                  ) : (
                    <div style={{ textAlign: "center" }}>
                      <div style={{ fontSize: "32px", marginBottom: "8px" }}>🫁</div>
                      <div style={{ color: "white", fontSize: "16px", fontWeight: 500 }}>Drag & drop or click to upload</div>
                      <div style={{ color: "white", opacity: 0.65, fontSize: "12px", marginTop: "4px" }}>JPG / PNG / WEBP · Max 5MB</div>
                    </div>
                  )}
                </div>
                {error && <div style={{ color: "#ef4444", fontSize: "14px", marginTop: "8px" }}>{error}</div>}
              </div>

              <button
                onClick={handleAnalyse}
                disabled={isAnalyseDisabled}
                style={{
                  width: "100%", height: "52px", backgroundColor: "white", color: "#2E7D74", border: "none", borderRadius: "12px",
                  fontWeight: "bold", fontSize: "16px", cursor: isAnalyseDisabled ? "not-allowed" : "pointer",
                  opacity: isAnalyseDisabled ? 0.6 : 1, transition: "0.2s"
                }}
              >
                {loading ? <span style={{ display:"flex", alignItems:"center", justifyContent:"center", gap:"8px" }}><div style={{width:"16px", height:"16px", border:"3px solid rgba(46,125,116,0.3)", borderRadius:"50%", borderTopColor:"#2E7D74", animation:"spin 1s linear infinite"}}></div>Analysing...</span> : "Analyse Symptoms"}
              </button>
            </div>
          </div>
        )}

        {/* PHASE 2: QUESTIONING */}
        {phase === "QUESTIONING" && crossCheck && (
          <div style={{ backgroundColor: "#FFFBEB", borderLeft: "4px solid #f59e0b", borderRadius: "16px", padding: "24px", marginTop: "40px", animation: "fadeIn 0.3s ease-out" }}>
            <h2 style={{ color: "#1A1A1A", fontSize: "20px", marginTop: 0, marginBottom: "8px" }}>🤔 A few quick questions to be sure...</h2>
            <p style={{ color: "#6B7280", fontStyle: "italic", fontSize: "13px", marginTop: 0, marginBottom: "20px" }}>{crossCheck.reason}</p>
            
            {crossCheck.confused_pair && crossCheck.confused_pair.length === 2 && (
               <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "24px" }}>
                 <span style={{ backgroundColor: "#f97316", color: "white", padding: "4px 12px", borderRadius: "20px", fontSize: "12px", fontWeight: "bold" }}>{crossCheck.confused_pair[0]}</span>
                 <span style={{ color: "#6B7280", fontSize: "12px" }}>vs</span>
                 <span style={{ backgroundColor: "#a855f7", color: "white", padding: "4px 12px", borderRadius: "20px", fontSize: "12px", fontWeight: "bold" }}>{crossCheck.confused_pair[1]}</span>
               </div>
            )}

            {error && <div style={{ color: "#ef4444", fontSize: "14px", marginBottom: "16px", padding: "12px", backgroundColor: "rgba(239,68,68,0.1)", borderRadius: "8px" }}>{error}</div>}

            {crossCheck.questions?.map((q, idx) => (
              <div key={idx} style={{ marginBottom: "24px" }}>
                <div style={{ fontWeight: "bold", color: "#1A1A1A", marginBottom: "12px" }}>{q.question || q}</div>
                <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                  {(q.options || ["Yes", "No", "Not sure"]).map((opt, oIdx) => {
                    const optId = typeof opt === "string" ? opt : opt.id;
                    const optText = typeof opt === "string" ? opt : opt.text;
                    const isSelected = answers[q.id || q] === optId;
                    return (
                      <div key={oIdx}>
                        <button
                          onClick={() => setAnswers({...answers, [q.id || q]: optId})}
                          style={{
                            width: "100%", padding: "12px 16px", textAlign: "left", borderRadius: "10px", fontSize: "14px", cursor: "pointer", transition: "0.2s",
                            backgroundColor: isSelected ? "#2E7D74" : "white",
                            color: isSelected ? "white" : "#1A1A1A",
                            border: isSelected ? "1px solid #2E7D74" : "1px solid #d1d5db"
                          }}
                        >
                          {optText}
                        </button>
                        {isSelected && typeof opt === "object" && opt.hint && (
                           <div style={{ fontSize: "12px", color: "#6B7280", fontStyle: "italic", marginTop: "4px", paddingLeft: "12px", animation: "fadeIn 0.2s" }}>💡 {opt.hint}</div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}

            <button
              onClick={handleRefine}
              disabled={loading || !allQuestionsAnswered}
              style={{
                width: "100%", padding: "14px", backgroundColor: "#2E7D74", color: "white", border: "none", borderRadius: "10px",
                fontWeight: "bold", fontSize: "15px", cursor: (loading || !allQuestionsAnswered) ? "not-allowed" : "pointer",
                opacity: (loading || !allQuestionsAnswered) ? 0.6 : 1, transition: "0.2s", marginBottom: "16px"
              }}
            >
              {loading ? "Refining..." : "Confirm & Get Result"}
            </button>
            <div style={{ textAlign: "center" }}>
              <button 
                onClick={() => { setResult({ mode: "text_only", ...initialResult }); setPhase("RESULTS"); }}
                style={{ background: "none", border: "none", color: "#6B7280", fontSize: "13px", textDecoration: "underline", cursor: "pointer" }}
              >Skip & Use Initial Result</button>
            </div>
          </div>
        )}

        {/* PHASE 3: RESULTS */}
        {phase === "RESULTS" && result && (
          <div style={{ marginTop: "32px", animation: "fadeIn 0.3s ease-out" }}>
            
            {/* COMBINED BANNER */}
            {result.mode === "image+text" && (
              <div style={{ background: "linear-gradient(135deg,#2E7D74,#3D8B82)", color: "white", borderRadius: "12px", padding: "16px 20px", marginBottom: "16px" }}>
                <div style={{ fontWeight: "bold", fontSize: "16px", marginBottom: "4px" }}>🤖 Combined AI Assessment</div>
                <div style={{ fontSize: "14px", opacity: 0.9, marginBottom: "10px" }}>{result.combined_summary}</div>
                {result.combined_summary?.toLowerCase().includes("agree") ? 
                  <span style={{ color: "#22c55e", fontSize: "12px", fontWeight: "bold", backgroundColor: "white", padding: "2px 8px", borderRadius: "4px" }}>✅ Both analyses agree</span> : 
                  <span style={{ color: "#f59e0b", fontSize: "12px", fontWeight: "bold", backgroundColor: "white", padding: "2px 8px", borderRadius: "4px" }}>ℹ️ Results differ — see a doctor</span>
                }
              </div>
            )}

            {/* TEXT RESULT CARD */}
            {(result.mode === "text_only" || result.mode === "image+text") && result.text_prediction && (
              <div style={{ backgroundColor: "#3D8B82", borderRadius: "24px", padding: "32px", color: "white", marginBottom: "16px" }}>
                <div style={{ fontSize: "12px", fontWeight: "bold", opacity: 0.8, marginBottom: "8px", textTransform: "uppercase" }}>Symptom Analysis</div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "20px" }}>
                  <div>
                    <div style={{ fontSize: "32px", fontWeight: "bold", color: "white" }}>{result.text_prediction.display || result.text_prediction.disease}</div>
                    <span style={{ display: "inline-block", marginTop: "8px", backgroundColor: getBadgeColor(result.text_prediction.category), color: "white", padding: "4px 12px", borderRadius: "20px", fontSize: "12px", fontWeight: "bold" }}>
                      {result.text_prediction.category || "Unknown"}
                    </span>
                  </div>
                </div>

                <div style={{ marginBottom: "24px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "14px", marginBottom: "6px" }}>
                    <span>Confidence</span>
                    <span style={{ fontWeight: "bold" }}>{(result.text_prediction.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <div style={{ height: "8px", backgroundColor: "rgba(255,255,255,0.2)", borderRadius: "10px", overflow: "hidden" }}>
                    <div style={{ height: "100%", backgroundColor: getConfColor(result.text_prediction.confidence), width: animateBars ? `${result.text_prediction.confidence * 100}%` : "0%", transition: "width 1s cubic-bezier(0.16, 1, 0.3, 1)" }}></div>
                  </div>
                </div>

                <div style={{ fontSize: "14px", fontWeight: "bold", marginBottom: "8px", opacity: 0.9 }}>Differential Diagnosis</div>
                <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                  {result.text_prediction.top3?.filter(t => t.disease !== result.text_prediction.disease).map((t, i) => (
                    <div key={i} style={{ backgroundColor: "rgba(255,255,255,0.1)", padding: "10px 16px", borderRadius: "10px", display: "flex", justifyContent: "space-between", fontSize: "14px" }}>
                      <span>{t.display || t.disease}</span>
                      <span style={{ fontWeight: "bold" }}>{(t.confidence * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* X-RAY RESULT CARD */}
            {result.image_analysis && (result.mode === "image_only" || result.mode === "image+text") && (
              <div style={{ backgroundColor: "white", borderLeft: "5px solid #2E7D74", borderRadius: "16px", padding: "24px", marginBottom: "16px", boxShadow: "0 4px 6px rgba(0,0,0,0.05)" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "12px" }}>
                  <div style={{ fontWeight: "bold", fontSize: "16px", color: "#1A1A1A" }}>🫁 X-Ray Analysis Result</div>
                  <div style={{ backgroundColor: "#F3F4F6", color: "#6B7280", padding: "4px 10px", borderRadius: "20px", fontSize: "12px", fontWeight: "bold" }}>Chest X-Ray</div>
                </div>
                
                <div style={{ marginBottom: "20px" }}>
                  {result.image_analysis.source === "local_densenet121" && <span style={{ backgroundColor: "#14b8a6", color: "white", padding: "4px 10px", borderRadius: "6px", fontSize: "12px", fontWeight:"bold" }}>🤖 DenseNet-121 Model</span>}
                  {result.image_analysis.source === "claude_vision_api" && <span style={{ backgroundColor: "#a855f7", color: "white", padding: "4px 10px", borderRadius: "6px", fontSize: "12px", fontWeight:"bold" }}>🔮 Claude Vision AI</span>}
                  {(result.image_analysis.source === "offline" || result.image_analysis.source === "error") && <span style={{ backgroundColor: "#ef4444", color: "white", padding: "4px 10px", borderRadius: "6px", fontSize: "12px", fontWeight:"bold" }}>⚠️ Offline</span>}
                </div>

                <div style={{ textAlign: "center", marginTop: "20px" }}>
                  <div style={{ fontSize: "28px", fontWeight: "bold", color: "#2E7D74", marginBottom: "8px" }}>{result.image_analysis.disease_display || result.image_analysis.likely_disease}</div>
                  <span style={{ backgroundColor: "#3b82f6", color: "white", padding: "4px 12px", borderRadius: "20px", fontSize: "12px", fontWeight: "bold" }}>Respiratory</span>
                </div>

                <div style={{ marginTop: "24px", marginBottom: "24px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "14px", marginBottom: "6px" }}>
                    <span style={{ fontWeight: "bold", color: "#1A1A1A" }}>Confidence</span>
                    <span style={{ fontWeight: "bold", color: getConfColor(result.image_analysis.confidence_score) }}>{(result.image_analysis.confidence_score * 100).toFixed(0)}% <span style={{ backgroundColor: getConfColor(result.image_analysis.confidence_score), color: "white", padding: "2px 6px", borderRadius: "4px", fontSize: "10px", marginLeft: "4px" }}>{getConfLabel(result.image_analysis.confidence_score).toUpperCase()}</span></span>
                  </div>
                  <div style={{ height: "8px", backgroundColor: "#F3F4F6", borderRadius: "10px", overflow: "hidden" }}>
                    <div style={{ height: "100%", backgroundColor: getConfColor(result.image_analysis.confidence_score), width: animateBars ? `${result.image_analysis.confidence_score * 100}%` : "0%", transition: "width 1s cubic-bezier(0.16, 1, 0.3, 1)" }}></div>
                  </div>
                </div>

                {result.image_analysis.top3?.length > 0 && (
                  <div style={{ display: "flex", gap: "8px", overflowX: "auto", paddingBottom: "8px", marginBottom: "20px" }}>
                    {result.image_analysis.top3.map((t, idx) => (
                      <div key={idx} style={{ flex: "0 0 auto", minWidth: "140px", backgroundColor: "#F9FAFB", padding: "12px", borderRadius: "8px", borderLeft: `4px solid ${getConfColor(t.confidence)}` }}>
                        <div style={{ fontSize: "13px", fontWeight: "bold", color: "#1A1A1A", marginBottom: "4px", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{t.display || t.disease}</div>
                        <div style={{ fontSize: "14px", fontWeight: "bold", color: getConfColor(t.confidence) }}>{(t.confidence * 100).toFixed(1)}%</div>
                      </div>
                    ))}
                  </div>
                )}

                {result.image_analysis.findings && (
                  <div style={{ marginBottom: "16px" }}>
                    <div style={{ fontSize: "14px", fontWeight: "bold", color: "#1A1A1A", marginBottom: "6px" }}>📋 Radiological Findings</div>
                    <div style={{ backgroundColor: "#F9FAFB", borderRadius: "8px", padding: "12px", fontSize: "13px", color: "#6B7280", lineHeight: 1.5, textAlign: "left", fontFamily: "monospace" }}>
                      {result.image_analysis.findings}
                    </div>
                  </div>
                )}

                {result.image_analysis.recommendations && (
                  <div>
                    <div style={{ fontSize: "14px", fontWeight: "bold", color: "#1A1A1A", marginBottom: "6px" }}>✅ Next Steps</div>
                    <div style={{ backgroundColor: "#F0FDF4", border: "1px solid #BBF7D0", borderRadius: "8px", padding: "12px", fontSize: "14px", color: "#166534", lineHeight: 1.6 }}>
                      {result.image_analysis.recommendations.split('\n').filter(Boolean).map((line, i) => <div key={i}>{line}</div>)}
                    </div>
                  </div>
                )}

                <div style={{ fontSize: "12px", fontStyle: "italic", color: "#9CA3AF", textAlign: "center", marginTop: "16px" }}>
                  {result.image_analysis.disclaimer || "AI screening only. Not a medical diagnosis."}
                </div>
              </div>
            )}

            <button
              onClick={reset}
              style={{
                width: "100%", height: "44px", backgroundColor: "transparent", color: "#2E7D74", border: "2px solid #2E7D74",
                borderRadius: "12px", fontWeight: "bold", fontSize: "15px", cursor: "pointer", marginTop: "24px"
              }}
            >
              ↩ Start New Analysis
            </button>
          </div>
        )}
      </div>

      <style>{`
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(10px); }
          to { opacity: 1; transform: translateY(0); }
        }
        @keyframes spin {
          to { transform: rotate(360deg); }
        }
        * { box-sizing: border-box; }
        textarea:focus { outline: 2px solid #A7F3D0; }
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 4px; }
      `}</style>
    </div>
  );
}
