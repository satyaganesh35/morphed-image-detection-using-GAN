import React, { useState, useRef } from 'react';
import { Upload, ShieldCheck, ShieldAlert, ScanLine, Loader2, XCircle } from 'lucide-react';

const API_URL = "http://localhost:8000/predict"; // Adjust if your API runs elsewhere

function App() {
  const [files, setFiles] = useState<any>([]);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef:any = useRef(null);

  // Handle File Selection
  const handleFiles = (filesList:any) => {
    const validFiles = Array.from(filesList).filter((file:any) => file.type.startsWith('image/'));
    if (validFiles.length !== filesList.length) {
      setError("Some files were not images and were skipped.");
    }
    
    // Create preview URLs
    const newFiles = validFiles.map((file:any) => ({
      file,
      preview: URL.createObjectURL(file),
      id: Math.random().toString(36).substr(2, 9)
    }));
    
    setFiles((prev:any) => [...prev, ...newFiles]);
    setResults([]); // Clear previous results
    setError(null);
  };

  // Drag & Drop Handlers
  const handleDrag = (e:any) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e:any) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFiles(e.dataTransfer.files);
    }
  };

  // Remove File
  const removeFile = (id:number) => {
    setFiles(files.filter((f:any) => f.id !== id));
  };

  // Upload to API
  const uploadFiles = async () => {
    if (files.length === 0) return;
    
    setLoading(true);
    setError(null);
    setResults([]);

    const formData = new FormData();
    files.forEach((f:any) => formData.append('files', f.file));

    try {
      const response = await fetch(API_URL, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) throw new Error("Failed to connect to the server.");

      const data = await response.json();
      setResults(data);
    } catch (err:any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen w-full flex flex-col items-center justify-start p-6 md:p-12 bg-zinc-950 relative overflow-hidden">
      
      {/* Background Ambient Effects */}
      <div className="absolute top-0 left-1/4 w-96 h-96 bg-indigo-600/20 rounded-full blur-[128px] -z-10"></div>
      <div className="absolute bottom-0 right-1/4 w-96 h-96 bg-purple-600/10 rounded-full blur-[128px] -z-10"></div>

      {/* Header */}
      <div className="text-center mb-12 animate-fade-in-down">
        <div className="flex items-center justify-center gap-3 mb-4">
          <ScanLine className="w-10 h-10 text-indigo-500" />
          <h1 className="text-4xl md:text-5xl font-bold tracking-tight bg-gradient-to-r from-white via-zinc-200 to-zinc-400 bg-clip-text text-transparent">
            Morphing Detector
          </h1>
        </div>
        <p className="text-zinc-400 max-w-xl mx-auto text-lg">
          Advanced AI system to detect facial morphing attacks with precision.
        </p>
      </div>

      {/* Main Container */}
      <div className="w-full max-w-5xl grid grid-cols-1 gap-8">
        
        {/* Upload Zone */}
        <div 
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          className={`relative border-2 border-dashed rounded-2xl p-10 transition-all duration-300 cursor-pointer 
            ${dragActive 
              ? 'border-indigo-500 bg-indigo-500/10 scale-[1.02]' 
              : 'border-zinc-800 bg-zinc-900/50 hover:border-zinc-600 hover:bg-zinc-900/80'}`}
          onClick={() => inputRef.current.click()}
        >
          <input 
            ref={inputRef} 
            type="file" 
            multiple 
            accept="image/*" 
            onChange={(e) => handleFiles(e.target.files)} 
            className="hidden" 
          />
          
          <div className="flex flex-col items-center justify-center text-center space-y-4">
            <div className={`p-4 rounded-full bg-zinc-800 transition-all ${dragActive ? 'bg-indigo-600 scale-110' : ''}`}>
              <Upload className="w-8 h-8 text-zinc-300" />
            </div>
            <div>
              <h3 className="text-xl font-semibold text-white">Drop your images here</h3>
              <p className="text-zinc-500 text-sm mt-1">or click to browse (JPG, PNG)</p>
            </div>
          </div>
        </div>

        {/* Selected Files Preview */}
        {files.length > 0 && (
          <div className="bg-zinc-900/50 backdrop-blur-sm border border-zinc-800 rounded-xl p-6 transition-opacity duration-500">
            <div className="flex justify-between items-center mb-4">
              <h3 className="text-lg font-medium text-zinc-300">Selected Files ({files.length})</h3>
              <button 
                onClick={() => { setFiles([]); setResults([]); }}
                className="text-xs text-zinc-500 hover:text-red-400 transition"
              >
                Clear All
              </button>
            </div>
            
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
              {files.map((f:any) => (
                <div key={f.id} className="group relative aspect-square rounded-lg overflow-hidden bg-zinc-800 border border-zinc-700">
                  <img src={f.preview} alt="preview" className="w-full h-full object-cover transition-transform duration-300 group-hover:scale-110" />
                  <button 
                    onClick={(e) => { e.stopPropagation(); removeFile(f.id); }} 
                    className="absolute top-1 right-1 bg-zinc-900/80 text-red-400 rounded-full p-1 opacity-0 group-hover:opacity-100 transition-opacity"
                  >
                    <XCircle className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>

            <button 
              onClick={uploadFiles}
              disabled={loading}
              className="mt-6 w-full py-3 px-6 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white font-semibold transition-all duration-300 flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed shadow-lg shadow-indigo-600/20"
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <ShieldCheck className="w-5 h-5" />
                  Analyze Images
                </>
              )}
            </button>
          </div>
        )}

        {/* Error Message */}
        {error && (
          <div className="bg-red-900/20 border border-red-800 text-red-400 px-6 py-4 rounded-xl text-center">
            {error}
          </div>
        )}

        {/* Results Section */}
        {results.length > 0 && (
          <div className="space-y-6">
            <h3 className="text-xl font-semibold text-white flex items-center gap-2">
              <span>Analysis Report</span>
              <div className="h-px flex-grow bg-gradient-to-r from-zinc-800 to-transparent"></div>
            </h3>
            
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {results.map((res:any, idx:number) => (
                <div 
                  key={idx} 
                  className={`relative overflow-hidden rounded-xl border backdrop-blur-sm transition-all duration-500 animate-in fade-in slide-in-from-bottom-4
                    ${res.prediction === 'MORPHED' 
                      ? 'bg-red-950/30 border-red-800/50' 
                      : 'bg-emerald-950/30 border-emerald-800/50'
                    }`}
                >
                  {/* Status Indicator Strip */}
                  <div className={`absolute top-0 left-0 w-1.5 h-full ${res.prediction === 'MORPHED' ? 'bg-red-500' : 'bg-emerald-500'}`}></div>
                  
                  <div className="flex p-4 gap-4">
                    <div className="relative w-20 h-20 rounded-lg overflow-hidden border border-zinc-700 flex-shrink-0">
                      <img 
                        src={files.find((f:any) => f.file.name === res.filename)?.preview} 
                        alt={res.filename} 
                        className="w-full h-full object-cover" 
                      />
                    </div>
                    
                    <div className="flex-grow">
                      <h4 className="text-sm font-medium text-zinc-300 truncate mb-2">{res.filename}</h4>
                      
                      <div className="flex items-center gap-2 mb-2">
                        {res.prediction === 'MORPHED' ? (
                          <>
                            <ShieldAlert className="w-5 h-5 text-red-400" />
                            <span className="font-bold text-red-400">Morphed Detected</span>
                          </>
                        ) : (
                          <>
                            <ShieldCheck className="w-5 h-5 text-emerald-400" />
                            <span className="font-bold text-emerald-400">Authentic</span>
                          </>
                        )}
                      </div>
                      
                      <div className="w-full bg-zinc-900 rounded-full h-2 mt-2">
                        <div 
                          className={`h-2 rounded-full transition-all duration-1000 ease-out ${res.prediction === 'MORPHED' ? 'bg-red-500' : 'bg-emerald-500'}`}
                          style={{ width: `${Math.round(res.confidence * 100)}%` }}
                        ></div>
                      </div>
                      <div className="flex justify-between mt-1">
                        <span className="text-xs text-zinc-500">Confidence</span>
                        <span className="text-xs text-zinc-300 font-mono">{Math.round(res.confidence * 100)}%</span>
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
      
      {/* Footer */}
      <footer className="mt-12 text-zinc-600 text-xs">
        Powered by ResNet18 Architecture
      </footer>
    </div>
  );
}

export default App;