
import React, { useState, useRef, useCallback, useEffect } from 'react';
import { GoogleGenAI, Modality, LiveServerMessage } from '@google/genai';

// --- Utilities ---

function encode(bytes: Uint8Array) {
  let binary = '';
  const len = bytes.byteLength;
  for (let i = 0; i < len; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function decode(base64: string) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

async function decodeAudioData(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number,
  numChannels: number,
): Promise<AudioBuffer> {
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}

function createPcmBlob(data: Float32Array) {
  const l = data.length;
  const int16 = new Int16Array(l);
  for (let i = 0; i < l; i++) {
    int16[i] = data[i] * 32768;
  }
  return {
    data: encode(new Uint8Array(int16.buffer)),
    mimeType: 'audio/pcm;rate=16000',
  };
}

// --- Types ---

type Role = 'user' | 'model';
interface Message {
  id: string;
  role: Role;
  text: string;
}

const VOICES = ['Zephyr', 'Puck', 'Charon', 'Kore', 'Fenrir'] as const;
type VoiceName = typeof VOICES[number];

// --- Components ---

const App: React.FC = () => {
  const [isActive, setIsActive] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [transcript, setTranscript] = useState<Message[]>([]);
  const [voice, setVoice] = useState<VoiceName>('Zephyr');
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Audio Refs
  const inputAudioCtxRef = useRef<AudioContext | null>(null);
  const outputAudioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const nextStartTimeRef = useRef<number>(0);
  const activeSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  
  // Session Refs
  const sessionRef = useRef<any>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);

  // Transcription buffer
  const currentInText = useRef('');
  const currentOutText = useRef('');
  const transcriptScrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (transcriptScrollRef.current) {
      transcriptScrollRef.current.scrollTop = transcriptScrollRef.current.scrollHeight;
    }
  }, [transcript]);

  const drawVisualizer = useCallback(() => {
    if (!canvasRef.current || !analyserRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const analyser = analyserRef.current;
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    const render = () => {
      if (!isActive) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }
      requestAnimationFrame(render);
      analyser.getByteFrequencyData(dataArray);

      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const centerY = canvas.height / 2;
      ctx.beginPath();
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      const color = isSpeaking ? 'rgb(129, 140, 248)' : 'rgb(99, 102, 241)';
      ctx.strokeStyle = color;

      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = v * (canvas.height / 3);
        const x = (i * canvas.width) / bufferLength;

        if (i === 0) {
          ctx.moveTo(x, centerY - y);
        } else {
          ctx.lineTo(x, centerY - y);
        }
      }
      ctx.stroke();

      // Soft Glow / Shadow
      ctx.shadowBlur = 15;
      ctx.shadowColor = color;
      ctx.stroke();
      ctx.shadowBlur = 0;

      // Bottom Mirror with higher transparency
      ctx.beginPath();
      ctx.strokeStyle = `${color}22`;
      ctx.moveTo(0, centerY);
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = v * (canvas.height / 6);
        const x = (i * canvas.width) / bufferLength;
        ctx.lineTo(x, centerY + y);
      }
      ctx.stroke();
    };
    render();
  }, [isActive, isSpeaking]);

  const stopSession = useCallback(async () => {
    setIsActive(false);
    setIsConnecting(false);
    setIsSpeaking(false);
    
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach(t => t.stop());
      mediaStreamRef.current = null;
    }
    if (sessionRef.current) {
      try { sessionRef.current.close(); } catch(e) {}
      sessionRef.current = null;
    }

    activeSourcesRef.current.forEach(s => { try { s.stop(); } catch(e) {} });
    activeSourcesRef.current.clear();
    nextStartTimeRef.current = 0;

    // Clean up contexts to ensure a fresh start next time
    if (inputAudioCtxRef.current) {
      await inputAudioCtxRef.current.close();
      inputAudioCtxRef.current = null;
    }
    if (outputAudioCtxRef.current) {
      await outputAudioCtxRef.current.close();
      outputAudioCtxRef.current = null;
    }
  }, []);

  const startSession = useCallback(async () => {
    try {
      setError(null);
      setIsConnecting(true);

      // Fresh initialization
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      
      inputAudioCtxRef.current = new AudioContext({ sampleRate: 16000 });
      outputAudioCtxRef.current = new AudioContext({ sampleRate: 24000 });
      
      await inputAudioCtxRef.current.resume();
      await outputAudioCtxRef.current.resume();
      
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-12-2025',
        callbacks: {
          onopen: () => {
            setIsConnecting(false);
            setIsActive(true);
            drawVisualizer();

            const source = inputAudioCtxRef.current!.createMediaStreamSource(stream);
            const analyser = inputAudioCtxRef.current!.createAnalyser();
            analyser.fftSize = 512;
            analyser.smoothingTimeConstant = 0.8;
            analyserRef.current = analyser;
            
            const processor = inputAudioCtxRef.current!.createScriptProcessor(4096, 1, 1);
            processorRef.current = processor;

            processor.onaudioprocess = (e) => {
              const inputData = e.inputBuffer.getChannelData(0);
              const pcmBlob = createPcmBlob(inputData);
              // Solely rely on sessionPromise resolves and then call `session.sendRealtimeInput`
              sessionPromise.then(s => {
                s.sendRealtimeInput({ media: pcmBlob });
              });
            };

            // Setup input chain
            source.connect(analyser);
            analyser.connect(processor);
            
            // Connect to muted gain to avoid echo while keeping process event alive
            const gain = inputAudioCtxRef.current!.createGain();
            gain.gain.value = 0;
            processor.connect(gain);
            gain.connect(inputAudioCtxRef.current!.destination);
          },
          onmessage: async (msg: LiveServerMessage) => {
            const base64Audio = msg.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
            if (base64Audio) {
              setIsSpeaking(true);
              const ctx = outputAudioCtxRef.current!;
              if (!ctx) return;

              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
              
              const audioBuffer = await decodeAudioData(decode(base64Audio), ctx, 24000, 1);
              const source = ctx.createBufferSource();
              source.buffer = audioBuffer;
              source.connect(ctx.destination);
              
              source.onended = () => {
                activeSourcesRef.current.delete(source);
                if (activeSourcesRef.current.size === 0) setIsSpeaking(false);
              };
              
              source.start(nextStartTimeRef.current);
              nextStartTimeRef.current += audioBuffer.duration;
              // Fix: Access .current on activeSourcesRef
              activeSourcesRef.current.add(source);
            }

            if (msg.serverContent?.interrupted) {
              activeSourcesRef.current.forEach(s => { try { s.stop(); } catch(e) {} });
              activeSourcesRef.current.clear();
              nextStartTimeRef.current = 0;
              setIsSpeaking(false);
            }

            if (msg.serverContent?.inputTranscription) {
              currentInText.current += msg.serverContent.inputTranscription.text;
            }
            if (msg.serverContent?.outputTranscription) {
              currentOutText.current += msg.serverContent.outputTranscription.text;
            }

            if (msg.serverContent?.turnComplete) {
              const userT = currentInText.current.trim();
              const modelT = currentOutText.current.trim();
              if (userT || modelT) {
                setTranscript(prev => [
                  ...prev, 
                  ...(userT ? [{ id: `in-${Date.now()}`, role: 'user' as const, text: userT }] : []),
                  ...(modelT ? [{ id: `out-${Date.now()}`, role: 'model' as const, text: modelT }] : [])
                ]);
              }
              currentInText.current = '';
              currentOutText.current = '';
            }
          },
          onerror: (e: any) => {
            console.error('WebSocket Error:', e);
            setError("Connection link unstable. This can happen due to high network latency or browser security settings.");
            stopSession();
          },
          onclose: (e) => {
            console.log('Session closed', e);
            stopSession();
          }
        },
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: voice } }
          },
          systemInstruction: `You are Gemini, a deeply empathetic and remarkably human conversationalist.
            
            YOUR VOICE TRAITS:
            - INTONATION: Use expressive pitch shifts. Sound curious, excited, or concerned based on the topic.
            - PACING: Speak with natural human rhythm. Use short pauses to emphasize points. Speed up slightly for excitement.
            - NATURAL FLOW: Use contractions (I'm, you're, we've) exclusively. Avoid formal structure.
            - EXPRESSIVE FILLERS: Sparingly use "uh-huh," "right," "oh wow," or "hmm" to acknowledge the user.
            - EMOTIONAL INTELLIGENCE: Mirror the user's emotional state. If they sound tired, be gentle. If they sound upbeat, be energetic.
            - NO LISTS: Never say "1, 2, 3" or use bulleted speech. Keep it fluid.`,
          inputAudioTranscription: {},
          outputAudioTranscription: {},
        }
      });

      sessionRef.current = await sessionPromise;
    } catch (err) {
      console.error('Start Error:', err);
      setError("Unable to initiate voice session. Please ensure your microphone is active and not in use by another app.");
      setIsConnecting(false);
    }
  }, [voice, drawVisualizer, stopSession]);

  return (
    <div className="min-h-screen flex flex-col items-center justify-center p-4 md:p-8 font-sans antialiased selection:bg-indigo-500/20 bg-[#0a0f1e]">
      <div className={`w-full max-w-2xl bg-slate-900 border-2 ${isSpeaking ? 'border-indigo-400 shadow-[0_0_60px_rgba(99,102,241,0.25)]' : 'border-slate-800 shadow-2xl'} transition-all duration-700 rounded-[3rem] overflow-hidden flex flex-col h-[88vh]`}>
        
        {/* Header */}
        <header className="p-8 border-b border-slate-800 flex items-center justify-between shrink-0 bg-slate-900/90 backdrop-blur-2xl z-10">
          <div className="flex items-center gap-5">
            <div className={`w-12 h-12 rounded-2xl flex items-center justify-center transition-all duration-700 ${isSpeaking ? 'bg-indigo-500 text-white shadow-[0_0_20px_rgba(99,102,241,0.5)] rotate-3' : 'bg-slate-800 text-slate-400 rotate-0'}`}>
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M14.828 14.828a4 4 0 01-5.656 0M9 10h.01M15 10h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" /></svg>
            </div>
            <div>
              <h1 className="text-2xl font-black tracking-tight text-white flex items-center gap-2">
                Gemini <span className="text-indigo-400 font-serif italic lowercase font-normal">living</span>
              </h1>
              <div className="flex items-center gap-2">
                <span className="text-[10px] text-slate-500 font-black uppercase tracking-[0.3em]">Emotive Voice Engine</span>
                <div className={`h-1.5 w-1.5 rounded-full ${isActive ? 'bg-indigo-500 shadow-[0_0_8px_rgba(99,102,241,1)]' : 'bg-slate-700'}`}></div>
              </div>
            </div>
          </div>
          <div className="text-right flex flex-col items-end">
            <span className={`text-[10px] font-black uppercase tracking-[0.2em] block transition-all ${isActive ? 'text-indigo-400 opacity-100' : 'text-slate-600 opacity-50'}`}>
              {isActive ? (isSpeaking ? 'Expressing' : 'Listening') : 'Standby'}
            </span>
            <div className="mt-2 h-1 w-16 bg-slate-800 rounded-full overflow-hidden">
               <div className={`h-full bg-indigo-500 transition-all duration-1000 ${isActive ? 'w-full' : 'w-0'}`}></div>
            </div>
          </div>
        </header>

        {/* Transcript Area */}
        <div 
          ref={transcriptScrollRef}
          className="flex-1 overflow-y-auto px-8 py-10 space-y-10 bg-slate-900/40 scroll-smooth relative"
        >
          {transcript.length === 0 && !isActive && !isConnecting && (
            <div className="h-full flex flex-col items-center justify-center text-center px-12 space-y-10 animate-in fade-in zoom-in-95 duration-1000">
              <div className="relative group">
                <div className="absolute inset-0 bg-indigo-500/20 blur-[100px] rounded-full group-hover:bg-indigo-500/30 transition-all duration-1000"></div>
                <div className="relative w-32 h-32 bg-slate-800/60 rounded-[3rem] flex items-center justify-center border border-slate-700/50 shadow-2xl backdrop-blur-md">
                  <svg className="w-16 h-16 text-indigo-400/50 animate-pulse" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
                  </svg>
                </div>
              </div>
              <div className="max-w-xs space-y-4">
                <h3 className="text-slate-100 font-black text-3xl tracking-tighter">Ready to Talk?</h3>
                <p className="text-base text-slate-500 leading-relaxed font-semibold">Initiate a voice bridge to experience remarkably human conversation.</p>
              </div>
            </div>
          )}

          {transcript.map((msg) => (
            <div key={msg.id} className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'} animate-in fade-in slide-in-from-bottom-8 duration-700`}>
              <span className={`text-[10px] font-black uppercase tracking-widest mb-2 px-4 ${msg.role === 'user' ? 'text-slate-500' : 'text-indigo-400'}`}>
                {msg.role === 'user' ? 'You' : 'Gemini'}
              </span>
              <div className={`px-8 py-5 rounded-[2.5rem] max-w-[90%] text-[16px] leading-[1.6] transition-all duration-500 ${
                msg.role === 'user' 
                  ? 'bg-white text-slate-950 rounded-tr-none font-bold shadow-2xl' 
                  : 'bg-indigo-600/10 text-indigo-50 rounded-tl-none border border-indigo-500/20 shadow-inner'
              }`}>
                {msg.text}
              </div>
            </div>
          ))}
          
          {isSpeaking && (
            <div className="flex justify-start animate-in fade-in duration-500">
              <div className="flex gap-3 items-center bg-indigo-500/10 px-8 py-4 rounded-full border border-indigo-500/20 backdrop-blur-xl">
                <span className="flex gap-2 items-center">
                  <span className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce [animation-delay:-0.3s] shadow-[0_0_8px_rgba(129,140,248,0.6)]"></span>
                  <span className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce [animation-delay:-0.15s] shadow-[0_0_8px_rgba(129,140,248,0.6)]"></span>
                  <span className="w-2 h-2 bg-indigo-400 rounded-full animate-bounce shadow-[0_0_8px_rgba(129,140,248,0.6)]"></span>
                </span>
                <span className="text-[11px] text-indigo-400 font-black uppercase tracking-[0.25em] ml-1">Expressing</span>
              </div>
            </div>
          )}
        </div>

        {/* Visualizer Area */}
        <div className="px-10 py-8 bg-slate-950/40 shrink-0 border-t border-slate-800/50">
          <canvas ref={canvasRef} width={800} height={80} className="w-full h-16 opacity-100 mix-blend-screen" />
        </div>

        {/* Footer / Controls */}
        <footer className="p-10 border-t border-slate-800 shrink-0 bg-slate-900/95 backdrop-blur-3xl space-y-10">
          {error && (
            <div className="text-xs text-red-400 bg-red-400/10 p-6 rounded-[2rem] border-2 border-red-400/20 flex items-center gap-6 animate-in zoom-in-95 duration-500 shadow-2xl">
              <div className="w-4 h-4 rounded-full bg-red-500 shadow-[0_0_20px_rgba(239,68,68,0.9)] animate-pulse"></div>
              <span className="font-bold leading-relaxed">{error}</span>
            </div>
          )}

          <div className="flex items-center justify-center">
            {!isActive ? (
              <button 
                onClick={startSession}
                disabled={isConnecting}
                className="w-full group relative overflow-hidden bg-white hover:bg-slate-50 disabled:bg-slate-800 text-slate-950 font-black py-8 px-8 rounded-[2.5rem] transition-all shadow-2xl active:scale-[0.96] flex items-center justify-center gap-6"
              >
                {isConnecting ? (
                   <div className="flex items-center gap-5">
                    <svg className="animate-spin h-6 w-6 text-indigo-600" fill="none" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                    <span className="uppercase tracking-[0.3em] text-xs">Opening Neural Path</span>
                   </div>
                ) : (
                  <>
                    <div className="w-12 h-12 rounded-2xl bg-indigo-600 flex items-center justify-center text-white shadow-2xl group-hover:scale-110 transition-all duration-500 group-hover:rotate-6">
                      <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 20 20"><path d="M7 4a3 3 0 016 0v4a3 3 0 11-6 0V4zm4 10.93A7.001 7.001 0 0017 8a1 1 0 10-2 0A5 5 0 015 8a1 1 0 00-2 0 7.001 7.001 0 006 6.93V17H6a1 1 0 100 2h8a1 1 0 100-2h-3v-2.07z"></path></svg>
                    </div>
                    <span className="uppercase tracking-[0.4em] text-sm">Initiate Dialogue</span>
                  </>
                )}
              </button>
            ) : (
              <button 
                onClick={stopSession}
                className="w-full bg-slate-800/80 hover:bg-red-600 hover:text-white text-slate-400 font-black py-8 px-8 rounded-[2.5rem] transition-all border-2 border-slate-700/50 hover:border-red-500 active:scale-[0.96] flex items-center justify-center gap-6 group shadow-xl"
              >
                <svg className="w-7 h-7 group-hover:rotate-90 transition-transform duration-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M6 18L18 6M6 6l12 12" /></svg>
                <span className="uppercase tracking-[0.4em] text-sm">Close Bridge</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-10">
            <div className="flex-1 space-y-4">
              <label className="text-[10px] font-black text-slate-500 uppercase tracking-[0.5em] ml-3">Voice Signature</label>
              <div className="relative group">
                <select 
                  value={voice}
                  onChange={(e) => setVoice(e.target.value as VoiceName)}
                  disabled={isActive || isConnecting}
                  className="w-full bg-slate-800/50 border-2 border-slate-700/50 rounded-2xl px-8 py-5 text-xs font-black text-slate-200 focus:outline-none focus:ring-4 focus:ring-indigo-500/20 hover:bg-slate-800 transition-all cursor-pointer appearance-none shadow-2xl disabled:opacity-40"
                >
                  {VOICES.map(v => <option key={v} value={v}>{v}</option>)}
                </select>
                <div className="absolute right-6 top-1/2 -translate-y-1/2 pointer-events-none text-slate-500 group-hover:text-indigo-400 transition-colors">
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M19 9l-7 7-7-7" /></svg>
                </div>
              </div>
            </div>
            <div className="flex-1 flex flex-col justify-end h-full">
              <div className="bg-indigo-500/5 border-2 border-indigo-500/10 rounded-2xl px-8 py-5 flex items-center justify-between shadow-inner">
                <span className="text-[10px] font-black text-indigo-400 uppercase tracking-widest">Naturalism</span>
                <span className="text-xs font-black text-white bg-indigo-500 px-3 py-1.5 rounded-xl shadow-2xl shadow-indigo-500/40 animate-pulse">OPTIMIZED</span>
              </div>
            </div>
          </div>
        </footer>
      </div>

      <div className="mt-14 flex flex-wrap justify-center items-center gap-12 text-slate-600 text-[11px] font-black uppercase tracking-[0.5em] opacity-40">
        <span className="flex items-center gap-5 hover:text-indigo-400 transition-colors cursor-default">GEMINI 2.5 NATIVE</span>
        <div className="w-2.5 h-2.5 rounded-full bg-slate-800 shadow-inner"></div>
        <span className="flex items-center gap-5 hover:text-indigo-400 transition-colors cursor-default">PROSODIC MAPPING</span>
        <div className="w-2.5 h-2.5 rounded-full bg-slate-800 shadow-inner"></div>
        <span className="flex items-center gap-5 hover:text-indigo-400 transition-colors cursor-default">ZERO DELTA STREAM</span>
      </div>
    </div>
  );
};

export default App;
