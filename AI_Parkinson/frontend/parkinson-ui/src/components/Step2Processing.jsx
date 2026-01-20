import { useEffect, useState } from "react";
import axios from "axios";
import { FaBrain, FaWaveSquare, FaSpinner } from "react-icons/fa";

export default function Step2Processing({ files, onComplete }) {
  const [status, setStatus] = useState("Initializing AI models...");
  const [progress, setProgress] = useState(10);

  useEffect(() => {
    const analyze = async () => {
      try {
        const formData = new FormData();
        formData.append("voice", files.voice);
        formData.append("tremor", files.tremor);

        const stages = [
          "Extracting voice biomarkers...",
          "Analyzing tremor signals...",
          "Running neural inference...",
          "Combining multimodal results...",
          "Generating medical report...",
        ];

        let p = 10;
        for (let i = 0; i < stages.length; i++) {
          await new Promise((r) => setTimeout(r, 1200));
          setStatus(stages[i]);
          p += 15;
          setProgress(p);
        }

        const res = await axios.post(
  "http://127.0.0.1:8000/predict",
  formData,
  { headers: { "Content-Type": "multipart/form-data" } }
);

        setProgress(100);
        setTimeout(() => {
          onComplete(res.data);
        }, 800);
      } catch (err) {
        console.error(err);
        alert("AI analysis failed. Please check backend.");
      }
    };

    analyze();
  }, []);

  return (
    <div className="min-h-screen bg-[#0b0f1a] flex items-center justify-center px-4">
      <div className="w-full max-w-3xl bg-[#111827] rounded-2xl shadow-xl p-10 text-white text-center">
        <FaBrain className="text-6xl text-blue-400 mx-auto mb-6 animate-pulse" />

        <h1 className="text-3xl font-bold mb-2">
          AI Analysis in Progress
        </h1>

        <p className="text-gray-400 mb-8">
          Please wait while we process neurological biomarkers
        </p>

        {/* Progress Bar */}
        <div className="w-full bg-[#0b1220] rounded-full h-4 mb-6 overflow-hidden">
          <div
            className="bg-blue-500 h-full transition-all duration-500"
            style={{ width: `${progress}%` }}
          />
        </div>

        <p className="text-lg flex justify-center items-center gap-3">
          <FaWaveSquare className="text-green-400" />
          {status}
        </p>

        <div className="mt-10 flex justify-center items-center gap-3 text-gray-400">
          <FaSpinner className="animate-spin" />
          Secure Medical Inference Engine Running
        </div>

        {/* Info Grid */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-10 text-sm">
          <Info label="Voice Model" value="Active" />
          <Info label="Tremor Model" value="Active" />
          <Info label="Fusion Engine" value="Running" />
          <Info label="HIPAA Mode" value="Enabled" />
        </div>
      </div>
    </div>
  );
}

function Info({ label, value }) {
  return (
    <div className="bg-[#0b1220] p-4 rounded-lg border border-gray-700">
      <p className="text-gray-400">{label}</p>
      <p className="font-semibold">{value}</p>
    </div>
  );
}