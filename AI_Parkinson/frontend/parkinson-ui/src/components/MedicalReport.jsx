import { useMemo } from "react";
import { FaFilePdf, FaRedo, FaHeartbeat } from "react-icons/fa";
import { CircularProgressbar, buildStyles } from "react-circular-progressbar";
import "react-circular-progressbar/dist/styles.css";
import html2pdf from "html2pdf.js";

export default function MedicalReport({ result }) {
  if (!result || typeof result !== "object") {
    return (
      <div className="flex items-center justify-center h-full text-gray-400">
        Generating AI clinical report…
      </div>
    );
  }

  // ✅ BACKEND-ALIGNED FIELDS (CRITICAL FIX)
  const {
    prediction = "Pending Analysis",
    severity = "Unknown",
    confidence = 0,
    final_probability = 0,
    voice_probability = 0,
    tremor_probability = 0,
  } = result;

  const percent = (v) => Math.round((v ?? 0) * 100);

  const reportId = useMemo(
    () => `AI-PD-${Math.floor(Math.random() * 1_000_000)}`,
    []
  );

  const downloadPDF = () => {
    const element = document.getElementById("report-content");
    document.body.classList.add("pdf-mode");

    html2pdf()
      .set({
        margin: 0.3,
        filename: "Parkinson_AI_Report.pdf",
        image: { type: "jpeg", quality: 0.98 },
        html2canvas: { scale: 2, useCORS: true },
        jsPDF: { unit: "in", format: "a4", orientation: "portrait" },
      })
      .from(element)
      .save()
      .finally(() => {
        document.body.classList.remove("pdf-mode");
      });
  };

  // ✅ Severity-based coloring (robust & clinical)
  const riskColor =
    severity === "Low"
      ? "text-green-400"
      : severity === "Mild"
      ? "text-yellow-400"
      : severity === "Moderate"
      ? "text-orange-400"
      : severity === "Severe"
      ? "text-red-400"
      : "text-gray-400";

  const finalPathColor =
    severity === "Low"
      ? "#22c55e"
      : severity === "Mild"
      ? "#facc15"
      : severity === "Moderate"
      ? "#fb923c"
      : "#f87171";

  return (
    <div className="min-h-screen bg-[#0b0f1a] flex justify-center px-4 py-10">
      <div
        id="report-content"
        className="relative w-full max-w-5xl bg-[#111827] rounded-2xl shadow-xl p-10 text-white"
      >
        {/* Header */}
        <div className="flex justify-between items-center border-b border-gray-700 pb-4">
          <h1 className="text-3xl font-bold flex items-center gap-2">
            <FaHeartbeat className="text-blue-400" />
            AI Parkinson’s Screening Report
          </h1>

          <button
            onClick={downloadPDF}
            className="flex cursor-pointer px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 items-center gap-2"
          >
            <FaFilePdf />
            Download PDF
          </button>
        </div>

        {/* Meta */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6 text-sm">
          <Info label="Report ID" value={reportId} />
          <Info label="Date" value={new Date().toLocaleDateString()} />
          <Info label="Time" value={new Date().toLocaleTimeString()} />
          <Info label="System" value="AI-CDSS v1.0" />
        </div>

        {/* Outcome */}
        <div className="mt-8 bg-[#0b1220] p-6 rounded-xl border border-gray-700">
          <h2 className="text-xl font-semibold mb-2">AI Screening Outcome</h2>

          <p className={`text-2xl font-bold ${riskColor}`}>
            {prediction}
          </p>

          <div className="mt-4 grid grid-cols-2 gap-4">
            <div>
              <p className="text-gray-400 text-sm">Severity Level</p>
              <p className={`text-xl font-bold ${riskColor}`}>
                {severity}
              </p>
            </div>

            <div>
              <p className="text-gray-400 text-sm">Confidence</p>
              <p className="text-xl font-bold text-blue-400">
                {confidence}%
              </p>
            </div>
          </div>
        </div>

        {/* Risk Meters */}
        <div className="grid md:grid-cols-3 gap-8 mt-10">
          <Circle
            title="Voice Risk Index"
            value={percent(voice_probability)}
          />
          <Circle
            title="Tremor Risk Index"
            value={percent(tremor_probability)}
          />
          <Circle
            title="Overall Parkinson’s Risk"
            value={percent(final_probability)}
            highlight
            pathColor={finalPathColor}
          />
        </div>

        {/* Interpretation */}
        <div className="mt-10 bg-[#0b1220] p-6 rounded-xl border border-gray-700">
          <h2 className="text-xl font-semibold mb-4">
            Clinical Interpretation
          </h2>

          {severity === "Low" && (
            <p className="text-green-400">
              No Parkinsonian biomarkers detected.
            </p>
          )}

          {severity === "Mild" && (
            <p className="text-yellow-400">
              Mild neurological anomalies detected. Monitoring recommended.
            </p>
          )}

          {severity === "Moderate" && (
            <p className="text-orange-400">
              Parkinsonian indicators likely. Clinical consultation advised.
            </p>
          )}

          {severity === "Severe" && (
            <p className="text-red-400">
              Strong Parkinsonian indicators detected. Immediate medical evaluation recommended.
            </p>
          )}
        </div>

        {/* Footer */}
        <div className="mt-12 flex justify-between items-center border-t border-gray-700 pt-4">
          <p className="text-gray-500 text-sm">
            ⚠️ AI screening tool – not a medical diagnosis.
          </p>

          <button
            onClick={() => window.location.reload()}
            className="flex cursor-pointer items-center gap-2 bg-blue-600 hover:bg-blue-700 px-4 py-2 rounded-lg"
          >
            <FaRedo />
            New Screening
          </button>
        </div>
      </div>
    </div>
  );
}

/* ---------- SUB COMPONENTS ---------- */

function Info({ label, value }) {
  return (
    <div>
      <p className="text-gray-400">{label}</p>
      <p className="font-semibold">{value}</p>
    </div>
  );
}

function Circle({ title, value, highlight, pathColor }) {
  return (
    <div
      className={`p-6 rounded-xl border text-center ${
        highlight
          ? "bg-blue-900/20 border-blue-400"
          : "bg-[#0b1220] border-gray-700"
      }`}
    >
      <p className="text-gray-400 mb-4">{title}</p>
      <div className="w-32 mx-auto">
        <CircularProgressbar
          value={value}
          text={`${value}%`}
          styles={buildStyles({
            textColor: "#ffffff",
            pathColor: highlight ? pathColor : "#22c55e",
            trailColor: "#1f2937",
          })}
        />
      </div>
    </div>
  );
}
