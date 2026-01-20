import { useState } from "react";
import { FaUpload, FaMicroscope, FaArrowRight } from "react-icons/fa";

export default function Step1Upload({ onNext }) {
  const [voice, setVoice] = useState(null);
  const [tremor, setTremor] = useState(null);

  const handleNext = () => {
    if (!voice || !tremor) {
      alert("Please upload both Voice (.wav) and Tremor (.csv) files.");
      return;
    }
    onNext(voice, tremor);
  };

  return (
    <div className="min-h-screen bg-[#0b0f1a] flex items-center justify-center px-4">
      <div className="w-full max-w-3xl bg-[#111827] rounded-2xl shadow-xl p-10 text-white">
        {/* Header */}
        <div className="flex items-center gap-3 mb-6">
          <FaMicroscope className="text-blue-400 text-3xl" />
          <div>
            <h1 className="text-2xl font-bold">
              AI-Based Parkinson’s Screening
            </h1>
            <p className="text-gray-400 text-sm">
              Upload clinical samples for AI analysis
            </p>
          </div>
        </div>

        {/* Upload Boxes */}
        <div className="grid md:grid-cols-2 gap-6 mt-8">
          <UploadBox
            title="Voice Sample"
            desc="Upload .wav file"
            accept=".wav"
            onChange={(e) => setVoice(e.target.files[0])}
            file={voice}
          />

          <UploadBox
            title="Tremor Data"
            desc="Upload .csv file"
            accept=".csv"
            onChange={(e) => setTremor(e.target.files[0])}
            file={tremor}
          />
        </div>

        {/* Next Button */}
        <button
          onClick={handleNext}
          className="mt-10 w-full cursor-pointer flex items-center justify-center gap-3 bg-blue-600 hover:bg-blue-700 py-3 rounded-lg font-semibold"
        >
          Next: Analyze
          <FaArrowRight />
        </button>

        <p className="mt-6 text-xs text-gray-500 text-center">
          This is an AI-based screening system. Not a medical diagnosis.
        </p>
      </div>
    </div>
  );
}

function UploadBox({ title, desc, accept, onChange, file }) {
  return (
    <label className="cursor-pointer">
      <div className="bg-[#0b1220] border border-gray-700 rounded-xl p-6 h-full hover:border-blue-400 transition">
        <div className="flex items-center gap-3 mb-3">
          <FaUpload className="text-blue-400" />
          <h3 className="font-semibold">{title}</h3>
        </div>

        <p className="text-sm text-gray-400 mb-4">{desc}</p>

        <input
          type="file"
          accept={accept}
          onChange={onChange}
          className="hidden"
        />

        <div className="bg-[#111827] text-sm text-gray-300 px-4 py-2 rounded-md">
          {file ? file.name : "Click to upload"}
        </div>
      </div>
    </label>
  );
}