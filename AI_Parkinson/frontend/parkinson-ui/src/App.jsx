import { useState } from "react";
import Step1Upload from "./components/Step1Upload";
import Step2Processing from "./components/Step2Processing";
import Step3Report from "./components/Step3Report";

function App() {
  const [step, setStep] = useState(1);
  const [result, setResult] = useState(null);
  const [files, setFiles] = useState({ voice: null, tremor: null });

  return (
    <>
      {step === 1 && (
        <Step1Upload
          onNext={(voice, tremor) => {
            setFiles({ voice, tremor });
            setStep(2);
          }}
        />
      )}

      {step === 2 && (
        <Step2Processing
          files={files}
          onComplete={(data) => {
            setResult(data);
            setStep(3);
          }}
        />
      )}

      {step === 3 && (
        <Step3Report
          result={result}
          onBack={() => setStep(1)}
        />
      )}
    </>
  );
}

export default App;