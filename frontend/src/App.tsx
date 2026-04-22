import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BatchUpload } from "./components/BatchUpload";
import { ResultsTable } from "./components/ResultsTable";
import {
  fetchModelInfo,
  type BatchPredictResponseT,
} from "./api/client";

export default function App() {
  const [batch, setBatch] = useState<
    { data: BatchPredictResponseT; files: File[] } | null
  >(null);

  const info = useQuery({ queryKey: ["modelInfo"], queryFn: fetchModelInfo });

  return (
    <div className="min-h-full bg-gray-50">
      <header className="bg-white border-b">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-baseline justify-between">
          <h1 className="text-xl font-bold text-gray-900">
            콘크리트 균열 탐지
          </h1>
          <div className="text-xs text-gray-500">
            {info.data
              ? `임계값 ${info.data.threshold} · ${info.data.img_width}×${info.data.img_height}`
              : info.isError
                ? "모델 정보 로드 실패"
                : "모델 정보 로드 중..."}
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-8 space-y-8">
        <section>
          <h2 className="text-sm font-semibold text-gray-700 mb-3">
            배치 업로드
          </h2>
          <BatchUpload
            onResults={(data, files) => setBatch({ data, files })}
          />
        </section>

        {batch && (
          <section>
            <h2 className="text-sm font-semibold text-gray-700 mb-3">
              추론 결과
            </h2>
            <ResultsTable results={batch.data.results} files={batch.files} />
          </section>
        )}
      </main>
    </div>
  );
}
