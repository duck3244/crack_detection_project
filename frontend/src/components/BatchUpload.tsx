import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { useMutation } from "@tanstack/react-query";
import { predictBatch, type BatchPredictResponseT } from "../api/client";

const MAX_FILES = 50;
const MAX_SIZE = 10 * 1024 * 1024;

type Props = {
  onResults: (r: BatchPredictResponseT, files: File[]) => void;
};

export function BatchUpload({ onResults }: Props) {
  const [files, setFiles] = useState<File[]>([]);
  const [uploadPct, setUploadPct] = useState(0);
  const [clientError, setClientError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: (fs: File[]) => predictBatch(fs, setUploadPct),
    onSuccess: (data, fs) => {
      onResults(data, fs);
      setUploadPct(0);
    },
  });

  const onDrop = useCallback((accepted: File[]) => {
    setClientError(null);
    const next = accepted.slice(0, MAX_FILES);
    const tooBig = next.find((f) => f.size > MAX_SIZE);
    if (tooBig) {
      setClientError(`파일이 너무 큽니다 (10MB 초과): ${tooBig.name}`);
      return;
    }
    if (accepted.length > MAX_FILES) {
      setClientError(`최대 ${MAX_FILES}개까지 업로드 가능합니다.`);
    }
    setFiles(next);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "image/jpeg": [".jpg", ".jpeg"],
      "image/png": [".png"],
    },
    maxFiles: MAX_FILES,
  });

  const submit = () => {
    if (files.length === 0) return;
    mutation.mutate(files);
  };

  return (
    <div className="space-y-4">
      <div
        {...getRootProps()}
        className={`border-2 border-dashed rounded-lg p-10 text-center cursor-pointer transition-colors
          ${isDragActive ? "border-blue-500 bg-blue-50" : "border-gray-300 bg-white hover:bg-gray-50"}`}
      >
        <input {...getInputProps()} />
        <p className="text-gray-700">
          {isDragActive
            ? "파일을 여기에 놓아주세요"
            : "이미지를 드래그하거나 클릭해서 선택 (최대 50장, 각 10MB 이하, JPG/PNG)"}
        </p>
      </div>

      {clientError && (
        <div className="text-sm text-red-600">{clientError}</div>
      )}

      {files.length > 0 && (
        <div className="text-sm text-gray-600">
          선택됨: <span className="font-medium">{files.length}</span>개
        </div>
      )}

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={submit}
          disabled={files.length === 0 || mutation.isPending}
          className="px-4 py-2 rounded bg-blue-600 text-white disabled:bg-gray-300 hover:bg-blue-700"
        >
          {mutation.isPending ? "분석 중..." : "배치 추론 실행"}
        </button>
        {files.length > 0 && !mutation.isPending && (
          <button
            type="button"
            onClick={() => setFiles([])}
            className="px-3 py-2 text-sm text-gray-600 hover:text-gray-900"
          >
            초기화
          </button>
        )}
      </div>

      {mutation.isPending && uploadPct > 0 && uploadPct < 100 && (
        <div className="w-full bg-gray-200 rounded h-2 overflow-hidden">
          <div
            className="h-2 bg-blue-500 transition-all"
            style={{ width: `${uploadPct}%` }}
          />
        </div>
      )}
      {mutation.isPending && uploadPct >= 100 && (
        <div className="text-sm text-gray-600">
          업로드 완료 — 서버에서 추론 중입니다...
        </div>
      )}

      {mutation.isError && (
        <div className="text-sm text-red-600">
          요청 실패: {(mutation.error as Error).message}
        </div>
      )}
    </div>
  );
}
