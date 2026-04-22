import { useEffect, useMemo, useState } from "react";
import type { BatchItemResultT } from "../api/client";

type Props = {
  results: BatchItemResultT[];
  files: File[];
};

type Filter = "all" | "crack" | "no_crack" | "error";
type Sort = "index" | "conf_desc" | "conf_asc" | "filename";

function formatPercent(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function useObjectURLs(files: File[]): string[] {
  const [urls, setUrls] = useState<string[]>([]);
  useEffect(() => {
    const next = files.map((f) => URL.createObjectURL(f));
    setUrls(next);
    return () => next.forEach((u) => URL.revokeObjectURL(u));
  }, [files]);
  return urls;
}

function categoryOf(r: BatchItemResultT): Filter {
  if (r.status === "error" || !r.data) return "error";
  return r.data.has_crack ? "crack" : "no_crack";
}

function confidenceOf(r: BatchItemResultT): number {
  return r.status === "ok" && r.data ? r.data.confidence : -1;
}

export function ResultsTable({ results, files }: Props) {
  const urls = useObjectURLs(files);
  const [filter, setFilter] = useState<Filter>("all");
  const [sort, setSort] = useState<Sort>("index");
  const [modalIdx, setModalIdx] = useState<number | null>(null);

  useEffect(() => {
    if (modalIdx === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModalIdx(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [modalIdx]);

  const okCount = results.filter((r) => r.status === "ok").length;
  const crackCount = results.filter(
    (r) => r.status === "ok" && r.data?.has_crack,
  ).length;
  const errorCount = results.filter((r) => r.status === "error").length;

  const visible = useMemo(() => {
    const filtered =
      filter === "all" ? results : results.filter((r) => categoryOf(r) === filter);
    const sorted = [...filtered];
    switch (sort) {
      case "conf_desc":
        sorted.sort((a, b) => confidenceOf(b) - confidenceOf(a));
        break;
      case "conf_asc":
        sorted.sort((a, b) => confidenceOf(a) - confidenceOf(b));
        break;
      case "filename":
        sorted.sort((a, b) => a.filename.localeCompare(b.filename));
        break;
      default:
        sorted.sort((a, b) => a.index - b.index);
    }
    return sorted;
  }, [results, filter, sort]);

  if (results.length === 0) return null;

  const modalResult =
    modalIdx !== null ? results.find((r) => r.index === modalIdx) : null;
  const modalUrl = modalIdx !== null ? urls[modalIdx] : undefined;

  const FilterBtn = ({ value, label, count }: { value: Filter; label: string; count: number }) => (
    <button
      type="button"
      onClick={() => setFilter(value)}
      className={`px-2 py-1 rounded text-xs border transition-colors ${
        filter === value
          ? "bg-blue-600 border-blue-600 text-white"
          : "bg-white border-gray-300 text-gray-700 hover:border-gray-400"
      }`}
    >
      {label} <span className="opacity-70">{count}</span>
    </button>
  );

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2 items-center">
        <FilterBtn value="all" label="전체" count={results.length} />
        <FilterBtn value="crack" label="균열" count={crackCount} />
        <FilterBtn value="no_crack" label="정상" count={okCount - crackCount} />
        <FilterBtn value="error" label="오류" count={errorCount} />

        <div className="flex-1" />
        <label className="text-xs text-gray-600">
          정렬&nbsp;
          <select
            value={sort}
            onChange={(e) => setSort(e.target.value as Sort)}
            className="border border-gray-300 rounded px-2 py-1 text-xs bg-white"
          >
            <option value="index">업로드 순서</option>
            <option value="conf_desc">신뢰도 높은 순</option>
            <option value="conf_asc">신뢰도 낮은 순</option>
            <option value="filename">파일명</option>
          </select>
        </label>
      </div>

      <div className="overflow-auto border rounded-lg">
        <table className="w-full text-sm">
          <thead className="bg-gray-50 text-left text-gray-600">
            <tr>
              <th className="px-3 py-2 w-12">#</th>
              <th className="px-3 py-2 w-20">미리보기</th>
              <th className="px-3 py-2">파일명</th>
              <th className="px-3 py-2 w-24">결과</th>
              <th className="px-3 py-2 w-24">신뢰도</th>
              <th className="px-3 py-2 w-24">원점수</th>
              <th className="px-3 py-2">비고</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((r) => {
              const url = urls[r.index];
              return (
                <tr key={r.index} className="border-t">
                  <td className="px-3 py-2 text-gray-500">{r.index + 1}</td>
                  <td className="px-3 py-2">
                    {url ? (
                      <button
                        type="button"
                        onClick={() => setModalIdx(r.index)}
                        className="block w-14 h-14 rounded overflow-hidden border border-gray-200 hover:ring-2 hover:ring-blue-400"
                        title="클릭해서 확대"
                      >
                        <img
                          src={url}
                          alt={r.filename}
                          className="w-full h-full object-cover"
                        />
                      </button>
                    ) : (
                      <div className="w-14 h-14 rounded bg-gray-100" />
                    )}
                  </td>
                  <td className="px-3 py-2 font-mono text-xs break-all">
                    {r.filename}
                  </td>
                  <td className="px-3 py-2">
                    {r.status === "ok" && r.data ? (
                      <span
                        className={`px-2 py-0.5 rounded text-xs font-medium ${
                          r.data.has_crack
                            ? "bg-red-100 text-red-800"
                            : "bg-green-100 text-green-800"
                        }`}
                      >
                        {r.data.has_crack ? "균열" : "정상"}
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded text-xs bg-yellow-100 text-yellow-800">
                        오류
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2">
                    {r.status === "ok" && r.data
                      ? formatPercent(r.data.confidence)
                      : "—"}
                  </td>
                  <td className="px-3 py-2 text-gray-600">
                    {r.status === "ok" && r.data
                      ? r.data.raw_score.toFixed(3)
                      : "—"}
                  </td>
                  <td className="px-3 py-2 text-gray-500">{r.error ?? ""}</td>
                </tr>
              );
            })}
            {visible.length === 0 && (
              <tr>
                <td colSpan={7} className="px-3 py-6 text-center text-gray-400">
                  조건에 해당하는 결과가 없습니다.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {modalResult && modalUrl && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-40 bg-black/70 flex items-center justify-center p-4"
          onClick={() => setModalIdx(null)}
        >
          <div
            className="bg-white rounded-lg shadow-xl max-w-4xl max-h-[90vh] w-full overflow-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-4 py-3 border-b">
              <div className="font-mono text-sm break-all">
                {modalResult.filename}
              </div>
              <button
                type="button"
                onClick={() => setModalIdx(null)}
                className="ml-4 text-gray-500 hover:text-gray-900 text-xl leading-none"
                aria-label="닫기"
              >
                ×
              </button>
            </div>
            <div className="p-4 space-y-3">
              <img
                src={modalUrl}
                alt={modalResult.filename}
                className="max-w-full max-h-[70vh] mx-auto object-contain"
              />
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                <div>
                  <div className="text-xs text-gray-500">결과</div>
                  <div className="mt-0.5">
                    {modalResult.status === "ok" && modalResult.data ? (
                      <span
                        className={`px-2 py-0.5 rounded text-xs font-medium ${
                          modalResult.data.has_crack
                            ? "bg-red-100 text-red-800"
                            : "bg-green-100 text-green-800"
                        }`}
                      >
                        {modalResult.data.has_crack ? "균열" : "정상"}
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded text-xs bg-yellow-100 text-yellow-800">
                        오류
                      </span>
                    )}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">신뢰도</div>
                  <div className="mt-0.5 font-medium">
                    {modalResult.status === "ok" && modalResult.data
                      ? formatPercent(modalResult.data.confidence)
                      : "—"}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">원점수</div>
                  <div className="mt-0.5 font-mono">
                    {modalResult.status === "ok" && modalResult.data
                      ? modalResult.data.raw_score.toFixed(4)
                      : "—"}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">임계값</div>
                  <div className="mt-0.5 font-mono">
                    {modalResult.status === "ok" && modalResult.data
                      ? modalResult.data.threshold_used
                      : "—"}
                  </div>
                </div>
                {modalResult.error && (
                  <div className="col-span-full">
                    <div className="text-xs text-gray-500">에러</div>
                    <div className="mt-0.5 text-red-700">{modalResult.error}</div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
