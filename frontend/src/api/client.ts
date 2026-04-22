import axios from "axios";
import { z } from "zod";

export const PredictionData = z.object({
  label: z.enum(["crack", "no_crack"]),
  has_crack: z.boolean(),
  raw_score: z.number(),
  confidence: z.number(),
  threshold_used: z.number(),
});

export const BatchItemResult = z.object({
  index: z.number().int(),
  filename: z.string(),
  status: z.enum(["ok", "error"]),
  data: PredictionData.nullable().optional(),
  error: z.string().nullable().optional(),
});

export const BatchPredictResponse = z.object({
  results: z.array(BatchItemResult),
});

export const ModelInfoResponse = z.object({
  threshold: z.number(),
  img_height: z.number().int(),
  img_width: z.number().int(),
});

export type BatchItemResultT = z.infer<typeof BatchItemResult>;
export type BatchPredictResponseT = z.infer<typeof BatchPredictResponse>;
export type ModelInfoResponseT = z.infer<typeof ModelInfoResponse>;

export const api = axios.create({
  baseURL: "/api",
  timeout: 120_000,
});

export async function fetchModelInfo(): Promise<ModelInfoResponseT> {
  const res = await api.get("/model/info");
  return ModelInfoResponse.parse(res.data);
}

export async function predictBatch(
  files: File[],
  onUploadProgress?: (progress: number) => void,
): Promise<BatchPredictResponseT> {
  const form = new FormData();
  for (const f of files) form.append("files", f);

  const res = await api.post("/predict/batch", form, {
    onUploadProgress: (e) => {
      if (onUploadProgress && e.total) {
        onUploadProgress(Math.round((e.loaded / e.total) * 100));
      }
    },
  });
  return BatchPredictResponse.parse(res.data);
}
