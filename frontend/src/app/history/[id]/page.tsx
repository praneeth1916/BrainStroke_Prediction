"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { ArrowLeft, ArrowRight } from "lucide-react";
import { apiFetch, getPredictionImageUrl } from "@/lib/api";
import { AppShell } from "@/components/AppShell";

type PredictionDetail = {
  id: number;
  prediction: string;
  stroke_probability: number;
  normal_probability: number;
  risk_level: string;
  created_at: string;
  model_name: string;
  model_version: string;
  image_reference?: string;
};

type PredictionListItem = {
  id: number;
};

export default function HistoryDetailPage() {
  const params = useParams();
  const predictionId = Array.isArray(params?.id) ? params.id[0] : params?.id;
  const [row, setRow] = useState<PredictionDetail | null>(null);
  const [predictionIds, setPredictionIds] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    async function load() {
      if (!predictionId) return;

      try {
        const [detailData, listData] = await Promise.all([
          apiFetch<{ prediction: PredictionDetail }>(`/predictions/${predictionId}`),
          apiFetch<{ predictions: PredictionListItem[] }>("/predictions"),
        ]);
        if (active) {
          setRow(detailData.prediction);
          setPredictionIds(listData.predictions.map((prediction) => prediction.id));
          setError(null);
        }
      } catch (loadError) {
        console.error(loadError);
        if (active) setError(loadError instanceof Error ? loadError.message : "Prediction details could not be loaded.");
      }
    }

    load();
    return () => { active = false; };
  }, [predictionId]);

  if (!row || String(row.id) !== predictionId) {
    return (
      <AppShell>
        <section className="card-panel">
          <p>{error || "Loading prediction details…"}</p>
          {error ? <Link className="secondary-btn history-back-link" href="/history"><ArrowLeft size={16} /> Back to history</Link> : null}
        </section>
      </AppShell>
    );
  }

  const currentIndex = predictionIds.indexOf(row.id);
  const newerPredictionId = currentIndex > 0 ? predictionIds[currentIndex - 1] : null;
  const olderPredictionId = currentIndex >= 0 ? predictionIds[currentIndex + 1] : null;

  return (
    <AppShell>
      <div className="page-header">
        <div>
          <p className="eyebrow">Prediction detail</p>
          <h1>{row.prediction}</h1>
        </div>
        <Link className="secondary-btn history-back-link" href="/history"><ArrowLeft size={16} /> Back to history</Link>
      </div>

      <section className="card-panel detail-panel">
        <div className="detail-layout">
          {row.image_reference ? (
            <img src={getPredictionImageUrl(row.image_reference) || undefined} alt="Prediction CT" className="result-preview" />
          ) : null}
          <div className="detail-copy">
            <p><strong>Prediction ID:</strong> {row.id}</p>
            <p><strong>Date/time:</strong> {new Date(row.created_at).toLocaleString()}</p>
            <p><strong>Stroke probability:</strong> {(row.stroke_probability * 100).toFixed(2)}%</p>
            <p><strong>Normal probability:</strong> {(row.normal_probability * 100).toFixed(2)}%</p>
            <p><strong>Risk level:</strong> {row.risk_level}</p>
            <p><strong>Model:</strong> {row.model_name}</p>
            <p><strong>Model version:</strong> {row.model_version}</p>
            <p className="disclaimer">This is a research/screening tool and not a clinical diagnosis.</p>
          </div>
        </div>
      </section>

      <nav className="prediction-navigation" aria-label="Prediction navigation">
        {newerPredictionId ? (
          <Link className="secondary-btn history-back-link" href={`/history/${newerPredictionId}`}>
            <ArrowLeft size={16} /> Newer prediction
          </Link>
        ) : (
          <button className="secondary-btn" type="button" disabled>Newest prediction</button>
        )}
        {olderPredictionId ? (
          <Link className="secondary-btn history-back-link" href={`/history/${olderPredictionId}`}>
            Older prediction <ArrowRight size={16} />
          </Link>
        ) : (
          <button className="secondary-btn" type="button" disabled>Oldest prediction</button>
        )}
      </nav>
    </AppShell>
  );
}
