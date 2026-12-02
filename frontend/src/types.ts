export interface EntitySpan {
  text: string;
  label: string;
  start: number;
  end: number;
  source: string;
  color: string;
}

export interface DuplicateMatch {
  complaint_id: string;
  incident_id?: string | null;
  incident_status?: string;
  source_type?: string;
  text: string;
  language: string;
  category: string;
  location: string | null;
  timestamp: string | null;
  similarity_score: number;
  is_likely_duplicate: boolean;
  evidence: {
    semantic_similarity: number;
    lexical_similarity: number;
    category_match: boolean;
    category_status?: string;
    incident_status?: string;
    location_status: string;
    location_compatibility: number;
    temporal_status: string;
    temporal_proximity: number;
  };
}

export interface AnalysisResponse {
  complaint_id: string;
  incident_id?: string | null;
  source_type?: string;
  text: string;
  timestamp: string | null;
  detected_language: string;
  script: string;
  predicted_category: string;
  calibrated_confidence: number;
  alternative_predictions: { category: string; confidence: number }[];
  predicted_urgency: string;
  urgency_probabilities: Record<string, number>;
  urgency_context_signals: Record<string, number>;
  entities: EntitySpan[];
  extracted_location: string | null;
  potential_duplicates: DuplicateMatch[];
  related_complaints?: DuplicateMatch[];
  duplicate_status_message?: string | null;
  explanation: {
    method?: string;
    important_terms: { term: string; weight: number; direction: string }[];
  };
  counterfactuals: {
    removed_token: string;
    confidence_drop: number;
    flipped_prediction: boolean;
    new_class: string;
  }[];
  requires_human_review: boolean;
  review_status_label: string;
  uncertainty: {
    calibrated_confidence: number;
    entropy: number;
    ood_score: number;
    reasons: string[];
  };
  pipeline_trace: {
    original_text: string;
    anonymized_text: string;
    normalized_text: string;
    transliterated_text: string;
    sentences: string[];
    tokens: string[];
    word_languages: { token: string; lang: string }[];
    lemmas: string[];
    pos_tags: { token: string; pos: string }[];
    durations: string[];
    quantities: string[];
    negations_found: string[];
    pii_redactions: Record<string, number>;
    model_input_text: string;
  };
}
