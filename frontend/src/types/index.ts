export interface UserBrief { id: number; username: string; reputation: number; profile_image?: string | null }
export interface User extends UserBrief { email: string; biography?: string | null; role: "user" | "moderator" | "admin"; created_at: string }
export interface Tag { id: number; name: string; description?: string | null; questions_count?: number }
export interface Category { id: number; name: string; description?: string | null; questions_count?: number }
export interface Comment { id: number; content: string; created_at: string; author?: UserBrief | null }
export interface Answer {
  id: number; question_id: number; answer_text: string; is_accepted: boolean; votes_count: number;
  created_at: string; author?: UserBrief | null; my_vote: number;
}
export interface QuestionSummary {
  id: number; title: string; language: string; status: string; views_count: number; votes_count: number;
  answers_count: number; has_accepted: boolean; created_at: string; author?: UserBrief | null;
  category?: Category | null; tags: Tag[];
}
export interface Question extends QuestionSummary {
  body: string; updated_at: string; answers: Answer[]; comments: Comment[]; my_vote: number;
}
export interface Page<T> { items: T[]; total: number; page: number; page_size: number }
export interface ResultAnswer { answer_id: number; text: string; votes_count: number; is_accepted: boolean; author?: string | null }
export interface SearchResult {
  rank: number; question_id: number; title: string; body: string; url: string; language: string;
  category: string | null; tags: string[]; votes_count: number; answers_count: number;
  retrieval_scores: Record<string, number>; semantic_score: number; ranking_score: number;
  accepted_answer: ResultAnswer | null; top_answer: ResultAnswer | null;
}
export interface SearchResponse {
  query_id: number | null; query: string; language: string; model_version: string; total_candidates: number;
  low_confidence: boolean;
  latency_ms: number; cached: boolean; results: SearchResult[];
}
export interface ApiErrorBody { error: { code: string; message: string; details?: { errors?: { loc: (string | number)[]; msg: string }[] } } }
