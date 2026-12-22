export type ConnectionStatus = 'connecting' | 'open' | 'reconnecting' | 'closed';

export interface ChatMessageItem {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  classification?: 'flu_like' | 'not_flu_like' | 'uncertain' | null;
  streaming?: boolean;
}

export interface SafetyAlertInfo {
  reply: string;
  dangerType?: string | null;
  emergencyNumbers: string[];
  subject: 'user' | 'other';
}

export type ServerEvent =
  | { type: 'processing'; message_id?: string | null }
  | {
      type: 'assistant_message';
      message_id?: string | null;
      reply: string;
      classification?: 'flu_like' | 'not_flu_like' | 'uncertain' | null;
      danger_detected?: boolean;
      recommendation?: 'in_person_doctor_visit' | 'urgent_medical_help' | null;
      conversation_finished?: boolean;
      llm_unavailable?: boolean;
    }
  | { type: 'assistant_delta'; message_id?: string | null; delta: string }
  | { type: 'clarification_required'; message_id?: string | null; reply: string; safety_state: string }
  | {
      type: 'safety_alert';
      message_id?: string | null;
      reply: string;
      danger_detected: boolean;
      danger_type?: string | null;
      danger_subject?: string;
      recommendation: 'urgent_medical_help';
      emergency_numbers: string[];
      conversation_finished: boolean;
    }
  | { type: 'error'; message_id?: string | null; detail: string }
  | { type: 'session_reset'; session_id: string; note: string };
