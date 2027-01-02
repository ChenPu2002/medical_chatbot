---
name: brief
description: Synthesize the current consultation into a structured Pre-Visit Clinical Brief ready for a doctor appointment and HTML export. Use when the user asks for a summary, doctor visit checklist, or invokes /brief.
---

# Pre-Visit Clinical Brief

Generate a concise, doctor-ready summary of this consultation:

1. **Review the conversation history**: Gather the user's chief complaint, symptom timeline/duration, reported symptoms, any negative/ruled-out symptoms, prior tool findings (`predict_disease`, `lookup_medicine`, `search_medical_kb`), and medications already taken.
2. **Fill missing evidence if needed**: If symptoms were just stated and `predict_disease` has not been run yet in this session, call `predict_disease` first so considerations are grounded.
3. **Call `generate_visit_brief`**: Pass structured arguments:
   - `chief_complaint`: Concise headline of the visit reason.
   - `duration`: Onset and timeline if known.
   - `symptoms`: Complete list of reported symptoms.
   - `suspected_conditions`: 2–4 non-diagnostic considerations with likelihood/rationale.
   - `medication_notes`: Medications mentioned, tried, or looked up.
   - `red_flags`: Specific urgent warning signs tailored to the chief complaint.
   - `suggested_questions`: 3–5 concrete questions for the patient to ask their doctor.
4. **Present the brief cleanly**: Summarize the key takeaways in the user's language and remind them they can click **Export HTML** in the top bar to save a standalone consultation report for their appointment.
