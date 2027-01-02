---
name: triage
description: Run structured symptom triage with local ML classification, discriminative follow-up questions, red-flag screening, and local knowledge base grounding. Use when a user reports physical symptoms or asks what might be causing how they feel.
---

# Structured Symptom Triage

Follow this clinical information workflow whenever triaging reported symptoms:

1. **Extract & normalize symptoms**: Identify every physical symptom mentioned by the user (translate non-English symptoms to standard English phrases for tool calls). Note onset, duration, severity, and any known triggers or medical history.
2. **Run local ML classifier**: Call `predict_disease` with the extracted English symptoms (`top_k: 5`).
3. **Ground in local knowledge base**: Call `search_medical_kb` with the primary symptom cluster and leading candidate condition(s) to pull local reference snippets with source provenance.
4. **Screen for urgent red flags first**: Check for emergency signs relevant to the chief complaint (e.g., chest pain, breathing difficulty, stiff neck with high fever, sudden neurological deficit, persistent vomiting/dehydration, fainting, severe worsening). If present or possible, place a clear urgent-care warning at the top.
5. **Present structured, non-diagnostic guidance**:
   - **Differential considerations**: Summarize the leading possibilities returned by `predict_disease` and clinical context (explicitly framed as non-diagnostic reference).
   - **High-signal follow-up questions**: Ask 2–4 of the top `followup_symptoms` plus key timeline/severity questions so the next turn narrows down possibilities.
   - **Practical precautions & citations**: Share safe supportive measures and cite the local KB `source` filenames returned by `search_medical_kb`.
   - **Offer next step**: Mention that once symptoms are clarified, the user can run `/brief` to generate a Pre-Visit Brief for their clinician.
6. **Mandatory medical disclaimer**: Remind the user this is educational health information and not a medical diagnosis; advise consulting a qualified healthcare professional.
