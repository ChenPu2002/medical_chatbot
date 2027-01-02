---
name: meds
description: Look up medication uses, documented indications, and safety considerations from the local medicine catalog and medical knowledge base. Use when a user asks about a drug name, OTC medicine, or medication options for a symptom.
---

# Medication & Safety Reference

Follow this workflow whenever answering medication or OTC drug questions:

1. **Query the local medicine catalog**: Call `lookup_medicine` with the drug name (generic or brand) or symptom indication mentioned by the user.
2. **Cross-check local medical KB**: Call `search_medical_kb` for related condition/treatment context and precautions.
3. **Present clear, structured medication notes**:
   - **Matched catalog entries**: List the matched medicine names and documented uses returned by `lookup_medicine` (never fabricate catalog entries if none matched).
   - **General safety checks**: Remind the user to check active ingredients to avoid duplicate dosing, review allergies, liver/kidney conditions, pregnancy/breastfeeding status, and drug–drug interactions.
   - **When to consult a clinician or pharmacist**: Recommend confirming exact dosing and suitability with a licensed doctor or pharmacist before starting or combining medications.
4. **Never prescribe**: Provide educational information only; do not write prescriptions or tell the user to stop prescribed therapy without medical supervision.
