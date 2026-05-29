User uploads PDF resume
        ↓
pdfplumber extracts raw text
        ↓
clean_resume() preprocesses text
        ↓
        ├── BiLSTM + Attention → predicts job category (43 classes)
        ↓
Gemini API receives: [resume text + predicted category]
        ↓
        ├── Resume quality score (0-100)
        ├── Skill gap analysis vs predicted category
        ├── Top 5 improvement suggestions
        ├── Rewritten bullet points
        └── Auto-generated cover letter
        ↓
Beautiful Streamlit UI shows all results