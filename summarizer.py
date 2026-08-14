import docx
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def extract_text(file_obj) -> str:
    """Extracts text from TXT, PDF, or DOCX files uploaded via Streamlit."""
    filename = file_obj.name.lower()

    if filename.endswith(".txt"):
        return file_obj.read().decode("utf-8")

    elif filename.endswith(".pdf"):
        pdf_reader = PdfReader(file_obj)
        text_content = []
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text_content.append(extracted)
        return "\n".join(text_content)

    elif filename.endswith(".docx"):
        doc = docx.Document(file_obj)
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

    else:
        raise ValueError(
            "Unsupported file format. Please upload a TXT, PDF, or DOCX file."
        )


def load_summarizer_model():
    """Loads model and tokenizer directly without pipeline task strings."""
    model_name = "sshleifer/distilbart-cnn-12-6"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def generate_summary(
    model_tuple, text: str, max_length: int = 150, min_length: int = 40
) -> str:
    """Generates a summary for the input text using Hugging Face AutoModel."""
    if not text or not text.strip():
        return "No text provided to summarize."

    tokenizer, model = model_tuple

    # Tokenize input
    inputs = tokenizer(
        text, return_tensors="pt", max_length=1024, truncation=True
    )

    # Adjust min_length dynamically if the input text is too short
    input_length = inputs["input_ids"].shape[1]
    adjusted_min = min(min_length, max(5, input_length - 2))

    summary_ids = model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=max_length,
        min_length=adjusted_min,
        no_repeat_ngram_size=3,  # Prevents repetitive word loops!
        early_stopping=True,
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)