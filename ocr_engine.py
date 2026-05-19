# ocr_engine.py - Shell implementation

import os

def extract_text_from_image(image_bytes: bytes) -> str:
    return "Dummy extracted text from image."

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    return "Dummy extracted text from PDF."

def analyse_health_document(raw_text: str, image_bytes: bytes = None, media_type: str = "image/jpeg") -> dict:
    return {
        "document_type": "prescription",
        "patient_name": "John Doe",
        "date": "2023-10-27",
        "doctor_name": "Dr. Smith",
        "hospital": "City Hospital",
        "diagnosed_conditions": ["Hypertension"],
        "medications": [
            {"name": "Amlodipine", "dose": "5mg", "frequency": "Once daily", "duration": "30 days"}
        ],
        "lab_values": [],
        "symptoms_mentioned": ["Headache"],
        "doctor_notes": "Monitor BP regularly.",
        "follow_up": "In 1 month",
        "summary": "Prescription for hypertension management.",
        "health_flags": [],
        "confidence": "high"
    }
