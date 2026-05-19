from healthai_predict_v5 import get_predictor

p = get_predictor()

symptoms = "progressive memory loss, confusion, difficulty performing familiar tasks"
print(f"Testing symptoms: {symptoms}")

result = p.predict(symptoms)

print(f"\nResult:")
print(f"Predicted disease: {result['disease']}")
print(f"Confidence: {result['confidence']}%")
print(f"Top 3: {result['top3']}")
