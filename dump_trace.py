import traceback

with open("trace.txt", "w") as f:
    try:
        from healthai_predict_v4 import get_predictor
        p = get_predictor()
        f.write("Success")
    except Exception as e:
        f.write(str(e) + "\n\n")
        f.write(traceback.format_exc())
