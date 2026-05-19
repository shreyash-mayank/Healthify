from healthai_predict_v5 import get_predictor
p = get_predictor()
print('Predicting...')
res = p.predict('progressive memory loss, confusion, difficulty performing familiar tasks')
print(res)
