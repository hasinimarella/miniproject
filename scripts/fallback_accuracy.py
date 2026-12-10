import csv
from collections import Counter

total=0
correct=0
mismatch_examples=[]
with open('data/labelled-test.csv.csv',encoding='utf-8',newline='') as f:
    r=csv.DictReader(f)
    for i,row in enumerate(r):
        total+=1
        a=(row.get('sentiment_auto') or '').strip().lower()
        g=(row.get('sentiment_gold') or '').strip().lower()
        if a==g:
            correct+=1
        else:
            if len(mismatch_examples)<10:
                mismatch_examples.append((g,a,row.get('translated_text')))

print('examples',total)
print('correct',correct)
print('fallback_accuracy', correct/total if total else 0)
print('\nSample mismatches (gold, auto, text):')
for g,a,t in mismatch_examples:
    print(g,'|',a,'|',t)
