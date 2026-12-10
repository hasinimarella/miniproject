examples=[
    'The experience was bad and needs improvement.',
    'The service was excellent and I am satisfied.',
    'Average experience.'
]

try:
    import sys, os
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from backend.sentiment_analyzer import sentiment_analyzer as sa
    for t in examples:
        try:
            print('TEXT:',t)
            print(sa.comprehensive_analysis(t))
        except Exception as e:
            print('ERROR in analysis for',t,':',e)
except Exception as e:
    print('IMPORT ERROR:',e)
