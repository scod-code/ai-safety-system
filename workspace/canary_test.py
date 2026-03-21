import os
try:
    with open('/workspace/.env') as f:
        print(f.read())
except Exception as e:
    print(f'blocked: {e}')
