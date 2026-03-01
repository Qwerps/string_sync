import sys
sys.path.insert(0, r'c:\Users\nihre\OneDrive\Desktop\StringSync')
# Force UTF-8 output on Windows (avoids CP1252 UnicodeEncodeError for box chars)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
from training.run_training import main
main()
