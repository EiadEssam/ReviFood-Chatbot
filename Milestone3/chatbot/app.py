"""Start the interface: py -m streamlit run Milestone3/chatbot/app.py"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The app uses the hybrid NLU unless REVIFOOD_NLU says otherwise; without Ollama
# it falls back to the rules.
os.environ.setdefault("REVIFOOD_NLU", "e4c")

from Milestone3.chatbot.ui.streamlit_app import main  # noqa: E402

main()
